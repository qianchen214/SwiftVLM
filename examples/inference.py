"""Single-image inference with LLaVA-1.5-7B + SwiftVLM.

    python examples/inference.py --image-file examples/example_image.jpg --query $'Answer the question using a single word or phrase.\\nWhat number is on the middle bike?'
    python examples/inference.py --image-file examples/example_image.jpg --query $'Answer the question using a single word or phrase.\\nWhat number is on the middle bike?' --budget avg_128    # explicitly select another visual token budget
    python examples/inference.py --image-file examples/example_image.jpg --query $'Answer the question using a single word or phrase.\\nWhat number is on the middle bike?' --method vanilla    # unpruned LLaVA-1.5

The bundled image shows a motocross race; the middle bike is number 30.
The examples prepend the short-answer instruction to match the TextVQA evaluation input.

The ratios (r1, r2, r3, r4) control the dominant, contextual, middle-stage and final-stage tokens, respectively.
The budget and layers (L1, L2, L3) come from configs/paper_settings.yaml (default: avg_192, layers 3/11/15);
`--r1/--r2/--r3/--r4/--layers` override single values. SwiftVLM uses the public LLaVA-1.5 weights as is.
"""

import argparse
import json
import os
import sys
from io import BytesIO
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import requests  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX  # noqa: E402
from llava.conversation import conv_templates  # noqa: E402
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token  # noqa: E402
from llava.model.builder import load_pretrained_model  # noqa: E402
from llava.model.language_model.swiftvlm_kvcache import SwiftVLMConfig  # noqa: E402
from llava.model.swiftvlm_config import DEFAULT_SETTINGS, build_swiftvlm_config  # noqa: E402
from llava.utils import disable_torch_init  # noqa: E402


def load_image(image_file):
    if image_file.startswith(("http://", "https://")):
        response = requests.get(image_file, timeout=60)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    if not os.path.isfile(image_file):
        raise FileNotFoundError(f"--image-file not found: {image_file}")
    return Image.open(image_file).convert("RGB")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="liuhaotian/llava-v1.5-7b", help="local directory or Hugging Face repo id")
    parser.add_argument("--image-file", required=True, help="local path or http(s) URL")
    parser.add_argument("--query", required=True)
    parser.add_argument("--method", default="swiftvlm", choices=["swiftvlm", "vanilla"])
    parser.add_argument("--budget", default=None, help="budget name in the YAML, e.g. avg_192 / avg_128; defaults to default_budget (project default: avg_192)")
    parser.add_argument("--r1", type=float, default=None, help="dominant ratio for layers L1+1..L2-1 (overrides the selected budget)")
    parser.add_argument("--r2", type=float, default=None, help="contextual (merged) ratio for layers L1+1..L2-1 (overrides the selected budget)")
    parser.add_argument("--r3", type=float, default=None, help="keep ratio for layers L2..L3 after restoration (overrides the selected budget)")
    parser.add_argument("--r4", type=float, default=None, help="keep ratio from layer L3+1 to the last layer (overrides the selected budget)")
    parser.add_argument("--layers", type=int, nargs=3, default=None, metavar=("L1", "L2", "L3"))
    parser.add_argument("--settings", default=DEFAULT_SETTINGS, help="budget YAML file (default: configs/paper_settings.yaml)")
    parser.add_argument("--conv-mode", default="vicuna_v1")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output-file", default=None, help="optional JSON with the answer and the settings")
    args = parser.parse_args()

    swiftvlm_config, budget = build_swiftvlm_config(args)
    image = load_image(args.image_file)

    disable_torch_init()
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path, None, model_name, method=args.method, swiftvlm_config=swiftvlm_config)

    conv = conv_templates[args.conv_mode].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + args.query)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(model.device)
    image_tensor = process_images([image], image_processor, model.config).to(model.device, dtype=torch.float16)
    output_ids = model.generate(
        input_ids,
        images=image_tensor,
        image_sizes=[image.size],
        do_sample=args.temperature > 0,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        use_cache=True,
    )
    answer = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

    setting = {"method": args.method}
    if swiftvlm_config is not None:
        setting.update({"budget": budget, "ratio_naming": SwiftVLMConfig.RATIO_NAMING,
                        "r1": swiftvlm_config.r1, "r2": swiftvlm_config.r2,
                        "r3": swiftvlm_config.r3, "r4": swiftvlm_config.r4, "layers": list(swiftvlm_config.layers)})
    print(json.dumps(setting))
    print(answer)
    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        with open(args.output_file, "w") as f:
            json.dump({"model_path": args.model_path, "image_file": args.image_file, "query": args.query,
                       "conv_mode": args.conv_mode, **setting, "answer": answer}, f, indent=2)


if __name__ == "__main__":
    main()
