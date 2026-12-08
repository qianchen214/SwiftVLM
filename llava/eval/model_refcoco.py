"""RefCOCO / RefCOCO+ / RefCOCOg generation for LLaVA-1.5.

Input: metadata JSON (`{example_id: {ref_expression, img_path, bbox, img_w, img_h,
refer_dataset, ...}}`); `img_path` is relative to `--image-root`.
Output: one JSON line per example (`example_id`, `ref_exp`, `model_output`, `ground_truth_bbox`,
`refer_dataset`), scored by `llava/eval/eval_refcoco.py`.
"""

import argparse
import json
import math
import os

import torch
from PIL import Image
from tqdm import tqdm

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.model.language_model.swiftvlm_kvcache import SwiftVLMConfig
from llava.model.swiftvlm_config import DEFAULT_SETTINGS, build_swiftvlm_config
from llava.utils import disable_torch_init
REFER_PROMPT = DEFAULT_IMAGE_TOKEN + '\nPlease provide the bounding box coordinate of the region this sentence describes: "{sentence}"'


def build_prompt_template(conv_mode):
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], REFER_PROMPT)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def get_chunk(lst, n, k):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)][k]


@torch.inference_mode()
def main(args):
    # --model-path may also be a Hugging Face repo id (e.g. liuhaotian/llava-v1.5-7b)
    for path, name in ((args.annotation_file, "--annotation-file"), (args.image_root, "--image-root")):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} not found: {path}")
    torch.manual_seed(args.seed)

    disable_torch_init()
    swiftvlm_config, budget = build_swiftvlm_config(args)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path, None, get_model_name_from_path(args.model_path), device=args.device,
        method=args.method, swiftvlm_config=swiftvlm_config)
    metadata = {"method": args.method, "precision": "fp16", "protocol": "llava",
                "loader": "load_pretrained_model", "image": "process_images(expand2square)",
                "conv_mode": args.conv_mode, "language_dtype": str(model.dtype),
                "vision_dtype": str(model.get_vision_tower().dtype),
                "swiftvlm": None if swiftvlm_config is None else {
                    "budget": budget, "ratio_naming": SwiftVLMConfig.RATIO_NAMING,
                    "r1": swiftvlm_config.r1, "r2": swiftvlm_config.r2, "r3": swiftvlm_config.r3,
                    "r4": swiftvlm_config.r4, "layers": list(swiftvlm_config.layers)}}

    with open(args.annotation_file, "r") as f:
        examples = list(json.load(f).values())
    examples = get_chunk(examples, args.num_chunks, args.chunk_idx)

    prompt_template = build_prompt_template(args.conv_mode)
    gen_kwargs = {"do_sample": False, "max_new_tokens": args.max_new_tokens, "temperature": 0, "use_cache": True}

    os.makedirs(os.path.dirname(os.path.abspath(args.answers_file)), exist_ok=True)
    with open(args.answers_file, "w") as ans_file:
        for ex in tqdm(examples, desc="RefCOCO"):
            prompt = prompt_template.format(sentence=ex["ref_expression"])
            image = Image.open(os.path.join(args.image_root, ex["img_path"])).convert("RGB")
            pixel_values = process_images([image], image_processor, model.config)[0]
            input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").to(args.device)
            output_ids = model.generate(
                input_ids.unsqueeze(0), images=pixel_values.unsqueeze(0).to(args.device, torch.float16),
                image_sizes=[image.size], **gen_kwargs)
            output = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

            ans_file.write(json.dumps({
                "example_id": ex["example_id"],
                "ref_exp": ex["ref_expression"],
                "model_output": output,
                "ground_truth_bbox": ex["bbox"],
                "refer_dataset": ex.get("refer_dataset"),
                "metadata": metadata,
            }) + "\n")
            ans_file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--annotation-file", type=str, required=True, help="RefCOCO metadata-*.json")
    parser.add_argument("--image-root", type=str, required=True, help="directory that `img_path` is relative to")
    parser.add_argument("--answers-file", type=str, required=True, help="output .jsonl")
    parser.add_argument("--method", type=str, default="swiftvlm", choices=["vanilla", "swiftvlm"])
    parser.add_argument("--budget", default=None, help="budget name in the YAML, e.g. avg_192 / avg_128; defaults to default_budget (project default: avg_192)")
    parser.add_argument("--settings", default=DEFAULT_SETTINGS, help="budget YAML file (default: configs/paper_settings.yaml)")
    parser.add_argument("--r1", type=float, default=None, help="dominant ratio (overrides the selected budget)")
    parser.add_argument("--r2", type=float, default=None, help="contextual (merged) ratio (overrides the selected budget)")
    parser.add_argument("--r3", type=float, default=None, help="keep ratio for layers L2..L3 after restoration (overrides the selected budget)")
    parser.add_argument("--r4", type=float, default=None, help="keep ratio from layer L3+1 to the last layer (overrides the selected budget)")
    parser.add_argument("--layers", type=int, nargs=3, default=None, metavar=("L1", "L2", "L3"),
                        help="1-indexed layer numbers (override layers in the YAML)")
    parser.add_argument("--conv-mode", type=str, default="vicuna_v1")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
