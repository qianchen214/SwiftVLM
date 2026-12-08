# Third-party code and data

## Code

| Path | Origin | License |
|---|---|---|
| `llava/` (all files not listed below) | [LLaVA](https://github.com/haotian-liu/LLaVA) at commit `c121f0432da27facab705978f83c4ada465e46fd` (v1.2.2.post1), unchanged | Apache-2.0 (`LICENSE`) |
| `llava/model/builder.py`, `llava/eval/model_vqa_loader.py`, `llava/eval/eval_textvqa.py` | LLaVA c121f04, modified for SwiftVLM (see the header of each file and the modification map in `README.md`) | Apache-2.0 |
| `llava/eval/m4c_evaluator.py` | LLaVA c121f04, unchanged; originally from [MMF](https://github.com/facebookresearch/mmf) (Copyright (c) Facebook, Inc. and its affiliates) | [MMF BSD license](MMF-BSD-3-Clause.txt) |
| `llava/model/language_model/swiftvlm_kvcache.py` | `forward` derived from `LlamaModel.forward` of [transformers](https://github.com/huggingface/transformers) v4.37.2 | Apache-2.0 |
| `llava/model/language_model/swiftvlm_rope.py` | re-implements a 3-line change of `transformers/models/llama/modeling_llama.py` v4.37.2 (see file header) | Apache-2.0 |
| `llava/eval/model_refcoco.py`, `llava/eval/eval_refcoco.py` | RefCOCO prompts, metadata interface, and scoring are derived from [vlm-evaluation](https://github.com/TRI-ML/vlm-evaluation) and [FEATHER](https://github.com/markendo/FEATHER). Generation uses LLaVA's `load_pretrained_model`. | MIT for the derived portions. The LLaVA loader is Apache-2.0. |
| `data/prepare_refcoco.py` | re-implements the index builders of vlm-evaluation and the reference loading of [REFER](https://github.com/lichengunc/refer) | MIT (vlm-evaluation); REFER: see its repository |

All other files (SwiftVLM model integration, layer selection, scripts, configs, docs) are original to this
repository and released under Apache-2.0.

## License texts

The original MIT copyright notices and license text for the RefCOCO-derived code are included in [RefCOCO-MIT.txt](RefCOCO-MIT.txt).

The MMF copyright header is retained in `m4c_evaluator.py`. The full BSD license from the corresponding
[MMF revision](https://github.com/facebookresearch/mmf/blob/c46b3b3391275b4181567db80943473a89ab98ab/LICENSE)
is included in [`MMF-BSD-3-Clause.txt`](MMF-BSD-3-Clause.txt).

## Model weights

SwiftVLM uses the public [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b) checkpoint
without modification and its CLIP vision tower
[openai/clip-vit-large-patch14-336](https://huggingface.co/openai/clip-vit-large-patch14-336). Their licenses
(LLaMA 2 Community License for the language model; see the model cards) apply; no weights are distributed here.

## Datasets

The Quick Start includes one example image. Benchmark datasets are downloaded separately. The benchmarks keep their own licenses and terms of use: COCO, RefCOCO /
RefCOCO+ / RefCOCOg (REFER), TextVQA, GQA. [`scripts/prepare_refcoco.sh`](../scripts/prepare_refcoco.sh) builds the validation metadata for the RefCOCO family from official REFER files. See [the data guide](../data/README.md).

The bundled Quick Start image, `examples/example_image.jpg`, corresponds to TextVQA image
`2d9c06dbfac74cc5.jpg`. [Original photograph](https://farm6.staticflickr.com/5328/8941741442_20d8b338a5_o.jpg)

## MME evaluation

The MME preparation and evaluation entry points use the prompt annotations from the
[LLaVA evaluation archive](https://github.com/haotian-liu/LLaVA/blob/main/docs/Evaluation.md#mme)
with images and labels from [lmms-lab/MME](https://huggingface.co/datasets/lmms-lab/MME).
The score follows the per-category paired-answer metric used in
[lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/mme/utils.py).
