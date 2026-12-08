<h1 align="center">SwiftVLM: Efficient Vision-Language Model Inference<br>via Cross-Layer Token Bypass</h1>

<p align="center">
  Chen Qian · Xinran Yu · Xinan Wang · Danyang Li · Guoxuan Chi · Zheng Yang · Qiang Ma · Xin Miao<br>
  Tsinghua University<br>
  <b>NeurIPS 2026</b>
</p>


<p align="center">
  <a href="https://arxiv.org/abs/2602.03134"><img src="https://img.shields.io/badge/arXiv-2602.03134-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg" alt="NeurIPS 2026">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="Apache 2.0"></a>
</p>


Official implementation of **SwiftVLM**, a training-free approach to efficient vision-language model (VLM) inference through cross-layer visual token bypass.

<p align="center">
  <img src="assets/intro.png" width="78%" alt="Comparison of Merge, Drop and Bypass visual token pruning strategies">
</p>
<p align="center"><em>Bypass, rather than permanently discard: preserve unselected tokens for re-evaluation at deeper layers.</em></p>

## News

- **[Sep 2026]** SwiftVLM has been accepted to NeurIPS 2026!

## Highlights

- **Visual token importance changes across layers.** Tokens ranked low in shallow layers can become important later, and the ability to select relevant tokens does not improve monotonically with depth.
- **Bypass instead of drop.** SwiftVLM retains unselected tokens through a bypass path and aligns their representations using group-level residual updates, allowing independent token selection at deeper layers.
- **Better fine-grained visual understanding.** In the paper, SwiftVLM improves localization performance retention over FEATHER by about **20 percentage points** at comparable visual token budgets.
- **Strong accuracy–efficiency trade-off.** The paper reports **99.0% / 96.7%** non-localization performance retention with average budgets of **192 / 128** visual tokens per layer on LLaVA-1.5-7B.
- **Training-free.** SwiftVLM requires no additional training or fine-tuning and operates directly on pretrained vision-language models.

## Overview

SwiftVLM performs visual token selection across selected decoder layers during prefill. At a selection point, high-importance visual tokens continue through the decoder, while less important tokens are grouped into contextual representations, with their individual representations preserved through a bypass path. At a subsequent layer, bypassed tokens can be restored based on changes in their corresponding contextual representations and re-evaluated using deeper-layer attention. This cross-layer selection and bypass process is coordinated through an offline dynamic programming algorithm that determines the selection layers.

### Performance in the paper

The following comparison is from [Table 1 of the paper](https://arxiv.org/html/2602.03134v1). The table shows average localization performance retention (%) across RefCOCO, RefCOCO+ and RefCOCOg, relative to the unpruned LLaVA-1.5-7B model.

| Method       | Localization @192 | Localization @128 |
| ------------ | ----------------: | ----------------: |
| FastV        |              40.3 |              17.7 |
| VisionZip    |               8.9 |               5.8 |
| PDrop        |              27.6 |               3.6 |
| SparseVLM    |              10.9 |               6.0 |
| FEATHER      |              66.9 |              50.8 |
| **SwiftVLM** |          **86.9** |          **69.8** |

SwiftVLM also retains 99.0% and 96.7% of non-localization performance at the respective budgets.

## What's Included

- **Inference:** SwiftVLM and unpruned baseline implementations for LLaVA-1.5-7B.
- **Inference features:** Single-image inference (batch size 1), autoregressive KV caching, and PyTorch SDPA.
- **Evaluation:** Scripts for TextVQA, GQA, RefCOCO, RefCOCO+, RefCOCOg, and MME.
- **Layer selection:** Precomputed layer-wise performance profiles and DP-based layer selection.

## Installation

```bash
git clone https://github.com/qianchen214/SwiftVLM.git
cd SwiftVLM
conda create -n swiftvlm python=3.10 -y
conda activate swiftvlm
pip install -e .
```

Tested on Linux with Python 3.10, PyTorch 2.1.2 (CUDA 12.1), transformers 4.37.2, and NVIDIA RTX 4090 (24 GB) GPUs.
Run the commands from the repository root.

**Model.** The scripts load `liuhaotian/llava-v1.5-7b` from the Hugging Face Hub (the CLIP encoder
`openai/clip-vit-large-patch14-336` is downloaded automatically). To use a local copy:

```bash
huggingface-cli download liuhaotian/llava-v1.5-7b --local-dir checkpoints/llava-v1.5-7b
export MODEL_PATH=$PWD/checkpoints/llava-v1.5-7b
```

For offline use, also cache the CLIP weights, or point `mm_vision_tower` in the checkpoint's `config.json` to a local CLIP directory.

## Quick Start

```bash
bash scripts/inference.sh                      # SwiftVLM, default budget (avg_192)
bash scripts/inference.sh --budget avg_128     # average budget of 128 tokens per layer
bash scripts/inference.sh --method vanilla     # unpruned LLaVA-1.5-7B
bash scripts/inference.sh --image-file path/to/image.jpg --query "Describe the image."
```

The default example asks *"What number is on the middle bike?"* using the bundled
[`examples/example_image.jpg`](examples/example_image.jpg). The expected answer is `30`.
Use `--image-file` with a local path or image URL to choose another image. Add `--output-file out.json` to save the
answer and settings.

### Python Usage

To integrate SwiftVLM into a custom Python pipeline, use LLaVA's model loader with `method="swiftvlm"` (batch size 1):

```python
from llava.model.builder import load_pretrained_model
from llava.model.language_model.swiftvlm_kvcache import SwiftVLMConfig

tokenizer, model, image_processor, _ = load_pretrained_model(
    "liuhaotian/llava-v1.5-7b", None, "llava-v1.5-7b",
    method="swiftvlm",
    swiftvlm_config=SwiftVLMConfig(r1=0.152, r2=0.20, r3=0.266, r4=0.021, layers=(3, 11, 15)),  # avg_128
)
```

See [`examples/inference.py`](examples/inference.py) for the full example.

## Evaluation

### Data Preparation

Follow [`data/README.md`](data/README.md) to prepare TextVQA, GQA, the RefCOCO family, and MME under
`DATA_ROOT` (default `playground/data`). For MME, follow the [MME data setup](data/README.md#mme)
to build the question and image files. Generate the RefCOCO val files from the official REFER annotations with the following command.

```bash
# export DATA_ROOT=/absolute/path/to/data  # if you use a custom data directory
bash scripts/prepare_refcoco.sh
```

### Run Evaluation

Each script generates predictions on the selected GPUs, merges the chunks, and scores the results.
Prepare all six datasets before running `eval_all.sh`.

```bash
export CUDA_VISIBLE_DEVICES=0,1              # one data chunk per GPU
bash scripts/eval_textvqa.sh                 # TextVQA val
bash scripts/eval_gqa.sh                     # GQA testdev-balanced
bash scripts/eval_refcoco.sh                 # RefCOCO val
bash scripts/eval_refcoco_plus.sh            # RefCOCO+ val
bash scripts/eval_refcocog.sh                # RefCOCOg val
bash scripts/eval_mme.sh                     # MME
bash scripts/eval_all.sh                     # all six benchmarks
```

MME uses `vicuna_v1` with the short-answer instruction before the question. The release runs scored
**1508.4** (`avg_192`) and **1473.4** (`avg_128`) on MME Perception across 2,374 questions.
MME's `score.json` also contains Cognition and per-category scores.

You can pass budget and model options to the generation script.

```bash
SAVE_NAME=swiftvlm_avg128 bash scripts/eval_all.sh --budget avg_128
SAVE_NAME=vanilla         bash scripts/eval_all.sh --method vanilla
SAVE_NAME=custom          bash scripts/eval_textvqa.sh --r1 0.35 --layers 3 11 15
```

| Variable      | Default                    | Description                                               |
| ------------- | -------------------------- | --------------------------------------------------------- |
| `MODEL_PATH`  | `liuhaotian/llava-v1.5-7b` | local directory or Hugging Face repo id                   |
| `DATA_ROOT`   | `playground/data`          | data root, see [`data/README.md`](data/README.md)         |
| `OUTPUT_ROOT` | `outputs`                  | results root                                              |
| `SAVE_NAME`   | `swiftvlm_avg192`          | output directory name only; it does not select the budget |

Results are written to `$OUTPUT_ROOT/<benchmark>/$SAVE_NAME/` (`answers.jsonl`, `score.json`). Re-running with the
same `SAVE_NAME` overwrites them. SwiftVLM answers record the applied ratios and layers in `metadata.swiftvlm`.

## Configuration

Two paper presets (`avg_128` and `avg_192`, default) and the default selection layers (`3, 11, 15`) are defined in [`configs/paper_settings.yaml`](configs/paper_settings.yaml). The budget represents the average number of visual tokens processed per decoder layer during prefill.

Use `--budget` to select a preset, `--r1`–`--r4` and `--layers` to override its settings, or `--settings` to specify a custom YAML file. For direct Python usage, pass the desired parameters to `SwiftVLMConfig(...)`; YAML presets are not loaded automatically.

## Core Implementation

The main inference logic is implemented in [`SwiftLlamaModel.forward`](llava/model/language_model/swiftvlm_kvcache.py).

| Component                                                    | File                                                         |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| Token scoring, merging, bypass, restoration and re-selection | [`swiftvlm_kvcache.py`](llava/model/language_model/swiftvlm_kvcache.py) |
| LLaVA integration (`forward` / `generate`)                   | [`swiftvlm_llava_llama.py`](llava/model/language_model/swiftvlm_llava_llama.py) |
| RoPE handling for original position IDs                      | [`swiftvlm_rope.py`](llava/model/language_model/swiftvlm_rope.py) |
| Model loading (`vanilla` / `swiftvlm`)                       | [`builder.py`](llava/model/builder.py)                       |
| Budget configuration and CLI overrides                       | [`swiftvlm_config.py`](llava/model/swiftvlm_config.py)       |
| DP-based layer selection                                     | [`optimize_layers.py`](analysis/optimize_layers.py)          |

The codebase is based on [LLaVA](https://github.com/haotian-liu/LLaVA) at commit [`c121f04`](https://github.com/haotian-liu/LLaVA/tree/c121f0432da27facab705978f83c4ada465e46fd). The upstream `llava_llama.py` is retained unchanged as the vanilla baseline. The implementation targets Transformers 4.37.2 without requiring modifications to the installed package.

## Layer Selection

The default selection layers (`3, 11, 15`) are obtained through dynamic programming (DP) over precomputed layer-wise accuracy profiles, shared by both budgets.

The profiles are provided in [`analysis/paper_layer_accuracy.json`](analysis/paper_layer_accuracy.json). They were constructed using 1,000 training samples per dataset across six datasets (RefCOCO, RefCOCO+, RefCOCOg, TextVQA, GQA and V2-VQA), measuring accuracy with the layer-specific top 20% visual tokens retained from the third decoder layer onward.

Reproduce the layer selection using the provided profiles (no model, GPU or dataset required):

```
python analysis/optimize_layers.py --output-file outputs/selection.json
```

The DP normalizes per-layer accuracy by the unpruned accuracy, averages retention across datasets, and selects candidate layers that maximize the area under the resulting step curve. The script operates on the provided profiles; it does not rerun layer-wise probing.

Use `--layer-accuracy`, `--datasets` and `--m` to customize the selection. The resulting layers are not applied automatically; pass them explicitly via `--layers`.

## Citation

If you find SwiftVLM useful in your research, please cite our paper:

```bibtex
@misc{qian2026swiftvlm,
  title         = {SwiftVLM: Efficient Vision-Language Model Inference via Cross-Layer Token Bypass},
  author        = {Chen Qian and Xinran Yu and Xinan Wang and Danyang Li and Guoxuan Chi and Zheng Yang and Qiang Ma and Xin Miao},
  year          = {2026},
  eprint        = {2602.03134},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2602.03134}
}
```

## Acknowledgements

This codebase is built on [LLaVA](https://github.com/haotian-liu/LLaVA). The RefCOCO data preparation, prompt and
scoring are adapted from [vlm-evaluation](https://github.com/TRI-ML/vlm-evaluation).

## License

This project is released under the [Apache 2.0 license](LICENSE). Third-party code, model weights and datasets keep
their own licenses; see [third-party licenses and attribution](licenses/README.md).
