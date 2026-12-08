# Data

No dataset files are shipped with this repository. This page lists what to download, where to put it and
which scripts use it. All paths are relative to `DATA_ROOT` (default: `playground/data` inside the repository).
Set `DATA_ROOT=/path/to/data` to use another directory; the file names are written directly in
`scripts/*.sh` (e.g. the `ANN=` line of `eval_refcoco.sh`), edit them there to use other files. Symbolic links
are fine.

## Layout

```
$DATA_ROOT
├── coco/
│   └── train2014/                                   # COCO train2014 images (RefCOCO family)
├── refer/                                           # REFER annotations (RefCOCO family)
│   ├── refcoco/   {refs(unc).p, instances.json}
│   ├── refcoco+/  {refs(unc).p, instances.json}
│   └── refcocog/  {refs(umd).p, instances.json}
├── eval/
│   ├── textvqa/
│   │   ├── llava_textvqa_val_v051_ocr.jsonl          # LLaVA eval.zip
│   │   ├── TextVQA_0.5.1_val.json
│   │   └── train_images/                            # TextVQA train_val_images.zip
│   ├── gqa/
│   │   ├── llava_gqa_testdev_balanced.jsonl         # LLaVA eval.zip
│   │   └── data/
│   │       ├── images/                              # GQA images
│   │       └── testdev_balanced_questions.json
│   └── mme/                                         # written by data/prepare_mme.py
│       ├── questions.jsonl
│       └── images/
└── subsets/                                         # written by scripts/prepare_refcoco.sh
    └── refcoco_val/                                 # full val splits for evaluation
        ├── metadata-full.json                       # all three datasets combined
        ├── metadata-refcoco-val.json
        ├── metadata-refcoco+-val.json
        └── metadata-refcocog-val.json
```

## Sources

| Files | Source |
|---|---|
| `eval/textvqa/llava_textvqa_val_v051_ocr.jsonl`, `eval/gqa/llava_gqa_testdev_balanced.jsonl` | LLaVA-1.5 `eval.zip`, see [LLaVA docs/Evaluation.md](https://github.com/haotian-liu/LLaVA/blob/main/docs/Evaluation.md) |
| `TextVQA_0.5.1_val.json`, `train_images/` | [TextVQA](https://textvqa.org/dataset/): `https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json`, `https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip` |
| `eval/gqa/data/` | [GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html): images and `questions1.2.zip` (use `testdev_balanced_questions.json`) |
| `coco/train2014/` | [COCO 2014](https://cocodataset.org/#download): `http://images.cocodataset.org/zips/train2014.zip` |
| `refer/` | Official [REFER](https://github.com/lichengunc/refer) annotations: `refcoco.zip`, `refcoco+.zip`, `refcocog.zip`. If the original server is unavailable, use the [alternative download links recommended in the REFER README](https://github.com/lichengunc/refer/issues/14#issuecomment-1258318183) (Internet Archive snapshots). |

## Subsets

`scripts/prepare_refcoco.sh` calls `data/prepare_refcoco.py` to build metadata for the main RefCOCO-family val evaluations from the official annotations.

```bash
bash scripts/prepare_refcoco.sh
```

| File | Purpose |
|---|---|
| `refcoco_val/metadata-full.json` | All three datasets combined, with 26488 expressions |
| `refcoco_val/metadata-refcoco-val.json` | Main RefCOCO evaluation, with 10834 expressions |
| `refcoco_val/metadata-refcoco+-val.json` | Main RefCOCO+ evaluation, with 10758 expressions |
| `refcoco_val/metadata-refcocog-val.json` | Main RefCOCOg evaluation, with 4896 expressions |

The research metadata used `hash("{dataset}-{ref_id}-{sent_id}")` as example id, which depends on the Python
hash seed; `prepare_refcoco.py` uses the string `"{dataset}-{ref_id}-{sent_id}"` instead and image paths
relative to `coco/` (`train2014/COCO_train2014_*.jpg`). Neither affects the predictions or the metric.

**The default main RefCOCO-family evaluations use the full val splits**, with 26488 expressions across the three datasets. The expressions and ground-truth annotations match those used for the results reported in the paper; images come from COCO `train2014`. The image directory name does not indicate the expression split.

## MME

Download LLaVA's [eval.zip](https://drive.google.com/file/d/1atZSBBrAX54yYpxtVVW33zFvcnaHeFPy/view)
to `playground/data/eval.zip`. Run these commands from the repository root. Install PyArrow only
for this data preparation step.

```bash
export DATA_ROOT=playground/data
pip install pyarrow==20.0.0
huggingface-cli download lmms-lab/MME --repo-type dataset \
  --revision d6c9023f017b564f7b3ccccf5348166bce8fdbcd \
  --include 'data/*.parquet' --local-dir "$DATA_ROOT/mme-source"
python data/prepare_mme.py --eval-zip "$DATA_ROOT/eval.zip" \
  --parquet-dir "$DATA_ROOT/mme-source/data" --output-dir "$DATA_ROOT/eval/mme"
```

The preparation script checks the prompt file and Parquet checksums, matches the LLaVA questions to
the MME image pairs and labels, and writes `questions.jsonl` and `images/`. The image bytes are
preserved as provided by the pinned data revision.

For the same weights used to verify the release scores, cache LLaVA-1.5-7B at revision
`4481d270cc22fd5c4d1bb5df129622006ccd9234` and CLIP at revision
`ce19dc912ca5cd21c8a653c79e251e808ccabcd1`. Use the PyTorch CLIP weight file `pytorch_model.bin`.

```bash
huggingface-cli download liuhaotian/llava-v1.5-7b \
  --revision 4481d270cc22fd5c4d1bb5df129622006ccd9234 --local-dir checkpoints/llava-v1.5-7b
huggingface-cli download openai/clip-vit-large-patch14-336 \
  --revision ce19dc912ca5cd21c8a653c79e251e808ccabcd1 \
  --include config.json preprocessor_config.json pytorch_model.bin --local-dir checkpoints/clip-vit-large-patch14-336
export MODEL_PATH="$PWD/checkpoints/llava-v1.5-7b"
```

Set the local checkpoint's `mm_vision_tower` in `config.json` to the absolute path of
`checkpoints/clip-vit-large-patch14-336` before running the MME commands in the main README.
