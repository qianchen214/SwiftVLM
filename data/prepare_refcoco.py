"""Prepare RefCOCO/+/g val metadata from official REFER annotations.

Write metadata-full.json and the three per-dataset val files to --output-dir.
Existing files are kept unless --overwrite is specified. See data/README.md.
"""

import argparse
import json
import os
import pickle

from PIL import Image

REFER_DATASETS = (("RefCOCO", "refcoco", "unc"), ("RefCOCO+", "refcoco+", "unc"), ("RefCOCOg", "refcocog", "umd"))
EXPECTED_VAL_REF_COUNTS = {"RefCOCO": 3811, "RefCOCO+": 3805, "RefCOCOg": 2573}  # Expected number of val references per dataset.


def write_metadata(path, metadata, indent=None):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=indent)
    print("Saved:", path)


def box_xywh2xyxy(bbox_xywh, img_wh):
    """Verbatim from vlm-evaluation (`do_normalize=True`)."""
    bbox_xyxy = [bbox_xywh[0], bbox_xywh[1], bbox_xywh[0] + bbox_xywh[2], bbox_xywh[1] + bbox_xywh[3]]
    width, height = img_wh
    assert bbox_xyxy[0] < bbox_xyxy[2] <= width, "Invalid BBox Width!"
    assert bbox_xyxy[1] < bbox_xyxy[3] <= height, "Invalid BBox Height!"
    bbox_xyxy = [bbox_xyxy[0] / width, bbox_xyxy[1] / height, bbox_xyxy[2] / width, bbox_xyxy[3] / height]
    return [round(coord, 2) for coord in bbox_xyxy]


def build_metadata(refer_root, coco_root):
    image_dir = os.path.join(coco_root, "train2014")
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"COCO train2014 images not found: {image_dir}")
    sizes, index = {}, {}
    for refer_dataset, name, split_by in REFER_DATASETS:
        data_dir = os.path.join(refer_root, name)
        with open(os.path.join(data_dir, f"refs({split_by}).p"), "rb") as f:
            refs = pickle.load(f)
        with open(os.path.join(data_dir, "instances.json"), "r") as f:
            anns = {ann["id"]: ann for ann in json.load(f)["annotations"]}
        val_refs = [ref for ref in refs if ref["split"] == "val"]
        if len(val_refs) != EXPECTED_VAL_REF_COUNTS[refer_dataset]:
            raise ValueError(f"expected {EXPECTED_VAL_REF_COUNTS[refer_dataset]} {refer_dataset} val refs, got {len(val_refs)}")
        for ref in val_refs:
            ref_id = ref["ref_id"]
            annotation = anns[ref["ann_id"]]
            file_name = f"COCO_train2014_{ref['image_id']:012d}.jpg"
            if file_name not in sizes:
                with Image.open(os.path.join(image_dir, file_name)) as img:
                    sizes[file_name] = img.size
            img_wh = sizes[file_name]
            bbox = box_xywh2xyxy(annotation["bbox"], img_wh)
            for sent in ref["sentences"]:
                example_id = f"{refer_dataset}-{ref_id}-{sent['sent_id']}"
                assert example_id not in index, f"duplicate example {example_id}"
                index[example_id] = {
                    "example_id": example_id,
                    "ref_expression": sent["sent"],
                    "img_path": f"train2014/{file_name}",
                    "bbox": bbox,
                    "img_w": img_wh[0],
                    "img_h": img_wh[1],
                    "refer_dataset": refer_dataset,
                    "split": "val",
                    "ref_id": ref_id,
                    "sent_id": sent["sent_id"],
                }
        print(f"{refer_dataset}: {len(val_refs)} val refs")
    print(f"{len(index)} examples")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refer-root", required=True, help="directory with refcoco/, refcoco+/, refcocog/ annotations")
    parser.add_argument("--coco-root", required=True, help="directory with the COCO train2014/ images")
    parser.add_argument("--output-dir", required=True, help="directory for the four metadata files")
    parser.add_argument("--overwrite", action="store_true", help="regenerate all four files instead of keeping existing ones")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    full_path = os.path.join(args.output_dir, "metadata-full.json")
    if os.path.exists(full_path) and not args.overwrite:
        print("exists, kept:", full_path)
        full = None
    else:
        full = build_metadata(args.refer_root, args.coco_root)
        write_metadata(full_path, full)

    for refer_dataset, name, _ in REFER_DATASETS:
        path = os.path.join(args.output_dir, f"metadata-{name}-val.json")
        if os.path.exists(path) and not args.overwrite:
            print("exists, kept:", path)
            continue
        if full is None:
            with open(full_path, "r", encoding="utf-8") as f:
                full = json.load(f)
        picked = {k: v for k, v in full.items() if v["refer_dataset"] == refer_dataset}
        write_metadata(path, picked, indent=2)


if __name__ == "__main__":
    main()
