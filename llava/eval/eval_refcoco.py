"""Acc@0.5 for RefCOCO / RefCOCO+ / RefCOCOg predictions.

Scoring keeps the existing Acc@0.5 rule: parse the normalized xyxy box (relative to the padded square)
from the output, undo the padding, then compute IoU with the GT box in original image coordinates.

Two accuracies are reported per `refer_dataset`:
* `accuracy` = correct / total (unparsable outputs count as wrong) -- main metric;
* `accuracy_valid` = correct / parsable.

Input: the JSONL written by `llava/eval/model_refcoco.py`.
"""

import argparse
import ast
import json
import os
from typing import Dict, List, Optional


def parse_bbox(gen_bbox: str) -> Optional[List[float]]:
    try:
        bbox_xyxy = ast.literal_eval(gen_bbox)
        assert isinstance(bbox_xyxy, list) and len(bbox_xyxy) == 4, "Invalid BBox"
        assert all(isinstance(c, (int, float)) for c in bbox_xyxy), "Non-numeric coord"
        assert all(0 <= coord <= 1 for coord in bbox_xyxy), "Invalid Normalized BBox"
        assert (bbox_xyxy[0] < bbox_xyxy[2]) and (bbox_xyxy[1] < bbox_xyxy[3]), "Invalid BBox Format - should be XYXY"
        return [float(x) for x in bbox_xyxy]
    except (AssertionError, ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None


def compute_iou(pred_bbox: List[float], gt_bbox: List[float]) -> float:
    """Computes IOU between two bboxes in xyxy format."""
    int_x1, int_y1 = max(pred_bbox[0], gt_bbox[0]), max(pred_bbox[1], gt_bbox[1])
    int_x2, int_y2 = min(pred_bbox[2], gt_bbox[2]), min(pred_bbox[3], gt_bbox[3])

    pred_area = (pred_bbox[2] - pred_bbox[0]) * (pred_bbox[3] - pred_bbox[1])
    gt_area = (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1])

    intersection_area = max(0.0, int_x2 - int_x1) * max(0.0, int_y2 - int_y1)
    union_area = pred_area + gt_area - intersection_area
    if union_area <= 0:
        return 0.0
    return intersection_area / union_area


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def unpad_bbox_xyxy_norm(pred_bbox_sq: List[float], orig_w: int, orig_h: int) -> List[float]:
    """Map a box normalized in the padded SxS square (S = max(W, H), symmetric padding, no scaling)
    back to a box normalized in the original WxH image."""
    W, H = float(orig_w), float(orig_h)
    S = max(W, H)

    x1, y1, x2, y2 = pred_bbox_sq

    if W >= H:
        pad_y = (W - H) / 2.0
        x1o, x2o = x1, x2
        y1o = (y1 * S - pad_y) / H
        y2o = (y2 * S - pad_y) / H
    else:
        pad_x = (H - W) / 2.0
        y1o, y2o = y1, y2
        x1o = (x1 * S - pad_x) / W
        x2o = (x2 * S - pad_x) / W

    x1o, y1o, x2o, y2o = map(_clamp01, [x1o, y1o, x2o, y2o])

    # keep order safe after clamp
    x1o, x2o = (x1o, x2o) if x1o <= x2o else (x2o, x1o)
    y1o, y2o = (y1o, y2o) if y1o <= y2o else (y2o, y1o)

    return [x1o, y1o, x2o, y2o]


def compute_iou_fix_pad(pred_bbox_sq: List[float], gt_bbox_orig: List[float], orig_w: int, orig_h: int) -> float:
    """pred is in padded-square normalized coords; gt is in original-image normalized coords."""
    pred_bbox_orig = unpad_bbox_xyxy_norm(pred_bbox_sq, orig_w, orig_h)
    return compute_iou(pred_bbox_orig, gt_bbox_orig)


def load_results(result_file: str) -> List[Dict]:
    """Return a list of {example_id(str), model_output, ground_truth_bbox}."""
    with open(result_file, "r") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [{"example_id": str(r["example_id"]), "model_output": r["model_output"],
             "ground_truth_bbox": r["ground_truth_bbox"]} for r in rows]


def score(results: List[Dict], annotations: Dict[str, Dict]) -> Dict:
    present = sorted({ex["refer_dataset"] for ex in annotations.values()})
    stats = {d: {"correct": 0, "incorrect": 0, "invalid": 0, "total": 0} for d in present}
    for r in results:
        if r["example_id"] not in annotations:
            raise KeyError(f"example_id {r['example_id']} not found in the annotation file")
        ann = annotations[r["example_id"]]
        s = stats[ann["refer_dataset"]]
        s["total"] += 1
        pred = parse_bbox(r["model_output"])
        if pred is None:
            s["invalid"] += 1
            continue
        iou = compute_iou_fix_pad(pred, r["ground_truth_bbox"], int(ann["img_w"]), int(ann["img_h"]))
        if iou >= 0.5:
            s["correct"] += 1
        else:
            s["incorrect"] += 1
    for s in stats.values():
        valid = s["total"] - s["invalid"]
        s["accuracy"] = s["correct"] / s["total"] if s["total"] > 0 else 0.0
        s["accuracy_valid"] = s["correct"] / valid if valid > 0 else 0.0
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotation-file", type=str, required=True, help="RefCOCO metadata-*.json")
    parser.add_argument("--result-file", type=str, required=True)
    parser.add_argument("--output-file", type=str, default=None, help="JSON summary (default: <result-file>.score.json)")
    parser.add_argument("--require-complete", action="store_true",
                        help="fail if some annotated examples have no prediction")
    args = parser.parse_args()

    with open(args.annotation_file, "r") as f:
        annotations = {str(k): v for k, v in json.load(f).items()}
    results = load_results(args.result_file)
    if args.require_complete and len({r["example_id"] for r in results}) != len(annotations):
        raise ValueError(f"{len(results)} predictions for {len(annotations)} annotated examples")

    stats = score(results, annotations)
    summary = {"annotation_file": args.annotation_file, "result_file": args.result_file,
               "num_predictions": len(results), "num_annotations": len(annotations), "per_dataset": stats}
    for d, s in stats.items():
        if s["total"] > 0:
            print(f"{d}: Acc@0.5 = {s['accuracy']:.4f} (correct/total, {s['correct']}/{s['total']}) | "
                  f"correct/valid = {s['accuracy_valid']:.4f} | invalid = {s['invalid']}")

    output_file = args.output_file or os.path.splitext(args.result_file)[0] + ".score.json"
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved:", output_file)


if __name__ == "__main__":
    main()
