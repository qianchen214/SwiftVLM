"""Compute MME Perception and Cognition from complete paired predictions.

The per-category aggregation follows the public lmms-eval MME implementation.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

PERCEPTION = frozenset({
    "existence", "count", "position", "color", "posters", "celebrity",
    "scene", "landmark", "artwork", "OCR",
})
COGNITION = frozenset({
    "commonsense_reasoning", "numerical_calculation", "text_translation", "code_reasoning",
})


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        rows = {}
        for line in stream:
            row = json.loads(line)
            key = row["question_id"]
            if key in rows:
                raise ValueError(f"Duplicate question ID {key!r} in {path}")
            rows[key] = row
    return rows


def parse_answer(text):
    """Read the leading yes/no token, including answers followed by explanation."""
    answer = re.match(r"^\s*(yes|no)\b", text, flags=re.IGNORECASE)
    return answer.group(1).lower() if answer else None


def evaluate(gold, predictions):
    if len(gold) != 2374 or gold.keys() != predictions.keys():
        raise ValueError("Expected predictions covering all 2,374 MME questions exactly once")
    paired = defaultdict(lambda: defaultdict(list))
    for key, row in gold.items():
        prediction = predictions[key]
        if prediction["prompt"] != row["text"]:
            raise ValueError(f"Question text mismatch for {key!r}")
        paired[row["category"]][row["group"]].append(parse_answer(prediction["text"]) == row["answer"])
    if paired.keys() != PERCEPTION | COGNITION or sum(map(len, paired.values())) != 1187:
        raise ValueError("Expected 14 MME categories and 1,187 image pairs")

    categories = {}
    for name, groups in sorted(paired.items()):
        if any(len(pair) != 2 for pair in groups.values()):
            raise ValueError(f"Missing paired question in {name}")
        acc = 100 * sum(sum(pair) for pair in groups.values()) / (2 * len(groups))
        acc_plus = 100 * sum(all(pair) for pair in groups.values()) / len(groups)
        categories[name] = {"acc": acc, "acc_plus": acc_plus, "score": acc + acc_plus}
    perception = sum(categories[name]["score"] for name in sorted(PERCEPTION))
    cognition = sum(categories[name]["score"] for name in sorted(COGNITION))
    return {
        "samples": len(predictions), "perception": perception, "cognition": cognition,
        "total_score": perception + cognition, "categories": categories,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-file", type=Path, required=True)
    parser.add_argument("--result-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    args = parser.parse_args()
    summary = evaluate(read_rows(args.question_file), read_rows(args.result_file))
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"MME Perception: {summary['perception']:.2f}  Cognition: {summary['cognition']:.2f} "
          f"({summary['samples']} questions)")


if __name__ == "__main__":
    main()
