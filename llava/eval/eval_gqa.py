"""GQA accuracy for answers produced by `llava/eval/model_vqa_loader.py`.

Equivalent to the official LLaVA pipeline (`scripts/convert_gqa_for_eval.py` + GQA `eval.py`
accuracy on `testdev_balanced`): the prediction is `text.rstrip('.').lower()` and is correct iff it
equals the ground-truth answer.

`--questions-file` is either the official GQA questions JSON (`{question_id: {"answer": ...}}`,
e.g. `testdev_balanced_questions.json`) or a JSONL with `question_id` and `answer` fields.
"""

import argparse
import json
import os


def normalize_answer(text):
    return text.rstrip('.').lower()


def load_gold(path):
    if path.endswith(".jsonl"):
        gold = {}
        with open(path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    gold[str(row["question_id"])] = row["answer"]
        return gold
    with open(path) as f:
        return {str(qid): q["answer"] for qid, q in json.load(f).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions-file", type=str, required=True)
    parser.add_argument("--result-file", type=str, required=True, help="answers .jsonl from model_vqa_loader")
    parser.add_argument("--output-file", type=str, default=None, help="JSON summary (default: <result-file>.score.json)")
    parser.add_argument("--allow-missing", action="store_true",
                        help="score only the answered questions; by default every question must be answered")
    args = parser.parse_args()

    gold = load_gold(args.questions_file)
    preds = {}
    with open(args.result_file) as f:
        for line in f:
            if line.strip():
                res = json.loads(line)
                qid = str(res['question_id'])
                if qid in preds:
                    raise ValueError(f'duplicate question_id: {qid}')
                preds[qid] = normalize_answer(res['text'])

    unknown = set(preds) - set(gold)
    if unknown:
        raise KeyError(f"{len(unknown)} predicted question ids are not in {args.questions_file}, e.g. {sorted(unknown)[:3]}")
    missing = set(gold) - set(preds)
    if missing and not args.allow_missing:
        raise ValueError(f"{len(missing)} / {len(gold)} questions have no prediction (use --allow-missing for partial runs)")

    qids = [q for q in gold if q in preds]
    correct = sum(preds[q] == gold[q] for q in qids)
    accuracy = correct / len(qids) if qids else 0.0
    summary = {"questions_file": args.questions_file, "result_file": args.result_file,
               "num_scored": len(qids), "num_questions": len(gold), "correct": correct, "accuracy": accuracy,
               "normalization": "llava"}
    print(f"GQA accuracy: {100 * accuracy:.2f}% ({correct}/{len(qids)})")

    output_file = args.output_file or os.path.splitext(args.result_file)[0] + ".score.json"
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved:", output_file)


if __name__ == "__main__":
    main()
