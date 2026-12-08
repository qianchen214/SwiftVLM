"""Prepare MME from LLaVA's eval.zip and the pinned lmms-lab/MME Parquet files."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

MME_REVISION = "d6c9023f017b564f7b3ccccf5348166bce8fdbcd"
PARQUET_SHA256 = {
    "test-00000-of-00004-a25dbe3b44c4fda6.parquet": "1563fd59c8049dbbabe211a049c38b2e20a6d58da94a75c90cfc937d1f6c52e3",
    "test-00001-of-00004-7d22c7f1aba6fca4.parquet": "3623728c0c98807cc7eef9cbd10dfa18c21654321c4b02b7b19bc8e6fc86d830",
    "test-00002-of-00004-594798fd3f5b029c.parquet": "c169d85bdf84e21b005170698217e96380bef172e8bd7432fc75ddce51dcaabe",
    "test-00003-of-00004-53ae1794f93b1e35.parquet": "aec84886b2bb6dd7bffc94eb3bbca9319e0671f3ee989a08e0758bc2de6c67f6",
}
PROMPTS_SHA256 = "9f67707cb72d2a71df955d0dce84337f2f22eafe2ed473ca3e148c187ac360c5"
LLAVA_INSTRUCTION = "Answer the question using a single word or phrase."
MME_INSTRUCTION = "Please answer yes or no."


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def question_body(text, instruction):
    text = text.rstrip()
    if not text.endswith(instruction):
        raise ValueError(f"Unexpected MME instruction in {text!r}")
    return " ".join(text[:-len(instruction)].split())


def match_key(image, question):
    path = PurePosixPath(image)
    return path.parts[0], path.stem, question


def prepare(eval_zip, parquet_dir, output_dir):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("Install pyarrow to prepare MME. See data/README.md.") from exc

    with ZipFile(eval_zip) as archive:
        prompt_bytes = archive.read("MME/llava_mme.jsonl")
    if hashlib.sha256(prompt_bytes).hexdigest() != PROMPTS_SHA256:
        raise ValueError("Expected the original LLaVA MME prompts from eval.zip")
    official = [json.loads(line) for line in prompt_bytes.splitlines() if line.strip()]
    if len(official) != 2374:
        raise ValueError(f"Expected 2,374 LLaVA prompts, got {len(official)}")

    index = {}
    per_image = defaultdict(int)
    image_hashes = {}
    for name, expected in PARQUET_SHA256.items():
        path = parquet_dir / name
        if sha256_file(path) != expected:
            raise ValueError(f"Checksum mismatch for {path}. Expected MME revision {MME_REVISION}.")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                image = row["question_id"]
                parts = PurePosixPath(image).parts
                if len(parts) != 2 or parts[0] != row["category"] or any(p in (".", "..") for p in parts):
                    raise ValueError(f"Invalid MME image path {image!r}")
                image_bytes = row["image"]["bytes"]
                digest = hashlib.sha256(image_bytes).digest()
                if image in image_hashes:
                    if digest != image_hashes[image]:
                        raise ValueError(f"Image pair differs for {image}")
                else:
                    target = output_dir / "images" / image
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(image_bytes)
                    image_hashes[image] = digest
                key = match_key(image, question_body(row["question"], MME_INSTRUCTION))
                label = row["answer"].strip().lower()
                if key in index or label not in ("yes", "no"):
                    raise ValueError(f"Invalid or duplicate label for {key!r}")
                index[key] = {
                    "question_id": f"{image}:{per_image[image]}",
                    "image": image,
                    "answer": label,
                    "category": row["category"],
                    "group": image,
                }
                per_image[image] += 1

    if len(per_image) != 1187 or set(per_image.values()) != {2}:
        raise ValueError("Expected 1,187 MME images with two questions each")
    rows = []
    for item in official:
        text = item["text"]
        if len(text.splitlines()) != 2 or text.splitlines()[1] != LLAVA_INSTRUCTION:
            raise ValueError(f"Expected a two-line LLaVA prompt for {item['image']}")
        key = match_key(item["image"], question_body(text, LLAVA_INSTRUCTION))
        rows.append({**index.pop(key), "text": text})
    if index:
        raise ValueError("Some MME prompts were not matched")
    tmp = output_dir / "questions.jsonl.tmp"
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(output_dir / "questions.jsonl")
    print(f"Prepared {len(rows)} questions and {len(per_image)} images in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-zip", type=Path, required=True, help="LLaVA evaluation archive")
    parser.add_argument("--parquet-dir", type=Path, required=True, help="Directory containing the four MME shards")
    parser.add_argument("--output-dir", type=Path, default=Path("playground/data/eval/mme"))
    args = parser.parse_args()
    prepare(args.eval_zip, args.parquet_dir, args.output_dir)
