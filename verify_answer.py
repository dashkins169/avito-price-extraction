"""Validate the submission and compare its SHA-256 with the historical V20 answer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

REFERENCE_SHA = "77c426cd9573b2157cf7665e7ab2386c8c3bf6bfad818f3078ed62fbd26bf3ed"


def validate(answer_path, test_path):
    with test_path.open(encoding="utf-8", newline="") as f:
        test = list(csv.DictReader(f))

    with answer_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise ValueError("Expected header: chat_id,target_price")
        answer = list(reader)

    if len(answer) != len(test) or len(test) != 3349:
        raise ValueError("Expected 3349 predictions and 3349 test dialogues")
    predictions = {row["chat_id"]: row["target_price"] for row in answer}
    if len(predictions) != len(answer):
        raise ValueError("Duplicate chat_id in answer")
    if set(predictions) != {row["chat_id"] for row in test}:
        raise ValueError("Answer and test identifiers differ")

    for row in test:
        price = predictions[row["chat_id"]]
        if not price or price != price.strip():
            raise ValueError(f"Empty or untrimmed answer: {row['chat_id']}")
        if price == "NONE":
            continue
        if not any(not msg["side"] and price in msg["text"]
                   for msg in json.loads(row["payload"])):
            raise ValueError(f"Not an original buyer span: {row['chat_id']}")

    return hashlib.sha256(answer_path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer", type=Path, default=Path("outputs/v20/answer.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--require-exact", action="store_true",
                        help="Also require identical bytes to the submitted V20 file")
    args = parser.parse_args()
    digest = validate(args.answer, args.test)
    same = digest == REFERENCE_SHA
    print("Format and buyer spans: OK")
    print("Rows: 3349")
    print("SHA-256:", digest)
    print("Historical answer exact match:", same)
    if args.require_exact and not same:
        raise SystemExit("The file is valid but differs from the original V20 answer.")


if __name__ == "__main__":
    main()
