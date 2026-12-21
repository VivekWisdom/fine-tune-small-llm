"""Download the dataset, keep only the rows we can trust, save them."""

import json
import os

from datasets import load_dataset

from config import DATA_DIR, DATASET_NAME, SEED, TEST_SIZE, TRAIN_SIZE, VAL_SIZE
from sql_tools import is_read_query, run_query, schema_only


def is_good(example):
    """Keep a row only if its own answer runs and returns something."""
    if not is_read_query(example["sql"]):
        return False
    rows, error = run_query(example["sql_context"], example["sql"])
    if error or not rows:
        return False
    # An answer that is only NULLs is too easy to match by accident.
    return any(value is not None for row in rows for value in row)


def simplify(example):
    return {
        "question": example["sql_prompt"].strip(),
        "schema": schema_only(example["sql_context"]),
        "context": example["sql_context"],
        "sql": example["sql"].strip(),
        "complexity": example["sql_complexity"],
    }


def save(name, rows):
    path = os.path.join(DATA_DIR, f"{name}.jsonl")
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"saved {len(rows):>6} rows to {path}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    raw = load_dataset(DATASET_NAME)

    clean = {}
    for split in ("train", "test"):
        kept = raw[split].filter(is_good, num_proc=2)
        print(f"{split}: kept {len(kept)} of {len(raw[split])} rows")
        clean[split] = [simplify(row) for row in kept.shuffle(seed=SEED)]

    # Never test on a question the model could have seen in training.
    test = clean["test"][:TEST_SIZE]
    test_questions = {row["question"].lower() for row in test}
    pool = [r for r in clean["train"] if r["question"].lower() not in test_questions]
    print(f"removed {len(clean['train']) - len(pool)} training rows that repeat a test question")

    save("train", pool[:TRAIN_SIZE])
    save("val", pool[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE])
    save("test", test)


if __name__ == "__main__":
    main()
