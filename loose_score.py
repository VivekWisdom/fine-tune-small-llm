"""Optional: a kinder way to grade the same answers.

score.py is strict. If the reference returns (country, count) and the model
returns only (count), that is marked wrong. Here we forgive missing or extra
columns and column order, and check whether the shared columns match.
"""

import json
from itertools import islice, permutations

from config import DATA_DIR, RESULTS_DIR
from sql_tools import _tidy, run_query


def roughly_same(expected, actual):
    if len(expected) != len(actual):
        return False
    if not expected:
        return True
    few, many = sorted([_tidy(expected), _tidy(actual)], key=lambda rows: len(rows[0]))
    target = sorted(few, key=repr)
    choices = permutations(range(len(many[0])), len(few[0]))
    return any(
        sorted([tuple(row[c] for c in cols) for row in many], key=repr) == target
        for cols in islice(choices, 50_000)
    )


if __name__ == "__main__":
    test = [json.loads(line) for line in open(f"{DATA_DIR}/test.jsonl")]
    for mode in ("base", "few_shot", "tuned"):
        answers = [json.loads(line) for line in open(f"{RESULTS_DIR}/{mode}.jsonl")]
        loose = 0
        for row, answer in zip(test, answers):
            expected, _ = run_query(row["context"], row["sql"])
            actual, error = run_query(row["context"], answer["model_sql"])
            loose += error is None and roughly_same(expected, actual)
        strict = sum(a["correct"] for a in answers)
        print(f"{mode:>8}: strict {strict}/{len(test)}, loose {loose}/{len(test)}")
