"""Run each model on the test questions and check the answers.

We do not compare text. We run both queries and compare the rows that come back.

python score.py base        the original model, just asked nicely
python score.py few_shot    the original model, with 3 solved examples in the prompt
python score.py tuned       the original model plus our LoRA adapter
"""

import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import ADAPTER_DIR, DATA_DIR, MODEL_NAME, RESULTS_DIR, build_messages
from sql_tools import clean_answer, run_query, same_result

BATCH_SIZE = 32


def read_jsonl(name):
    with open(f"{DATA_DIR}/{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def load_model(tuned):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype)
    if tuned:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER_DIR).merge_and_unload()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), tokenizer


def add_examples(messages, solved):
    """Few-shot prompt: put solved question and answer pairs before the real one."""
    shots = []
    for row in solved:
        shots.append(build_messages(row["schema"], row["question"])[1])
        shots.append({"role": "assistant", "content": row["sql"]})
    return [messages[0], *shots, messages[1]]


@torch.no_grad()
def generate(model, tokenizer, conversations):
    text = tokenizer.apply_chat_template(
        conversations, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    batch = tokenizer(text, return_tensors="pt", padding=True, add_special_tokens=False)
    output = model.generate(
        **batch.to(model.device),
        max_new_tokens=256,
        do_sample=False,  # always pick the most likely token, so runs are repeatable
        temperature=None, top_p=None, top_k=None,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = output[:, batch["input_ids"].shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def grade(row, reply):
    sql = clean_answer(reply)
    expected, _ = run_query(row["context"], row["sql"])
    actual, error = run_query(row["context"], sql)
    correct = error is None and same_result(
        expected, actual, order_matters="ORDER BY" in row["sql"].upper()
    )
    return {
        "question": row["question"], "schema": row["schema"],
        "complexity": row["complexity"], "expected_sql": row["sql"],
        "model_sql": sql, "runs": error is None, "correct": correct, "error": error,
    }


def main(mode):
    model, tokenizer = load_model(tuned=mode == "tuned")
    test = read_jsonl("test")
    solved = read_jsonl("train")[:3] if mode == "few_shot" else []

    graded = []
    for i in range(0, len(test), BATCH_SIZE):
        rows = test[i:i + BATCH_SIZE]
        chats = [build_messages(r["schema"], r["question"]) for r in rows]
        if solved:
            chats = [add_examples(chat, solved) for chat in chats]
        replies = generate(model, tokenizer, chats)
        graded += [grade(row, reply) for row, reply in zip(rows, replies)]

    scores = {
        "mode": mode,
        "questions": len(graded),
        "runs": sum(g["runs"] for g in graded),
        "correct": sum(g["correct"] for g in graded),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/{mode}.jsonl", "w") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")
    print(f"{mode}: {scores['runs']}/{len(graded)} queries run, "
          f"{scores['correct']}/{len(graded)} give the right answer")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tuned")
