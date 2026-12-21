"""All the settings in one place. Change things here, not in the other files."""

MODEL_NAME = "Qwen/Qwen3-0.6B"
DATASET_NAME = "gretelai/synthetic_text_to_sql"

ADAPTER_DIR = "sql-adapter"   # the trained LoRA adapter is saved here
DATA_DIR = "data"             # cleaned examples are saved here
RESULTS_DIR = "results"       # scores and predictions are saved here

TRAIN_SIZE = 10_000           # examples we learn from
VAL_SIZE = 200                # examples we use to watch for overfitting
TEST_SIZE = 500               # examples we score on, never seen in training
SEED = 42

SYSTEM_PROMPT = (
    "You write SQLite queries. Use only the tables you are given. "
    "Reply with one SQL query and nothing else."
)


def build_messages(schema, question):
    """The exact prompt we use in training, testing and real use."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Tables:\n{schema}\n\nQuestion: {question}"},
    ]
