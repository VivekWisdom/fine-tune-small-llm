# Fine-tune a small LLM to write SQL

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VivekWisdom/fine-tune-small-llm/blob/main/notebooks/fine_tune_small_llm.ipynb)

This repo takes [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), a small open model, and teaches it to turn plain English questions into SQL. Training takes 25 minutes on a free Colab T4 GPU.

It goes with a step-by-step post on [vivekwisdom.com](https://vivekwisdom.com/fine-tune-small-llm-to-write-sql/).

![How it works](images/how-it-works.png)

## Results

500 test questions the model never saw in training. An answer is correct if the query returns the same rows as the reference query.

| Setup | Query runs | Correct (strict) | Correct (columns may differ) |
|---|---|---|---|
| Base model, plain prompt | 458 | 212 (42.4%) | 256 (51.2%) |
| Base model, 3 solved examples in the prompt | 444 | 184 (36.8%) | 241 (48.2%) |
| **Fine-tuned model, plain prompt** | **490** | **310 (62.0%)** | **349 (69.8%)** |

This is one training run with one random seed. Your numbers may differ by a few points. Every graded answer is in [`results/`](results).

## Run it

The easiest way is the Colab notebook above. Pick a T4 GPU and run the cells from top to bottom.

On your own machine, install [PyTorch](https://pytorch.org/get-started/locally/) first, then:

```bash
pip install -r requirements.txt
python prepare_data.py      # download and clean the data
python score.py base        # score before training
python score.py few_shot    # same model, 3 solved examples in the prompt
python train.py             # fine-tune with LoRA
python score.py tuned       # score after training
python ask.py               # try your own table and question
```

## Files

| File | What it does |
|---|---|
| `config.py` | Every setting, plus the prompt |
| `sql_tools.py` | Runs SQL in a throwaway SQLite database |
| `prepare_data.py` | Keeps only the examples whose own answer works |
| `train.py` | LoRA fine-tuning with TRL |
| `score.py` | Runs the model's SQL and compares the rows |
| `loose_score.py` | Grades again, forgiving missing or extra columns |
| `ask.py` | Uses the trained model on your own schema |
| `test_sql_tools.py` | Tests for the helpers (`python -m pytest`) |

## Good to know

- The model only sees table and column names, never the rows.
- 62% is not enough to run without a person checking. On a real database, use a read-only account.
- Some reference answers in the dataset are imperfect, so 100% is not possible on this test.

## Credits

- Model: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) by the Qwen team, Apache 2.0.
- Data: [synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) by Gretel, Apache 2.0. The files in `results/` contain questions, table schemas and reference queries from its test set, together with our model outputs.
- The code in this repo is under the MIT licence.
