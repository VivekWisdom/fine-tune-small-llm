"""Use the fine-tuned model on your own tables."""

from config import build_messages
from score import generate, load_model
from sql_tools import clean_answer

SCHEMA = """CREATE TABLE orders (id INT, customer TEXT, city TEXT, amount INT, order_date DATE);"""
QUESTION = "Which 3 cities spent the most in total?"

if __name__ == "__main__":
    model, tokenizer = load_model(tuned=True)
    reply = generate(model, tokenizer, [build_messages(SCHEMA, QUESTION)])[0]
    print("Question:", QUESTION)
    print("SQL:     ", clean_answer(reply))
