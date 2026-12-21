"""Quick checks for the helpers. Run with: python -m pytest"""

from sql_tools import clean_answer, run_query, same_result, schema_only, split_statements

CONTEXT = (
    "CREATE TABLE beds (state TEXT, beds INT); "
    "INSERT INTO beds VALUES ('Texas; TX', 85000), ('Ohio', 70000);"
)


def test_split_ignores_semicolons_inside_text():
    assert len(split_statements(CONTEXT)) == 2


def test_schema_only_drops_the_rows():
    assert schema_only(CONTEXT) == "CREATE TABLE beds (state TEXT, beds INT);"


def test_run_query_returns_rows():
    assert run_query(CONTEXT, "SELECT SUM(beds) FROM beds") == ([(155000,)], None)


def test_run_query_reports_errors_and_blocks_writes():
    assert run_query(CONTEXT, "SELECT nope FROM beds")[1]
    assert run_query(CONTEXT, "DROP TABLE beds")[1] == "not a SELECT query"
    assert run_query(CONTEXT, "WITH x AS (SELECT 1) DELETE FROM beds")[1]


def test_runaway_query_is_stopped():
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n"
    assert run_query(CONTEXT, endless, timeout=0.2)[1]


def test_clean_answer_handles_chatty_replies():
    assert clean_answer("Here you go, with joins:\n```sql\nSELECT 1;\n```") == "SELECT 1;"
    assert clean_answer("Sure, working with beds: SELECT 1; SELECT 2;") == "SELECT 1;"
    assert clean_answer("<think>\n\n</think>\n\nWITH t AS (SELECT 1) SELECT * FROM t").startswith("WITH t")


def test_same_result_checks_order_only_when_asked():
    assert same_result([(1,), (2,)], [(2,), (1,)], order_matters=False)
    assert not same_result([(1,), (2,)], [(2,), (1,)], order_matters=True)
    assert same_result([(0.1 + 0.2,)], [(0.3,)], order_matters=True)
