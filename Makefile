.PHONY: lint test eval eval-sql smoke

lint:
	ruff check .

test:
	pytest

# Golden-query evaluation: calls a real LLM (see tests/eval/run.py). Needs chroma + embedder.
eval:
	python -m tests.eval.run --out eval_results.json

# Same without the embedding model: SQL / investigation / follow-up cases only.
eval-sql:
	python -m tests.eval.run --skip-vector --out eval_results.json

# Six real queries through every route; a quick end-to-end sanity check.
smoke:
	python -m scripts.smoke
