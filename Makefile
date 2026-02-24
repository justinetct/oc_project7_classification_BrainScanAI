.PHONY: install test lint format smoke notebook tree

install:
	poetry install

test:
	poetry run pytest -q

lint:
	poetry run ruff check src tests scripts

format:
	poetry run black src tests scripts

smoke:
	poetry run python scripts/smoke_test.py

notebook:
	poetry run jupyter notebook

tree:
	find . -maxdepth 3 | sort
