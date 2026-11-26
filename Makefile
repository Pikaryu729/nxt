.PHONY: sync sync-train test lint format ingest cycle status clean

sync:
	uv sync --extra dev

sync-train:
	uv sync --extra dev --extra train

test:
	uv run pytest

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

ingest:
	uv run nxt ingest

cycle:
	uv run nxt cycle

status:
	uv run nxt status

clean:
	rm -rf .pytest_cache .ruff_cache dist build
