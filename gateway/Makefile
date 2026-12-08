.PHONY: hooks install env dev test lint format typecheck check docker-up docker-down smoke

hooks:
	git -C .. config core.hooksPath .githooks

install:
	uv sync --all-groups

env:
	@test -f .env || cp .env.example .env
	uv run python scripts/gen_env.py

dev:
	uv run uvicorn app.main:app --reload --port 8000

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .

typecheck:
	uv run mypy app

check: lint typecheck test

docker-up: env
	docker compose up -d --build --wait

docker-down:
	docker compose down

smoke:
	curl -fsS http://127.0.0.1:8000/health
