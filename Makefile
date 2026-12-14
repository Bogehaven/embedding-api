.DEFAULT_GOAL := help
.PHONY: help install install-gpu run test test-slow lint fmt typecheck check docker-build docker-run compose canary loadtest

help: ## Show targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install deps (CPU torch)
	uv sync --extra cpu
install-gpu: ## Install deps (CUDA torch)
	uv sync --extra gpu
run: ## Run the API on :8000 with readable logs
	EMBED_LOG_FORMAT=console uv run embedding-api
test: ## Fast unit/API tests (fake model, ~2s)
	uv run pytest
test-slow: ## Integration tests against the real model
	uv run pytest -m slow
lint: ## Ruff lint + format check
	uv run ruff check src tests scripts && uv run ruff format --check src tests scripts
fmt: ## Auto-format
	uv run ruff format src tests scripts && uv run ruff check --fix src tests scripts
typecheck: ## mypy --strict
	uv run mypy
check: lint typecheck test ## Everything CI runs (minus slow tests)
docker-build: ## Build the CPU image (model baked in)
	docker build -t embedding-api .
docker-run: ## Run the image on :8000
	docker run --rm -p 8000:8000 embedding-api
compose: ## API + Prometheus with alert rules
	docker compose up --build
canary: ## Synthetic correctness check against a running API
	uv run python scripts/canary.py --url http://localhost:8000
loadtest: ## Load test a running API (needs oha)
	scripts/loadtest.sh http://localhost:8000 1 32 64
