################################################################################
# FraudSenseAI - Makefile
# Usage: make <target>
################################################################################

.PHONY: help install train api dashboard docker-up docker-down test lint clean

PYTHON  = python
PIP     = pip
UVICORN = uvicorn

help:
	@echo ""
	@echo "FraudSenseAI - Available Commands"
	@echo "----------------------------------"
	@echo "  make install      Install all dependencies"
	@echo "  make train        Run full ML training pipeline"
	@echo "  make api          Start FastAPI backend  (http://localhost:8000)"
	@echo "  make dashboard    Start Streamlit dashboard (http://localhost:8501)"
	@echo "  make docker-up    Start full stack with Docker Compose"
	@echo "  make docker-down  Stop Docker Compose services"
	@echo "  make test         Run test suite"
	@echo "  make lint         Run ruff linter"
	@echo "  make clean        Remove generated outputs"
	@echo ""

install:
	$(PIP) install -r requirements.txt

train:
	$(PYTHON) training/train.py

train-kaggle:
	$(PYTHON) training/train.py --data data/creditcard.csv

api:
	$(UVICORN) api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	streamlit run dashboard/app.py --server.port 8501

docker-up:
	docker compose up --build -d
	@echo "Services:"
	@echo "  API:       http://localhost:8000"
	@echo "  Dashboard: http://localhost:8501"
	@echo "  API Docs:  http://localhost:8000/docs"

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

docker-train:
	docker compose run --rm training

test:
	pytest tests/ -v --tb=short

lint:
	ruff check ml/ api/ dashboard/ training/ --select E,F,W --ignore E501

clean:
	rm -rf outputs/ data/synthetic_fraud.csv __pycache__
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

.env:
	cp .env.example .env
	@echo ".env created from .env.example"
