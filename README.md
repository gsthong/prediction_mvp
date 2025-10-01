# NLP Prediction Market MVP

## Quickstart
### Python
1. Python 3.10+
2. Setup venv & install:
	- **Windows:**
	  ```powershell
	  scripts\setup.ps1
	  ```
	- **macOS/Linux:**
	  ```bash
	  bash scripts/setup.sh
	  ```
3. Run server:
	```bash
	uvicorn app.main:app --reload
	```
4. Run demo:
	```bash
	python scripts/run_demo.py
	```
5. Run tests:
	```bash
	pytest -q
	```

### VS Code
- Use **Run Task** (Ctrl+Shift+B) for:
  - Install requirements
  - Run server
  - Run tests
  - Format (black+ruff+isort)
- Debug with launch configs: "Debug Uvicorn", "Python: tests"

### Docker
1. Build & run:
	```bash
	docker-compose up --build
	```
2. App runs at [http://localhost:8000](http://localhost:8000)

## Endpoints
- `POST /ingest` — Ingest sample, update model
- `POST /predict` — Predict probability
- `GET /market/price` — Get market price
- `POST /market/trade` — Trade YES/NO
- `POST /run/decision` — End-to-end decision
- `POST /model/save` — Save model
- `POST /model/load` — Load model
- `GET /health` — Health check

## Features
- FinBERT-powered sentiment extraction (default)
- Rule-based macro features
- Fully typed, robust API

## Housekeeping
- `.editorconfig`, `.gitignore`, `pyproject.toml`, pre-commit hooks
- VS Code tasks, launch configs, settings

## Notes
- Easily swap out feature extraction for LLMs or other models
