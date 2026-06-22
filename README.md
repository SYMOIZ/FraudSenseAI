# FraudSenseAI - Intelligent Financial Fraud Detection

**DWDM Lab Session 15 | Iqra University | Department of Computer Science**

AI-powered fraud detection platform using Bidirectional LSTM, Random Forest, FastAPI, and Streamlit.

---

## Architecture

```
Raw Transactions
       |
       v
[Data Preprocessing]  <- StandardScaler, missing value imputation
       |
   +---+---+
   |       |
[SMOTE]  [Sequences]
   |       |
  [RF]  [LSTM]       <- Bidirectional LSTM with class_weight
   |       |
   +---+---+
       |
[Risk Scorer]        <- 0-100 score, Low/Medium/High classification
       |
  [FastAPI]          <- REST endpoints
       |
[Streamlit]          <- Interactive dashboard
```

## Quick Start (Local)

```bash
# 1. Clone & install
cd FraudSenseAI
pip install -r requirements.txt

# 2. Copy environment config
cp .env.example .env

# 3. Train models (generates synthetic data automatically)
python training/train.py

# 4. Start FastAPI backend
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 5. Start Streamlit dashboard (new terminal)
streamlit run dashboard/app.py
```

## With Real Kaggle Dataset

```bash
# Download: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Place creditcard.csv in data/ folder, then:
python training/train.py --data data/creditcard.csv
```

Or auto-download with kagglehub (requires Kaggle account):
```python
import kagglehub
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
# Then: python training/train.py --data <path>/creditcard.csv
```

## Docker Deployment

```bash
# Build and run full stack
docker compose up --build -d

# Services:
#   API:       http://localhost:8000
#   Dashboard: http://localhost:8501
#   API Docs:  http://localhost:8000/docs

# Train inside Docker
docker compose run --rm training

# View logs
docker compose logs -f

# Stop
docker compose down
```

## API Endpoints

| Method | Endpoint         | Description                    |
|--------|-----------------|--------------------------------|
| GET    | /health          | Health check                   |
| GET    | /metrics         | Model performance metrics      |
| POST   | /predict         | Single transaction prediction  |
| POST   | /risk-score      | Risk score for transaction     |
| POST   | /batch-predict   | Batch predictions (max 1000)   |

### Example: POST /predict

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"V1": -1.36, "V2": -0.07, "Amount": 149.62}'
```

Response:
```json
{
  "fraud_probability": 0.0023,
  "risk_score": 0.1,
  "risk_level": "Low",
  "is_fraud": false,
  "model_used": "RandomForest",
  "threshold": 0.234
}
```

## Environment Variables

See `.env.example` for full list. Key variables:

| Variable          | Default                    | Description             |
|-------------------|----------------------------|-------------------------|
| DATA_MODE         | synthetic                  | synthetic or real       |
| DATASET_PATH      | data/creditcard.csv        | CSV path                |
| EPOCHS            | 20                         | LSTM training epochs    |
| LSTM_UNITS        | 64                         | LSTM hidden units       |
| SEQUENCE_LENGTH   | 5                          | Transactions per window |
| RANDOM_SEED       | 42                         | Reproducibility seed    |

## CI/CD Pipeline (GitHub Actions)

```
push to main
    |
    +-> Lint (ruff)
    +-> Unit Tests (pytest)
    +-> Integration (E2E training + API tests)
    +-> Docker Build
    +-> Publish to Docker Hub
    +-> Deploy to Render
```

**Required GitHub Secrets:**
- `DOCKERHUB_USERNAME` - Docker Hub username
- `DOCKERHUB_TOKEN` - Docker Hub access token
- `RENDER_DEPLOY_HOOK` - Render deploy webhook URL (optional)

## Cloud Deployment

### Streamlit Cloud
1. Push to GitHub
2. Go to share.streamlit.io
3. Connect repo, set main file: `dashboard/app.py`
4. Add environment variables in Streamlit settings

### Render
1. Create Web Service pointing to repo
2. Build command: `pip install -r requirements.txt && python training/train.py`
3. Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`

### Railway
```bash
railway init
railway up
```

### Azure App Service
```bash
az webapp up --name fraudsense-api --runtime PYTHON:3.11
```

## Project Structure

```
FraudSenseAI/
├── ml/                     # Machine learning modules
│   ├── data_generator.py   # Synthetic data generation
│   ├── preprocessor.py     # Preprocessing & normalization
│   ├── lstm_model.py       # Bidirectional LSTM model
│   ├── rf_model.py         # Random Forest model
│   ├── risk_scorer.py      # Risk scoring engine
│   └── visualizer.py       # Plot generation
├── api/                    # FastAPI backend
│   ├── main.py             # App & endpoints
│   └── models.py           # Pydantic schemas
├── dashboard/              # Streamlit UI
│   └── app.py
├── training/               # Training pipeline
│   └── train.py
├── tests/                  # Test suite
│   ├── test_pipeline.py
│   └── test_api.py
├── outputs/                # Generated models & plots
│   └── plots/
├── data/                   # Dataset storage
├── .github/workflows/      # CI/CD
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
└── .env.example
```

## Troubleshooting

| Problem | Solution |
|---------|---------|
| `Models not loaded` | Run `python training/train.py` first |
| LSTM recall=0 | Training used correct class_weight; threshold auto-optimized |
| OOM during training | Reduce BATCH_SIZE or LSTM_UNITS in .env |
| Streamlit not showing plots | Ensure `outputs/plots/` exists and training completed |
| Docker build fails | Check Docker version >= 20, ensure ports 8000/8501 free |

## Dataset

**Credit Card Fraud Detection** (Kaggle: mlg-ulb/creditcardfraud)
- 284,807 transactions | 492 fraud (0.173%)
- 28 PCA features V1-V28 + Time + Amount
- Without Kaggle: synthetic data with identical schema generated automatically
