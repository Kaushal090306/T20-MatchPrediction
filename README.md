# T20 Match Prediction and Analytics Platform

End-to-end data and AI platform for T20 cricket analytics, match outcome prediction, and interactive insights.

The project combines:
- Data engineering (Bronze -> Silver -> Gold warehouse pipeline)
- Machine learning (clustering, association rules, prediction models)
- API services (FastAPI backend)
- Interactive dashboards (Streamlit + React frontend)
- Retrieval-augmented generation (ChromaDB + Gemini)

## Dataset

Primary match dataset source:
- https://cricsheet.org/matches

This repository is configured to exclude raw dataset files and other heavy/generated artifacts from Git tracking.

## Project Objectives

- Build a reproducible cricket analytics data pipeline
- Create reliable predictive models for T20 match scenarios
- Serve analytics and model outputs through APIs and dashboards
- Provide natural-language insights using a RAG layer

## System Architecture

1. Ingestion
	- Match data is loaded from raw files into PostgreSQL Bronze tables.
2. Transformation
	- Bronze data is standardized and cleaned into Silver.
	- Silver is modeled into Gold fact/dimension tables for analytics.
3. Analytics and ML
	- Feature engineering, clustering, association mining, and model training.
4. Serving
	- FastAPI exposes prediction and analytics endpoints.
	- Streamlit and React provide visualization and user interaction.
5. GenAI
	- ChromaDB stores vectorized knowledge.
	- Gemini-backed RAG engine answers cricket questions from warehouse context.

## Technology Stack

- Python (ETL, ML, API, dashboard)
- PostgreSQL 15 (warehouse)
- FastAPI + Uvicorn (backend)
- Streamlit (analytics dashboard)
- React + Vite + Tailwind (frontend)
- ChromaDB (vector store)
- Docker Compose (local orchestration)

## Repository Structure

```
src/
  api/            FastAPI backend
  dashboard/      Streamlit dashboard app and pages
  ingestion/      warehouse schema and load orchestration
  etl/            bronze->silver and silver->gold transforms
  ml/             feature engineering and model training
  genai/          knowledge base indexing and RAG engine
frontend/         React dashboard frontend
docker/           Dockerfiles for API and dashboard
data/             local raw files and Chroma persistence (ignored in git)
models/           trained model artifacts (ignored in git)
results/          generated reports/metrics (ignored in git)
```

## Environment Variables

Create a local `.env` file in the project root:

```
POSTGRES_DB=t20
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_HOST=localhost
POSTGRES_PORT=15432

GEMINI_API_KEY=your_google_api_key
GEMINI_MODEL=gemini-2.5-flash

DEFAULT_GENDER=male
API_DATA_CACHE_TTL_SECONDS=120
API_RESPONSE_CACHE_TTL_SECONDS=180
API_PREWARM_DASHBOARD=1
API_CACHE_REFRESH_URL=http://localhost:8001/cache/refresh
```

## Local Setup (Without Docker)

### 1) Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

### 3) Start PostgreSQL

Use local PostgreSQL or start only the database service via Docker Compose.

```powershell
docker compose up -d postgres
```

### 4) Refresh the warehouse

```powershell
./refresh_warehouse.ps1
```

### 5) Run API

```powershell
uvicorn src.api.main:app --host 0.0.0.0 --port 8001 --reload
```

### 6) Run Streamlit dashboard

```powershell
streamlit run src/dashboard/app.py
```

### 7) Run React frontend

```powershell
cd frontend
npm install
npm run dev
```

## Docker Setup

Bring up the complete stack:

```powershell
docker compose up -d --build
```

Default services:
- API: http://localhost:8001
- Streamlit Dashboard: http://localhost:8501
- ChromaDB: http://localhost:8002
- PostgreSQL: localhost:15432

## Data Refresh Pipeline

One-command refresh:

```powershell
./refresh_warehouse.ps1
```

Direct Python entry:

```powershell
python src/ingestion/refresh_pipeline.py
```

Useful options:

```powershell
./refresh_warehouse.ps1 -NoReset
./refresh_warehouse.ps1 -SkipQualityChecks
./refresh_warehouse.ps1 -SkipVerify
./refresh_warehouse.ps1 -RefreshKb
./refresh_warehouse.ps1 -RefreshApiCache
./refresh_warehouse.ps1 -MaxMatches 200
```

Default pipeline flow:
1. Test database connection
2. Recreate Bronze/Silver/Gold schemas
3. Load raw files to Bronze
4. Transform Bronze to Silver
5. Transform Silver to Gold
6. Run quality checks
7. Verify warehouse output

## Machine Learning Outputs

Typical generated artifacts include:
- Player clusters
- Association rules
- SHAP feature importance
- Model performance metrics and quality reports

Artifacts are generated locally and excluded from version control by default.

## API and Dashboard Capabilities

- Team/match analytics endpoints
- Model-driven prediction support
- Cached responses for faster repeated queries
- Gender-scoped model and result loading
- Streamlit analytical views and React UI visualization

## Git and Contribution Notes

- Do not commit secrets (`.env`) or local runtime data.
- Do not commit `data/`, `models/`, `results/`, and other generated outputs.
- Keep pull requests focused and include a short summary of ETL/ML/API impact.

## License

Add your preferred license (MIT/Apache-2.0/etc.) before public release.
