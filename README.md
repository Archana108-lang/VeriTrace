# PricePulse AI
### Dynamic Pricing and Revenue Optimization System

**Forecast demand · Optimize prices · Monitor market signals**

![Python](https://img.shields.io/badge/Python-3.12-3776AB) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange) ![Random Forest](https://img.shields.io/badge/ML-Random%20Forest-green) ![SHAP](https://img.shields.io/badge/Explainability-SHAP-783c56) ![SQLite](https://img.shields.io/badge/Database-SQLite-003B57) ![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED)

[Overview](#01--project-overview) · [Features](#02--core-features) · [Screenshots](#03--application-screenshots) · [Setup](#07--getting-started) · [Models](#10--models-and-datasets) · [Explainability](#11--explainability-with-shap)

> **Prototype notice:** PricePulse AI is an educational retail simulation using synthetic data. Recommended prices and estimated revenue are not validated commercial outcomes. No real storefront or paid cloud service is connected.

## 01 · Project overview

PricePulse AI is a local machine learning application for dynamic retail pricing. It combines demand forecasting, price elasticity modeling, competitor price signals, inventory-aware revenue optimization and explainable AI in a responsive dashboard. It demonstrates pricing decisions across a catalogue of 50,000 synthetic SKUs without paid AWS services.

## 02 · Core features

| Feature | Description |
|---|---|
| Product catalogue | Search 50,000 synthetic SKUs |
| Demand forecasting | XGBoost and Random Forest regression |
| Price elasticity | Category-level demand sensitivity estimates |
| Revenue optimization | Compare feasible prices using inventory-capped expected sales |
| Competitor intelligence | Simulated competitor quote API |
| Flash sale detection | Identify demand spikes and prevent flash-related price increases |
| Inventory management | Stockout alerts and restock recommendations |
| Explainable AI | SHAP demand feature contributions |
| Dashboard | HTML, CSS, JavaScript and Streamlit analytics |
| Pricing history | SQLite records with refresh, individual and bulk deletion |
| Event streaming | Optional Kafka pipeline and Redis cache |
| Monitoring | Prometheus and Grafana configurations |

## 03 · Application screenshots

Add screenshots of the running application to `docs/images/` and uncomment the corresponding references.

### 3.1 Overview dashboard
<img width="926" height="231" alt="image" src="https://github.com/user-attachments/assets/34cdf728-de63-4aa5-9077-bb6f812623bf" />

### 3.2Transaction Analysis and AI Risk Assessment
<img width="945" height="421" alt="image" src="https://github.com/user-attachments/assets/61401766-40f1-4f45-b323-e6c7bdefb311" />


### 3.3 Transaction Audit History
<img width="948" height="411" alt="image" src="https://github.com/user-attachments/assets/4df21e4f-3476-45fa-8d6a-72220420c6b5" />


## 04 · Technology stack

| Layer | Technology |
|---|---|
| Programming | Python 3.12 |
| Backend | FastAPI, Uvicorn |
| Machine learning | XGBoost, Random Forest, scikit-learn |
| Data processing | Pandas, NumPy |
| Explainability | SHAP |
| Frontend | HTML, CSS, JavaScript, Streamlit |
| Database and cache | SQLite, Redis |
| Event streaming | Apache Kafka |
| Monitoring | Prometheus, Grafana |
| Deployment | Docker Compose, local CPU |
| Development | VS Code, Git, GitHub |

## 05 · System architecture

```mermaid
flowchart TD
    A[Web dashboard] --> B[FastAPI]
    K[Synthetic market events] --> L[Kafka consumer]
    L --> B
    B --> C[Input validation]
    C --> D[Selected demand model]
    D --> E[Elasticity and candidate price evaluation]
    E --> F[Inventory and flash sale safeguards]
    F --> G[Price recommendation]
    D --> H[SHAP explanations]
    H --> G
    G --> A
    B --> I[(SQLite history)]
    B --> J[(Optional Redis cache)]
    B --> M[Prometheus]
    M --> N[Grafana]
    B --> O[Streamlit analytics]
```

## 06 · Project structure

```text
PricePulse-AI/
├── main.py                 # FastAPI application
├── main_schema.py          # Input validation
├── pricing_engine.py       # Forecasting and optimization
├── index.html              # Web dashboard
├── streamlit_app.py        # Analytics dashboard
├── generate_dataset.py     # Synthetic data generation
├── train_model.py          # Model training
├── evaluate_policy.py      # Pricing policy evaluation
├── benchmark.py            # HTTP latency testing
├── retrain.py              # Candidate retraining
├── competitor_monitor.py   # Mock competitor API
├── kafka_producer.py       # Synthetic market events
├── kafka_consumer.py       # Event processing
├── data/                   # Catalogue, history and test reports
├── models/                 # Locally generated model artifacts
├── grafana/                # Dashboard and provisioning
├── tests/test_api.py       # API tests
├── prometheus.yml
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

## 07 · Getting started

### Prerequisites

Python 3.12 (64-bit), Git, VS Code and sufficient local storage. Docker Desktop with WSL2 is optional for streaming and monitoring. Extract the project ZIP or clone your repository, then open the project folder in VS Code.

### Windows PowerShell setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Using the virtual environment Python directly avoids activation-policy errors. Windows installation has not been runtime-tested.

## 08 · Running the application

Train compatible model artifacts before starting the API. The supplied ZIP includes synthetic datasets, but not trained model binaries.

```powershell
.\.venv\Scripts\python.exe train_model.py --max-rows 30000
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser. Do not open `index.html` directly or use Live Server for API requests.

### Streamlit analytics

Keep FastAPI running and open another terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open http://localhost:8501.

### Optional Docker deployment

Stop manually running servers before starting containers.

```powershell
docker compose --profile streaming up --build
```

| Service | Local address |
|---|---|
| FastAPI | http://localhost:8000 |
| Streamlit | http://localhost:8501 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

Stop with `docker compose --profile streaming down`. Docker integration is not runtime-verified.

## 09 · Application workflow

1. Search and select a product SKU.
2. Enter current price, competitor price, inventory and market signals.
3. Submit the pricing request.
4. Forecast demand and estimate price sensitivity.
5. Evaluate feasible candidate prices and apply pricing safeguards.
6. Review the recommendation, expected revenue, SHAP contributions and inventory alerts.
7. View or manage saved pricing history.

The engine evaluates 41 candidate prices, with a 5% cost markup floor, a reference-price range of ±20%, a per-event movement cap of ±10% and a competitor ceiling of +10%. Conflicting constraints or zero stock result in HOLD / REVIEW. Flash sales are detected using at least three times baseline clicks and at least ten recent orders; flash-related price increases are prohibited.

## 10 · Models and datasets

| Model | Purpose |
|---|---|
| XGBoost | Demand regression; selected using validation MAE |
| Random Forest | Alternative demand regression model |
| Log-log regression | Category-level price elasticity estimation |

The synthetic dataset contains 50,000 unique SKUs and 300,000 observations across six fictional windows. Features include base price, price ratio, competitor ratio, clicks, recent orders, season, hour, aggregate segment mix and category. Inventory and cost are used in optimization constraints. Training uses windows 0–3, validation uses window 4 and testing uses window 5. The reported training run used 30,000 sampled training rows and 50,000 test rows.

Regenerate data if missing:

```powershell
.\.venv\Scripts\python.exe generate_dataset.py
.\.venv\Scripts\python.exe train_model.py --max-rows 30000
```

## 11 · Explainability with SHAP

SHAP explains how individual features contribute to the selected model's demand forecast at the current price. Positive contributions increase predicted demand and negative contributions decrease it relative to the model baseline. Values are expressed in demand units, not price changes or causal effects. The final recommendation also depends on elasticity, inventory and pricing constraints, which SHAP does not fully explain.

## 12 · API documentation

Interactive API documentation: http://127.0.0.1:8000/docs

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Web dashboard |
| GET | `/products` | Search catalogue |
| GET | `/products/{sku}` | Product details |
| POST | `/predict` | Generate pricing recommendation |
| GET | `/history` | Retrieve pricing records |
| DELETE | `/history/{record_id}` | Delete one record |
| DELETE | `/history` | Clear pricing history |
| GET | `/latest/{sku}` | Latest recommendation |
| GET | `/evaluation` | Model evaluation |
| GET | `/metrics` | Prometheus metrics |

## 13 · Testing and evaluation

### Measured model results

| Model | Validation MAE | Test MAE | Test RMSE |
|---|---:|---:|---:|
| XGBoost | 4.323 | 4.345 | 5.605 |
| Random Forest | 4.490 | 4.494 | 5.815 |

### Business targets versus measured results

| Metric | Target | Result |
|---|---|---|
| Catalogue size | 50,000 SKUs | 50,000 |
| Revenue uplift | 10–20% | 6.79% simulated |
| Stockout reduction | 15% | 5.48% increase in simulation |
| HTTP inference latency | Under 1 second | 116.54 ms P95 |
| Market-event updates | Within seconds | Not verified |

The pricing simulation uses 500 held-out synthetic SKUs. The HTTP benchmark used 40 requests and four workers. These results do not establish actual commercial uplift or full-catalogue concurrent throughput. Revenue and stockout targets were not achieved.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe evaluate_policy.py
# Run while FastAPI is listening:
.\.venv\Scripts\python.exe benchmark.py --requests 100 --workers 4
.\.venv\Scripts\python.exe retrain.py --seed 43
```

See `data/training_report.json`, `data/policy_report.json`, `data/benchmark_report.json` and `data/test_report.txt`. Retraining creates `models/candidate.joblib`; evaluate before manually promoting it and restarting the API.

## 14 · Security and privacy

- Use synthetic or appropriately authorized retail data only.
- Keep credentials, virtual environments, local databases and generated model artifacts out of Git.
- Pricing records are stored in `pricing.db`; deletion is permanent. Back up important records before deleting.
- Run locally. The prototype lacks production authentication and TLS.
- Use a common product price rather than individualized pricing; review fairness before commercial use.

## 15 · Limitations

- Competitor prices, clicks, orders and demand are simulated.
- Forecasting is next-window regression, not full multi-horizon time-series forecasting.
- Expected revenue is not realized revenue; stockout reduction remains below target.
- Kafka, Redis, Streamlit, Prometheus, Grafana and Docker runtime integration remain unverified.
- No real storefront, automatic purchasing or order fulfilment integration is provided.
- Production throughput, causal elasticity and customer satisfaction require further validation.

## 16 · Future enhancements

- Validate on authorized real retail datasets and randomized pricing experiments.
- Improve inventory-aware optimization to reduce stockouts.
- Add multi-horizon seasonal forecasting and drift monitoring.
- Benchmark end-to-end streaming and full-catalogue throughput.
- Add authenticated access, audit controls and safe model promotion.
- Integrate authorized competitor APIs and measure realized revenue.

## 17 · Contributing

Fork the repository, create a feature branch, make changes, test locally and submit a pull request. Do not include credentials, confidential retail records or customer information in contributions.

## 18 · License

No license is specified here. Add a license if you intend to grant reuse permissions. Third-party dependencies remain subject to their respective licenses.

---

**PricePulse AI — Intelligent pricing and explainable retail revenue optimization.**
