# Credit Default Risk

This project estimates credit default probability with CatBoost. Its FastAPI service loads a trained model at startup and scores one applicant from 60 engineered features. The repository also contains data preparation, feature engineering, training, MLflow registration, and tests. The example request below uses synthetic values to show the input format.

## Three commands to a prediction

With Docker installed, run these commands in a terminal. The published image includes the model bundle, so no repository clone or training run is needed.

```bash
docker pull abdelhakiem/credit-default-risk-api:0.1.0
```

```bash
docker run --rm -d --name credit-default-risk-api -p 8000:8000 abdelhakiem/credit-default-risk-api:0.1.0
```

```bash
curl --retry 10 --retry-connrefused --retry-delay 2 -sS http://localhost:8000/predict -H 'Content-Type: application/json' --data-binary @- <<'JSON'
{"features":{
  "NAME_CONTRACT_TYPE":"Cash loans","CODE_GENDER":"F","FLAG_OWN_CAR":0,"FLAG_OWN_REALTY":1,
  "CNT_CHILDREN":1,"AMT_ANNUITY":25000,"AMT_GOODS_PRICE":450000,
  "NAME_TYPE_SUITE":"Unaccompanied","NAME_EDUCATION_TYPE":"Secondary / secondary special",
  "NAME_FAMILY_STATUS":"Married","NAME_HOUSING_TYPE":"House / apartment",
  "REGION_POPULATION_RELATIVE":0.018,"DAYS_REGISTRATION":-5000,"DAYS_ID_PUBLISH":-2000,
  "OWN_CAR_AGE":null,"FLAG_WORK_PHONE":0,"FLAG_CONT_MOBILE":1,"FLAG_PHONE":1,"FLAG_EMAIL":0,
  "OCCUPATION_TYPE":"Laborers","CNT_FAM_MEMBERS":3,"REGION_RATING_CLIENT_W_CITY":2,
  "REG_REGION_NOT_WORK_REGION":0,"REG_CITY_NOT_LIVE_CITY":0,"LIVE_CITY_NOT_WORK_CITY":0,
  "ORGANIZATION_TYPE":"Business Entity Type 3","EXT_SOURCE_1":0.5,"EXT_SOURCE_2":0.6,
  "EXT_SOURCE_3":0.4,"APARTMENTS_MEDI":0.1,"BASEMENTAREA_MEDI":0.05,
  "COMMONAREA_MEDI":0.02,"FLOORSMAX_MEDI":0.2,"FLOORSMIN_MEDI":0.1,
  "NONLIVINGAPARTMENTS_MEDI":0,"DEF_30_CNT_SOCIAL_CIRCLE":0,
  "OBS_60_CNT_SOCIAL_CIRCLE":0,"AMT_REQ_CREDIT_BUREAU_HOUR":0,
  "AMT_REQ_CREDIT_BUREAU_WEEK":0,"AMT_REQ_CREDIT_BUREAU_MON":0,
  "AMT_REQ_CREDIT_BUREAU_QRT":0,"AMT_REQ_CREDIT_BUREAU_YEAR":1,
  "NUM_DOCUMENTS":1,"BUREAU_NUM_CREDITS":2,"BUREAU_ACTIVE_CREDIT_COUNT":1,
  "PREV_APPROVED_COUNT":1,"PREV_APPROVED_REQUESTED_AMT_SUM":200000,
  "PREV_APPROVED_GRANTED_AMT_SUM":180000,"PREV_APPROVED_REQUESTED_AMT_MEAN":200000,
  "PREV_APPROVED_REQUESTED_TO_GRANTED_RATIO_MEAN":1.11,"PREV_APPROVAL_RATE":1,
  "CREDIT_CARD_AVG_UTILIZATION":0.25,"CREDIT_CARD_AVG_BALANCE":5000,
  "INSTALLMENT_LATE_PAYMENT_RATE":0,"AGE_YEARS":35,"EMPLOYMENT_YEARS":5,
  "CREDIT_TO_INCOME_RATIO":2,"ANNUITY_TO_INCOME_RATIO":0.12,
  "GOODS_TO_CREDIT_RATIO":0.9,"CREDIT_TO_ANNUITY_RATIO":18
}}
JSON
```

The response includes `default_probability` between 0 and 1, `model_version`, `review_flag`, and `decision_threshold`. The last two are currently `null` because no decision threshold is configured. The API expects engineered features, not raw application or history rows. Stop the container with `docker stop credit-default-risk-api`.

## Repository tree

```text
.
├── Dockerfile                 # API image and bundled model
├── .dockerignore              # Docker build exclusions
├── compose.yml                # Local API service
├── pyproject.toml             # Python project and dependencies
├── uv.lock                    # Locked dependencies
├── src/credit_default_risk/
│   ├── api/
│   │   ├── main.py            # Endpoints and startup
│   │   └── schemas.py         # Request and response models
│   ├── config.py              # Environment settings
│   ├── data.py                # Data split and preparation
│   ├── features.py            # Feature engineering
│   ├── train.py               # Training and registration
│   ├── predict.py             # Inference
│   ├── helper.py              # Shared helpers
│   └── logging_conf.py        # JSON logging
├── tests/                     # Unit and API tests
├── data/                      # Data files (ignored by Git)
├── artifacts/catboost_final/  # Local model bundle (ignored by Git)
├── notebooks/                 # Research
└── reports/                   # Evaluation outputs
```

When running the API directly from the repository, it uses the bundled model in `artifacts/catboost_final` by default and does not need MLflow running. Set `MODEL_SOURCE=registry` in `.env` to load the `champion` model from MLflow; in that mode, start the services with `docker compose up` first.
