# Synthetic inference example

This payload contains fictional values only. The endpoint accepts engineered model features; it does not calculate these features from raw history. The API can run locally on port 8000 when a compatible bundle is available. The former SSM/EC2 endpoint was removed during AWS teardown; use port 9000 only after recreating the serving infrastructure and opening the tunnel described in the [deployment runbook](../infra/README.MD).

```bash
export API_PORT=8000
curl -fsS "http://127.0.0.1:${API_PORT}/metadata"
curl -fsS -X POST "http://127.0.0.1:${API_PORT}/predict" \
  -H 'Content-Type: application/json' --data-binary @- <<'JSON'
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

Verify a probability between 0 and 1 and the intended model version. A missing approved decision threshold is represented by null review flag and threshold fields. Do not interpret the example as a real credit decision.
