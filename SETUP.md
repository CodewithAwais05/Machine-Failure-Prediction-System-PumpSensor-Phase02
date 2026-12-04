# Phase 02 update - what to replace

Copy these into your project (same paths), overwriting the old versions:

    app.py                  (replace)
    requirements.txt        (replace)
    src/api_client.py       (NEW)
    src/extract.py          (replace - adds validate_raw_frame, rest unchanged)
    src/pipeline.py         (replace - adds raw_df parameter, rest unchanged)

Do NOT touch: src/api.py, src/parquet_store.py, src/ml/*, src/theme.py, src/config.py.
Delete when you like: app_backup.py, app_phase01_backup.py, *.bak files.

## Run
1. .env  ->  PUMPSENSOR_API_KEY=<any long secret>      (see .env.example)
2. data/parquet/ must exist (python -m src.parquet_store, once, if it does not)
3. pip install -r requirements.txt
4. python -m streamlit run app.py
   (the Flask API starts automatically inside the app; or run `python -m src.api` yourself)

## Postman demo
GET http://127.0.0.1:5000/api/data/time-range?start=2018-05-01 00:00:00&end=2018-05-01 06:00:00
Header  X-API-Key: <your key>

## Streamlit Cloud
Secrets:  PUMPSENSOR_API_KEY = "..."      The data/parquet folder must be in the repo (Git LFS).
