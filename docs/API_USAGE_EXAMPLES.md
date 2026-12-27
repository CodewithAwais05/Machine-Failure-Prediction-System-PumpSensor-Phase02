# API Usage Examples

## Base URL

`http://127.0.0.1:5000`

## Authentication

Dataset endpoints require the `X-API-Key` header. Set `PUMPSENSOR_API_KEY` in the `.env` file.

## Main Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | API health check (public) |
| GET | `/api/raw/files` | List raw files and health |
| GET | `/api/raw/file/<name>` | Read a raw Parquet file |
| GET | `/api/stats` | Dataset statistics |
| GET | `/api/data/random?limit=100` | Random readings |
| GET | `/api/data/latest?limit=100` | Latest readings |

## Example

```bash
curl -H "X-API-Key: YOUR_API_KEY" \
  http://127.0.0.1:5000/api/raw/files
```

Read the first 100 rows:

```bash
curl -H "X-API-Key: YOUR_API_KEY" \
  "http://127.0.0.1:5000/api/raw/file/sensor_part_01.parquet?head=100"
```

## Run API

```bash
python -m src.api
```

## Common Errors

- `400` — Invalid parameters
- `401` — Invalid or missing API key
- `404` — Resource not found
- `422` — Corrupted raw file
- `503` — API authentication not configured
- `500` — Internal server error

**Note:** Model predictions use the Streamlit application or CLI, not these REST endpoints.

```bash
python -m src.ml.predict --csv readings.csv --out predictions.csv
```
