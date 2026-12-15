python -m pytest -v
if (0 -ne 0) { exit 1 }
python gateway/run_e2e_pipeline.py
python -m uvicorn gateway_api:app --app-dir gateway --host 127.0.0.1 --port 8000
