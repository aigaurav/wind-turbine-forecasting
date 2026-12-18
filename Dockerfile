FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY wind_forecast wind_forecast
COPY app app
COPY configs configs
COPY scripts scripts
COPY pyproject.toml .
# Trained artifacts are baked in when present; otherwise the image trains on first build.
COPY models models
COPY artifacts artifacts
COPY data/raw data/raw
RUN if [ ! -f models/rf_h1.joblib ]; then python scripts/train.py && python scripts/calibrate.py; fi \
 && python -c "from wind_forecast.data import load_clean; import pathlib; p=pathlib.Path('data/processed'); p.mkdir(parents=True, exist_ok=True); load_clean().to_csv(p/'scada_10min.csv', index_label='timestamp')"
EXPOSE 8030
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8030/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8030"]
