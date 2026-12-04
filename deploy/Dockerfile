# Container for the weekly scoring job (src/06_score_lookahead.py) on Cloud Run Jobs.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY models/ models/
# In production the job reads features from BigQuery; for the demo it reads the processed CSV.
COPY data/processed/ data/processed/
ENTRYPOINT ["python", "src/06_score_lookahead.py", "--to-bq"]
