FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --timeout 300 --retries 10 -r requirements.txt
COPY app ./app
COPY src ./src
COPY models ./models
COPY data/processed ./data/processed
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
