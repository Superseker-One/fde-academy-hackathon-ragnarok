FROM python:3.12-slim

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Cloud Run provides $PORT. Use 8080 when running this image locally.
ENV PORT=8080
EXPOSE 8080
CMD ["python", "-m", "app.main"]
