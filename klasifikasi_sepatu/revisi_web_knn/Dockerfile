FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default port (dapat disesuaikan melalui environment variable PORT di docker-compose.yml)
ENV PORT=8030
EXPOSE 8030

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8030}"]
