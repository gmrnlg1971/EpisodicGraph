FROM python:3.11-slim

WORKDIR /app

# Install dependencies for sentence-transformers and asyncpg
RUN apt-get update && apt-get install -y build-essential libpq-dev && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download model at build time
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY episodic_graph /app/episodic_graph

CMD ["uvicorn", "episodic_graph.main:app", "--host", "0.0.0.0", "--port", "8000"]
