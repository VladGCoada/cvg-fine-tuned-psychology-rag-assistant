FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY psychology_rag_monolith.py ./
COPY app ./app
COPY scripts ./scripts

RUN pip install --no-cache-dir .

ENV HOST=0.0.0.0
ENV PORT=8000

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
