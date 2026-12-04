FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install strictly pinned dependencies first for reproducible caching.
COPY pyproject.toml ./
RUN pip install --no-cache-dir \
    numpy==2.1.3 \
    pandas==2.2.3 \
    scikit-learn==1.5.2 \
    scipy==1.14.1 \
    matplotlib==3.9.2 \
    pytest==8.3.4

COPY src/ ./src/
COPY tests/ ./tests/
COPY input/ ./input/

CMD ["python", "-m", "src.main"]
