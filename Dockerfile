FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY enterprise_search ./enterprise_search
RUN pip install .

RUN useradd --create-home --uid 10001 appuser
USER appuser
ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "uvicorn enterprise_search.api:app --host 0.0.0.0 --port ${PORT}"]
