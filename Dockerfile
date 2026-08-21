FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV CANDIDATE_PROFILE_PATH=/app/data/profiles/patrick_profile.json

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md alembic.ini ./
COPY migrations ./migrations
COPY src ./src

RUN pip install --no-cache-dir .

RUN groupadd --system app \
    && useradd --system --gid app --create-home app

USER app

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "application_agent.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
