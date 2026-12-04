FROM python:3.12-slim

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# Keep existing MLflow file URIs valid inside the containers.
ARG PROJECT_DIR=/app
WORKDIR ${PROJECT_DIR}
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false

COPY pyproject.toml README.md ./
COPY requirements/docker.txt requirements/docker.txt
COPY src/ src/
RUN pip install --no-cache-dir -c requirements/docker.txt -e '.[dashboard,mlflow,modal,review]'
COPY requirements/review.txt requirements/review.txt
RUN pip install --no-cache-dir -r requirements/review.txt
COPY apps/ apps/
COPY configs/ configs/
COPY pipelines/ pipelines/
COPY .streamlit/config.toml .streamlit/config.toml
USER 1000:1000
CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
