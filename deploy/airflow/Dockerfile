FROM apache/airflow:2.11.0-python3.12@sha256:5c688e0df5359950f8901955a807dec2510d9f6ce6e56b23a8946108a61aba3e
USER root
COPY --chown=airflow:root src/ /opt/luma/src/
COPY --chown=airflow:root configs/ /opt/luma/configs/
COPY --chown=airflow:root deploy/airflow/dags/ /opt/airflow/dags/
COPY --chown=airflow:root deploy/airflow/init.py /opt/luma/init.py
ENV PYTHONPATH=/opt/luma/src
USER airflow
