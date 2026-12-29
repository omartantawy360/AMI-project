FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

RUN pip install --no-cache-dir numpy scipy pandas scikit-learn wfdb \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY src/ /app/src/
COPY exports/esp32_s3/ /app/exports/esp32_s3/
COPY scripts/live_demo_server.py /app/scripts/live_demo_server.py
COPY scripts/generate_sandbox_cases_v4.py /app/scripts/generate_sandbox_cases_v4.py
RUN touch /app/scripts/__init__.py

EXPOSE 8050

CMD ["python", "scripts/live_demo_server.py"]
