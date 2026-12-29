FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

WORKDIR /app

COPY ./core/coordinator/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY ./core/__init__.py /app/core/__init__.py
COPY ./core/common /app/core/common
COPY ./core/plugins /app/core/plugins
COPY ./core/coordinator /app/core/coordinator

EXPOSE 8000

CMD ["uvicorn", "core.coordinator.main:app", "--host", "0.0.0.0", "--port", "8000"]
