FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock
COPY standin standin
RUN useradd --uid 10001 --no-create-home app && mkdir data && chown app data
USER app
EXPOSE 8080
CMD ["python", "-m", "standin"]
