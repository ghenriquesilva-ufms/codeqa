FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . && useradd --create-home app && mkdir /data && chown app /data
USER app
# Mount a pre-built index at /data/index (build it with `codeqa index <repo>`).
ENV INDEX_DIR=/data/index
EXPOSE 8000
CMD ["codeqa", "serve", "--host", "0.0.0.0", "--port", "8000"]
