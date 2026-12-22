# CPU-only image for running the tests and the analysis locally (no GPU needed).
FROM python:3.12-slim
WORKDIR /work
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6" \
 && pip install --no-cache-dir "transformers>=5.0" "accelerate>=1.0" "numpy>=2.0" pytest
COPY . .
CMD ["python", "-m", "pytest", "-q", "tests"]
