FROM node:22-slim
RUN apt-get update && apt-get install -y --no-install-recommends graphviz python3 python3-yaml fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g wavedrom-cli@3 && npm cache clean --force
WORKDIR /work/tools/board
CMD ["python3", "render.py"]
