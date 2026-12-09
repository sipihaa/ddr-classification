FROM python:3.12-slim AS prepare
WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install -c requirements.txt pandas huggingface_hub

COPY src/prepare_data.py ./src/
CMD ["python", "-m", "src.prepare_data"]


FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime AS train
WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -c requirements.txt pandas pillow clearml scikit-learn

COPY src/train.py ./src/
CMD ["python", "-m", "src.train"]