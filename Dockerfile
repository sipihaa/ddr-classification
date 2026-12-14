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

COPY src/train.py src/data.py src/model.py src/evaluate.py ./src/
CMD ["python", "-m", "src.train"]


FROM python:3.12-slim AS api
WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -c requirements.txt fastapi uvicorn pillow
RUN python -m pip install --no-cache-dir -c requirements.txt \
    --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY src/api.py src/model.py ./src/
CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0"]
