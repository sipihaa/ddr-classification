FROM python:3.12-slim
WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install -c requirements.txt pandas huggingface_hub

COPY src/prepare_data.py ./src/
CMD ["python", "-m", "src.prepare_data"]