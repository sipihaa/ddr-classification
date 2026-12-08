from pathlib import Path
import pandas as pd
from huggingface_hub import snapshot_download


DATA_COMMIT_HASH = '29b0c47b12e553053eee8e6c85b29d30441d0aa3'
DATASET_PATH = f'hf://datasets/ctmedtech/DDR-dataset@{DATA_COMMIT_HASH}/DR_grading/'


train = pd.read_csv(DATASET_PATH + 'train.txt', sep=' ', names=['image', 'label'])
valid = pd.read_csv(DATASET_PATH + 'valid.txt', sep=' ', names=['image', 'label'])
test = pd.read_csv(DATASET_PATH + 'test.txt', sep=' ', names=['image', 'label'])

train = train[train['label'] != 5]
valid = valid[valid['label'] != 5]
test = test[test['label'] != 5]

Path("data/info").mkdir(parents=True, exist_ok=True)
train.to_csv('data/info/train.csv', index=False)
valid.to_csv('data/info/valid.csv', index=False)
test.to_csv('data/info/test.csv', index=False)

image_paths = []

image_paths.extend(f"DR_grading/train/{file}" for file in train["image"])
image_paths.extend(f"DR_grading/valid/{file}" for file in valid["image"])
image_paths.extend(f"DR_grading/test/{file}" for file in test["image"])

Path("data/raw").mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id="ctmedtech/DDR-dataset",
    repo_type="dataset",
    revision=DATA_COMMIT_HASH,
    allow_patterns=image_paths,
    local_dir="data/raw",
)
