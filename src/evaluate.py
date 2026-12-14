import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torchvision.models import ResNet50_Weights
from clearml import Task

from src.data import load_batch
from src.model import load_model


class_labels = [0, 1, 2, 3, 4]
batch_size = 8
device = torch.device("cuda")

test = pd.read_csv("data/info/test.csv")
model = load_model("weights/model.pt").to(device)
preprocess = ResNet50_Weights.IMAGENET1K_V2.transforms()

task = Task.init(
    project_name="DDR Classification",
    task_name="ResNet-50 - итоговая оценка на test",
    task_type=Task.TaskTypes.testing,
    reuse_last_task_id=False,
    auto_connect_frameworks={"pytorch": False},
    output_uri=True,
)
task.set_parent("ead793adddc842718708ef3e9704d6ad")
logger = task.get_logger()

targets = []
predictions = []

with torch.inference_mode():
    for start in range(0, len(test), batch_size):
        rows = test.iloc[start : start + batch_size]
        images, labels = load_batch(rows, "data/raw/DR_grading/test", preprocess)

        logits = model(images.to(device))
        targets.extend(labels.tolist())
        predictions.extend(logits.argmax(dim=1).tolist())

qwk = cohen_kappa_score(targets, predictions, labels=class_labels, weights="quadratic")
matrix = confusion_matrix(targets, predictions, labels=class_labels)

print(f"Test QWK: {qwk:.4f}")
print(matrix)

logger.report_single_value("Test QWK", float(qwk))

axis_labels = [str(label) for label in class_labels]
logger.report_confusion_matrix(
    title="Confusion matrix",
    series="test",
    matrix=matrix,
    xaxis="Предсказанная стадия",
    yaxis="Истинная стадия",
    xlabels=axis_labels,
    ylabels=axis_labels,
    yaxis_reversed=True,
)

test.assign(prediction=predictions).to_csv("test_predictions.csv", index=False)
task.upload_artifact(
    name="test_predictions",
    artifact_object="test_predictions.csv",
    wait_on_upload=True,
)
task.close()
