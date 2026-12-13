from pathlib import Path
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50
from clearml import Task
import torch
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix


class_labels = [0, 1, 2, 3, 4]

image_size = 1024
num_epochs = 1
batch_size = 8
learning_rate = 0.001


def load_sample(row, image_dir, transform):
    image_path = Path(image_dir) / row["image"]

    with Image.open(image_path) as photo:
        image_tensor = transform(photo.convert("RGB"))

    return image_tensor, int(row["label"])


def load_batch(rows, image_dir, transform):
    images = []
    labels = []

    for _, row in rows.iterrows():
        image, label = load_sample(row, image_dir, transform)
        images.append(image)
        labels.append(label)

    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


task = Task.init(
    project_name="DDR Classification",
    # task_name="ResNet-50",
    task_name="big-image-test",
    reuse_last_task_id=False,
    auto_connect_frameworks={"pytorch": False},
    output_uri=True
)
logger = task.get_logger()

train = pd.read_csv("data/info/train.csv")
valid = pd.read_csv("data/info/valid.csv")

weights = ResNet50_Weights.IMAGENET1K_V2
model = resnet50(weights=weights)

in_features = model.fc.in_features
model.fc = torch.nn.Linear(in_features, 5)

device = torch.device("cuda")
model.to(device)
print(f"Устройство обучения: {torch.cuda.get_device_name(device)}")

preprocess = weights.transforms(preprocess = weights.transforms(resize_size=image_size, crop_size=image_size))

class_counts = train["label"].value_counts().reindex(class_labels)

weight_values = (class_counts.max() / class_counts).pow(0.5)
class_weights = torch.tensor(weight_values.tolist(), dtype=torch.float32, device=device)

loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)    

task.connect({
    "num_epochs": num_epochs,
    "batch_size": batch_size,
    "learning_rate": learning_rate,
    "loss_function": type(loss_fn).__name__ + '_weighted',
    "class_weights": str(class_weights.tolist()),
    "optimizer": type(optimizer).__name__,
    "image_size": image_size,
    "train_images": len(train),
    "valid_images": len(valid)
}, name="training")

weights_dir = Path("weights") / task.id
weights_dir.mkdir(parents=True, exist_ok=True)

best_epoch = None
best_qwk = float("-inf")

for epoch in range(num_epochs):
    model.train()
    print(f"Эпоха {epoch + 1}/{num_epochs}")

    train_epoch = train.sample(frac=1, random_state=52 + epoch)

    train_loss = 0.0
    train_targets = []
    train_predictions = []

    for start in range(0, len(train_epoch), batch_size):
        batch_rows = train_epoch.iloc[start : start + batch_size]
        images, labels = load_batch(
            batch_rows,
            "data/raw/DR_grading/train",
            preprocess
        )

        images = images.to(device)
        labels = labels.to(device)
    
        optimizer.zero_grad()

        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        train_loss += loss.item()

        predictions = logits.argmax(dim=1)
        train_targets.extend(labels.tolist())
        train_predictions.extend(predictions.tolist())

        optimizer.step()
    
        print(f"Снимков в батче: {len(labels)}, loss: {loss.item():.4f}")

    print(f"train loss: {train_loss:.4f}")
    logger.report_scalar("loss", "train", train_loss, iteration=epoch + 1)

    train_qwk = cohen_kappa_score(
        train_targets,
        train_predictions,
        labels=class_labels,
        weights="quadratic"
    )
    logger.report_scalar("QWK", "train", train_qwk, iteration=epoch + 1)

    model.eval()

    valid_loss = 0.0
    valid_targets = []
    valid_predictions = []

    with torch.no_grad():
        for start in range(0, len(valid), batch_size):
            batch_rows = valid.iloc[start : start + batch_size]
            images, labels = load_batch(
                batch_rows,
                "data/raw/DR_grading/valid",
                preprocess,
            )

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = loss_fn(logits, labels)
            valid_loss += loss.item()

            predictions = logits.argmax(dim=1)
            valid_targets.extend(labels.tolist())
            valid_predictions.extend(predictions.tolist())

    print(f"valid loss: {valid_loss:.4f}")
    logger.report_scalar("loss", "valid", valid_loss, iteration=epoch + 1)

    valid_qwk = cohen_kappa_score(
        valid_targets,
        valid_predictions,
        labels=class_labels,
        weights="quadratic"
    )
    logger.report_scalar("QWK", "valid", valid_qwk, iteration=epoch + 1)

    valid_matrix = confusion_matrix(
        valid_targets,
        valid_predictions,
        labels=class_labels,
        normalize="true",
    )
    axis_labels = [str(label) for label in class_labels]

    logger.report_confusion_matrix(
        title="Confusion matrix",
        series="valid",
        matrix=valid_matrix,
        iteration=epoch + 1,
        xaxis="Предсказанная стадия",
        yaxis="Истинная стадия",
        xlabels=axis_labels,
        ylabels=axis_labels,
        yaxis_reversed=True,
    )

    epoch_path = weights_dir / f"epoch_{epoch + 1:02d}.pt"
    torch.save(model.state_dict(), epoch_path)

    if valid_qwk > best_qwk:
        best_qwk = valid_qwk
        best_epoch = epoch + 1


best_path = weights_dir / f"epoch_{best_epoch:02d}.pt"
task.upload_artifact(
    name="best_weights",
    artifact_object=str(best_path),
    metadata={
        "epoch": str(best_epoch),
        "valid_qwk": str(best_qwk),
    },
    wait_on_upload=True,
)

task.close()
