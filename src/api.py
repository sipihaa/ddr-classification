from fastapi import Body, FastAPI, HTTPException
from PIL import Image
from torchvision.models import ResNet50_Weights
from io import BytesIO
import torch

from src.model import load_model


model = load_model("weights/model.pt")
preprocess = ResNet50_Weights.IMAGENET1K_V2.transforms()
app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(image_bytes: bytes = Body(media_type="image/jpeg")):
    try:
        with Image.open(BytesIO(image_bytes), formats=["JPEG"]) as image:
            rgb_image = image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=422,
            detail="Не удалось прочитать JPEG-изображение.",
        ) from exc

    batch = preprocess(rgb_image).unsqueeze(0)

    with torch.inference_mode():
        probabilities = model(batch).softmax(dim=1)[0]

    return {
        "class_id": probabilities.argmax().item(),
        "probabilities": probabilities.tolist(),
    }
