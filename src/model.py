import torch
from torchvision.models import resnet50


def load_model(weights_path):
    model = resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 5)

    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
