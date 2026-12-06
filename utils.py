from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

LABEL_TO_ID = {"real": 0, "fake": 1}
ID_TO_LABEL = {0: "REAL", 1: "FAKE"}

def get_transform(image_size=224, train=False):
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

def aggregate_frame_probabilities(probabilities):
    """Mean of per-frame fake probabilities; returns a transparent simple heuristic."""
    values = np.asarray(probabilities, dtype=float)
    if values.size == 0:
        raise ValueError("No frame probabilities supplied")
    return float(np.clip(values.mean(), 0.0, 1.0))

def resolve_path(path, project_root):
    p = Path(path)
    return p if p.is_absolute() else Path(project_root) / p

def load_checkpoint(checkpoint_path, device):
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    from src.model import build_model
    model = build_model(payload["model_name"], pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, int(payload.get("image_size", 224)), payload.get("model_name", "unknown")
