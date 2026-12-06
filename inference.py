from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from src.utils import get_transform, aggregate_frame_probabilities, ID_TO_LABEL

DEFAULT_FAKE_THRESHOLD = 0.5

def predict_pil(model, image, image_size, device, threshold=DEFAULT_FAKE_THRESHOLD):
    """Predict one image. Threshold must be selected on validation data."""
    transform = get_transform(image_size, train=False)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    fake_probability = float(probs[1])
    label = "FAKE" if fake_probability >= float(threshold) else "REAL"
    return {
        "label": label,
        "real_probability": float(probs[0]),
        "fake_probability": fake_probability,
        "threshold_used": float(threshold),
    }

def extract_video_frames(video_path, every_n_frames=30, max_frames=24):
    if every_n_frames < 1 or max_frames < 1:
        raise ValueError("Frame sampling values must be positive.")
    cap = cv2.VideoCapture(str(video_path))
    frames, index = [], 0
    if not cap.isOpened():
        raise ValueError("Could not open this video. Check its format and integrity.")
    try:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if index % every_n_frames == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
            index += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError("No frames could be extracted.")
    return frames

def predict_video(model, video_path, image_size, device,
                  every_n_frames=30, max_frames=24,
                  threshold=DEFAULT_FAKE_THRESHOLD):
    frames = extract_video_frames(video_path, every_n_frames, max_frames)
    results = [predict_pil(model, frame, image_size, device, threshold) for frame in frames]
    fake_probs = [r["fake_probability"] for r in results]
    mean_fake = aggregate_frame_probabilities(fake_probs)
    return {
        "label": "FAKE" if mean_fake >= float(threshold) else "REAL",
        "fake_probability": mean_fake,
        "real_probability": 1.0 - mean_fake,
        "frames_analyzed": len(frames),
        "frame_results": results,
        "threshold_used": float(threshold),
    }
