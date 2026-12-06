# Deepfake Image & Video Detection System

A research/academic starter project for binary detection of **real** vs **manipulated** face media.
It supports uploaded images and videos, frame extraction, group-aware splitting, transfer-learning model comparison, evaluation reports, and a Streamlit UI.

> **Important:** This ZIP contains the source code and dataset preparation tools, not the raw FaceForensics++ / Celeb-DF videos. Those datasets have access agreements and redistribution restrictions. Obtain them directly from their owners. The official FaceForensics++ instructions require an application and accepted access; Celeb-DF v2 is also distributed by its research authors. See `DATASET_GUIDE.md`.

## Improvements in this source update
- One consistent, user-visible REAL/FAKE threshold is applied to both image and video inference.
- If a model metrics JSON contains a `threshold` field, the app loads it as the initial threshold; otherwise it starts at 0.50.
- The threshold can be adjusted in the sidebar, with a reminder to select it using validation data only.
- Safer temporary-video cleanup and clearer error messages.
- Clear warnings about the image-model validation gap and frame-averaging limitation.

**Important:** The existing EfficientNet metrics file records threshold 0.86 and test accuracy 79.28%, balanced accuracy 73.93%, macro-F1 65.32%, and ROC-AUC 0.815. The MobileNet metrics file records accuracy 78.58% and ROC-AUC 0.656. These are the values in the supplied ZIP; do not replace them with the older 87.43% figure unless you can reproduce that evaluation under the same threshold and test split. The majority-class baseline and class-wise metrics should also be reported.

This update does not retrain either model and does not guarantee higher accuracy. It fixes inference-threshold consistency and makes limitations more visible.

## Features
- Image and video inference in one Streamlit app.
- Video analysis by sampling frames and aggregating frame-level probabilities.
- EfficientNet-B0 and MobileNetV3-Small transfer-learning comparison.
- Balanced weighted sampling during training.
- Group-aware train/validation/test split by source video ID (prevents frames from one video crossing splits).
- Metrics: accuracy, precision, recall, F1, ROC-AUC (when defined), confusion matrix and classification report.
- Unit tests for split leakage and prediction aggregation.

## Quick start (Windows / VS Code)

Use Python 3.11 for broad PyTorch/Torchvision compatibility. Your NVIDIA RTX 2050 has 4 GB VRAM, so the starter defaults are deliberately conservative: 160px images, batch size 2, and zero data-loader workers. If CUDA runs out of memory, retry with batch size 1.

```powershell
# Open this folder in VS Code
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For NVIDIA GPU acceleration, install a CUDA-enabled PyTorch build using the current command recommended by https://pytorch.org/get-started/locally/ for Windows + Pip + Python + CUDA. Then verify with `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"`. If it prints `False`, training still runs on CPU but more slowly.

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 1) Obtain and place dataset files

See `DATASET_GUIDE.md`. Once you have permission and downloaded the videos, arrange them like this:

```text
data/raw_videos/
  real/
    source_video_001.mp4
  fake/
    manipulated_video_001.mp4
```

Use the **same source video ID** for related original/manipulated pairs where available, e.g. `person001_scene01_real.mp4` and `person001_scene01_fake.mp4` should both have group ID `person001_scene01`. The script derives group IDs by removing `_real`, `_fake`, `-real`, `-fake` suffixes. For stricter identity-level separation, use `--group-regex` or edit the generated manifest so the same identity has the same group ID.

## 2) Extract frames and create leakage-safe splits

```powershell
python scripts/prepare_video_dataset.py --input data/raw_videos --output data/processed --every-n-frames 15 --max-frames-per-video 40 --image-size 224
```

This creates:
- `data/processed/frames/{real,fake}/...jpg`
- `data/processed/manifest.csv`
- `data/processed/splits/{train,val,test}.csv`

Splits are grouped by `group_id`, not by individual frame. Inspect `data/processed/split_summary.csv`. Do not change a test set after evaluating on it.

For a dataset that already consists of images, use `scripts/prepare_image_dataset.py` with `data/raw_images/real` and `data/raw_images/fake`. It also groups files by filename stem; edit its group IDs if related images share an identity/source.

## 3) Train and compare models

```powershell
python scripts/train.py --data data/processed --model both --epochs 5 --batch-size 2 --image-size 160 --workers 0
```

For a low-memory CPU laptop:
```powershell
python scripts/train.py --data data/processed --model mobilenet_v3_small --epochs 3 --batch-size 1 --image-size 160 --workers 0
```

The first run downloads ImageNet initialization weights from Torchvision. Internet is needed once. Training is CPU-compatible but may be slow. GPU training is faster.

Outputs:
- `models/best_efficientnet_b0.pt`
- `models/best_mobilenet_v3_small.pt`
- `outputs/model_comparison.csv`
- `outputs/<model>_metrics.json`
- `outputs/<model>_confusion_matrix.png`
- `outputs/<model>_classification_report.txt`

The app automatically uses the selected checkpoint in `models/`.

## 4) Launch Streamlit

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal. Choose Image or Video, upload a file, and click Analyze.

## 5) Run tests

```powershell
pytest -q
```

## Data format
The training manifest must have columns:
- `path`: image path, absolute or relative to project root
- `label`: `real` or `fake` (or 0/1)
- `group_id`: source video / identity / original-manipulated pair identifier

## Academic integrity and limitations
- Accuracy is not guaranteed. It depends on dataset, compression, manipulation type, and domain shift.
- Report test metrics from the untouched held-out test split. Do not repeatedly tune against test results.
- Use cross-dataset testing (train on one dataset, test on another) for a stronger research result.
- A frame-average score is a simple video-level heuristic, not a calibrated forensic certainty.
- The model is a research aid, not proof of authenticity. Human review may still be needed.
- Respect dataset terms, privacy, copyright and consent. Do not upload private media without permission.

## Project structure
See `PROJECT_STRUCTURE.md`.
