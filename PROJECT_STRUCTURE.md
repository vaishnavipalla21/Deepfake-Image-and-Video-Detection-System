# Project structure

```text
Deepfake_Image_Video_Detection/
├── app.py
├── requirements.txt
├── README.md
├── DATASET_GUIDE.md
├── PROJECT_STRUCTURE.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── inference.py
│   └── utils.py
├── scripts/
│   ├── prepare_video_dataset.py
│   ├── prepare_image_dataset.py
│   └── train.py
├── tests/
│   ├── test_utils.py
│   └── test_split_logic.py
├── data/
│   ├── raw_videos/       # user obtains licensed dataset
│   ├── raw_images/       # optional user-provided image dataset
│   └── processed/        # generated
├── models/               # generated checkpoints
└── outputs/              # generated metrics and plots
```
