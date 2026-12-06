# Final Year Project Report Template

## Title
Deepfake Image and Video Detection System Using Deep Learning

## Abstract
Write a concise summary of the problem, dataset, methods, experiments and measured results. Do not insert assumed accuracy values.

## 1. Introduction
Explain deepfakes, their legitimate uses and risks, and the need for media forensics.

## 2. Problem Statement
Develop a binary classifier for real and manipulated images/videos and evaluate its ability to generalize to unseen source videos.

## 3. Objectives
- Prepare a licensed real-world deepfake dataset.
- Extract representative video frames.
- Train and compare EfficientNet-B0 and MobileNetV3-Small.
- Build image and video inference workflows.
- Evaluate using an untouched group-separated test set.

## 4. Dataset
Record dataset name/version, access date, terms, number of source videos, class counts, manipulation methods, compression level, and any excluded files.

## 5. Methodology
Describe data validation, source grouping, frame sampling, preprocessing, augmentation, transfer learning, weighted sampling, validation-based checkpoint selection, and video score aggregation.

## 6. Experimental Setup
Record OS, CPU, RAM, GPU (if any), Python/PyTorch/Torchvision versions, image size, batch size, epochs, optimizer and learning rate.

## 7. Results
Insert actual `outputs/model_comparison.csv`, confusion matrices and classification reports. Report accuracy, precision, recall, F1 and ROC-AUC. Include class-wise performance and test sample counts.

## 8. Leakage Prevention
Explain how group IDs were assigned. Confirm that no source video, original/manipulated pair, or identity group crosses train/validation/test. Document any limitations in identity metadata.

## 9. Limitations
Discuss domain shift, unseen generators, compression, frame aggregation, class imbalance and the possibility of false predictions.

## 10. Conclusion and Future Work
Discuss measured results and future directions such as cross-dataset evaluation, temporal models, frequency-domain features and explainability.

## References
Cite the original dataset papers, official dataset terms and PyTorch/Torchvision documentation.

\n## Additional limitations and mitigation plan
- **Class imbalance:** report class-wise precision/recall, macro-F1 and balanced accuracy; consider class-weighted loss or balanced sampling, then verify on untouched test data.
- **Frame-only video inference:** frame averaging is a heuristic, not temporal modeling. Future work can evaluate temporal CNN/LSTM/GRU methods.
- **Image validation:** train and evaluate a dedicated image model on a separate real/AI-generated image dataset before claiming general image detection.
- **Generalization:** evaluate on an independent dataset and, where possible, identity-disjoint groups.
- **Threshold:** select the decision threshold on validation data only and freeze it before final test evaluation.
