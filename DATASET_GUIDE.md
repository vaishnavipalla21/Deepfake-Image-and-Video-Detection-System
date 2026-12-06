# Real-world dataset acquisition guide

The project does not redistribute raw videos or extracted faces. This is intentional: benchmark datasets can be gated by research agreements and their terms may prohibit redistribution.

## Recommended primary benchmark: FaceForensics++

Official repository:
https://github.com/ondyari/FaceForensics

The official instructions state that users should complete the dataset access form and, after approval, use the supplied download script. The dataset includes original sequences and manipulations such as Deepfakes, Face2Face, FaceSwap and NeuralTextures. Read and comply with the FaceForensics terms of use before downloading or using it.

## Recommended additional benchmark: Celeb-DF v2

Research dataset page:
https://cse.buffalo.edu/~siweilyu/celeb-deepfakeforensics.html

The authors describe 590 original videos and 5,639 corresponding deepfake videos. Follow the authors' current access instructions and terms. Do not use unofficial mirrors unless the license and provenance are clear.

## Optional large-scale benchmark: DFDC

Meta AI dataset information:
https://ai.meta.com/datasets/dfdc/

The full dataset is large and may be impractical on a low-memory laptop. Use a permitted subset for development and document the subset selection.

## Suggested local folder layout

```text
data/
  raw_videos/
    real/
    fake/
  processed/
    frames/
      real/
      fake/
    manifest.csv
    splits/
      train.csv
      val.csv
      test.csv
```

Copy only videos you are authorized to use. Label originals as `real` and manipulated clips as `fake`. Do not mix test videos into training.

## Leakage prevention
1. Split by original source video / identity / source pair **before** any frame-level split.
2. All frames extracted from a video must stay in one split.
3. If an original video and its manipulated derivatives are paired, keep the whole pair in one group.
4. If identity overlap is a concern, use identity IDs as `group_id` so the same person does not appear across splits.
5. Keep a separate dataset (e.g. train on FF++ and test on Celeb-DF) for cross-dataset evaluation.

The included preparation script groups frames by `group_id` and uses stratified group splitting where available. Inspect the split summary and verify source-level grouping for your dataset before reporting results.
