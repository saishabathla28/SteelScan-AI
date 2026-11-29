# SteelScan AI

*UCS321 EST mini project · Independent academic prototype*

## 1. Abstract

SteelScan AI implements a binary convolutional classifier and an inspection dashboard for real sheet-metal images. The system groups multiple views of a component during splitting, applies augmentation in training, evaluates missed cracks on a held-out split and visualizes image evidence using Grad-CAM. Empirical results depend on training and evaluating the public dataset.

## 2. Introduction

Surface cracks can weaken a part or indicate a process problem. A vision inspection system could flag images for operator review and preserve inspection metadata for analysis.

## 3. Problem statement

The UCS321 brief asks for a CNN to identify cracks in high-resolution steel plate images in a Tata Steel manufacturing scenario, with the goal of supporting predictive maintenance and reducing defects.

## 4. Objectives

Prepare a public, correctly labeled metal image dataset. Train a reproducible custom CNN, evaluate it on held-out components and build an interface for predictions, visual explanations and inspection history.

## 5. Literature overview

Convolutional classifiers use shared filters to learn recurring spatial features. Grad-CAM provides a class-specific explanation by weighting convolutional feature maps using gradients. The selected public dataset provides multiple views of cracked and non-defective production parts. [Grad-CAM paper](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html) · [Dataset record](https://zenodo.org/records/18731788)

## 6. Dataset description

The reference dataset uses backlit sheet-metal components with four views per component. Publisher labels identify cracked or non-defective parts. The alloy is unspecified. The ZIP directory contains 441 crack and 441 non-defective PNGs. The filename timestamp identifies simultaneous views. Counts within a timestamp vary, and separate timestamps have no independently verified physical part identifiers. Preparation calculates post-filter counts from the decoded images. The included pilot uses 30 images per class from camera GX433723. It groups three neighboring capture times per block and retains the original CC BY 4.0 files.

## 7. Methodology

Assign each physical component to one of three stratified splits and fix the random seed. Use training for weight updates, validation loss for model selection and the held-out test set for the final report. See [methodology](methodology.md).

## 8. Data preprocessing

Decode, orient and convert images to RGB. Exclude corrupt and exact duplicate images. Letterbox to 224 × 224 and normalize values from [0, 255] to [0, 1]. Encode the crack label as one. Visualize samples, class counts, split counts and training augmentation.

## 9. CNN architecture

The classifier uses Conv–ReLU–BatchNorm–MaxPool blocks with 32, 64 and 128 filters. Global average pooling, a dense layer, dropout and sigmoid produce a crack score. The first convolution uses stride two for CPU efficiency.

## 10. Flow diagram

## Inspection workflow

```mermaid
flowchart TD
    A[Acquire labeled sheet-metal images] --> B[Explore source classes and component views]
    B --> C[Decode and validate images]
    C --> D[Exclude corrupt and duplicate views]
    D --> E[Letterbox RGB images and encode labels]
    E --> F[Stratified component split: 70 train / 15 validation / 15 test]
    F --> G[Visualize source images, prepared inputs and split counts]
    F -->|Training components| H[Normalize and augment training batches]
    H --> I[Custom CNN architecture]
    I --> J[Train with Adam and binary cross-entropy]
    F -->|Validation components| K[Normalize validation batches]
    J --> L[Validate and select best checkpoint]
    K --> L
    F -->|Test components| M[Normalize held-out batches]
    L --> N[Evaluate held-out predictions]
    M --> N
    N --> O[Visualize metrics, learning curves and prediction examples]
    L --> P[Predict class for an uploaded image]
    P --> Q[Generate Grad-CAM for single-image inspection]
    Q --> R[Display and export in Streamlit]
    O --> R
    R --> S[Store inspection metadata in SQLite]
```

## CNN architecture

```mermaid
flowchart LR
    A["224 × 224 × 3 RGB"] --> B["Training-only augmentation"]
    B --> C["Conv 32, stride 2 → ReLU → BN → MaxPool: 56 × 56 × 32"]
    C --> D["Conv 64 → ReLU → BN → MaxPool: 28 × 28 × 64"]
    D --> E["Conv 128 → ReLU → BN → MaxPool: 14 × 14 × 128"]
    E --> F["Global average pooling: 128"]
    F --> G["Dense 64 → ReLU → Dropout 0.35"]
    G --> H["Dense 1 logit → Sigmoid P(crack)"]
    E -.-> I["Grad-CAM taps conv_128 before BN and pooling"]
    H -.-> I
```


## 11. Implementation

Keras implements training and checkpointing. Pillow and OpenCV handle images. scikit-learn calculates evaluation metrics. Matplotlib and Seaborn save visual artifacts. Streamlit provides inspection and analytics pages, and SQLite stores local inspection records.

## 12. Results and evaluation

The prepared pilot retained all 60 images. The train, validation and test partitions contain 42, 9 and 9 images. The initial learning rate was 0.001, the batch size was 16 and the run used a 12-epoch cap. Early stopping ended training after seven epochs. Minimum validation loss selected the epoch 1 checkpoint.

On the nine held-out images, accuracy, crack precision, crack recall and F1 were all 0.0%, and ROC AUC was 0.000. All three actual crack images were missed and all six non-defective images were flagged as cracks. A single miss changes recall by about 33 percentage points in this test set. The reversed ranking and low-confidence scores expose a failure on this pilot. The model enables a workflow demonstration and review of failure cases. See [evaluation metrics](../results/metrics.json) and [per-image scores](../results/test_predictions.csv).

## 13. Applications

Potential applications include operator triage, batch review and traceability of inspections. The workflow could support follow-up by a qualified inspector.

## 14. Limitations

Class folders were collected at different times, so capture conditions could become a shortcut for the classifier. A physical component may recur across different capture blocks. Backlit sheets may differ substantially from flat plate images taken under reflected light. The score is uncalibrated and changes under domain shift. Resizing may suppress small defects. Grad-CAM provides approximate evidence localization. This project has no Tata Steel affiliation or certification.

## 15. Future scope

Measure transfer to verified production steel from independently held-out coils and capture systems. Compare tile-based inputs for fine cracks. Validate score calibration and manual-review policies on separate data. Evaluate segmentation if pixel-level crack measurements are needed.

## 16. Conclusion

The prototype connects dataset preparation, a custom CNN and explainable image triage in a reproducible workflow. The pilot checkpoint failed to detect cracks on the held-out images. Establishing predictive performance requires verified component IDs and representative production data.

## 17. References

1. Pasanisi, D., and Consorzio Intellimech. *Sheet Metal Components with Crack Defects: Labeled Image Dataset for Quality Inspection*. [Zenodo dataset](https://doi.org/10.5281/zenodo.18731788)
2. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. [ICCV paper](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
3. Kingma, D. P., and Ba, J. (2015). *Adam: A Method for Stochastic Optimization*. [Paper](https://arxiv.org/abs/1412.6980)
