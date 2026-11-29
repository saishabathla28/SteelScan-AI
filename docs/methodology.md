# Methodology

## Dataset and split

Use the publisher's cracked and non-defective sheet-metal component folders. Use verified part IDs where available. In the reference archive, group simultaneous camera views via their shared timestamp. The archive has variable numbers of camera views per timestamp and no separate part ID table. Multiple captures of the same physical component could remain a leakage source. Each physical component has one class and belongs to a single split. Assign components with stratification and a fixed seed using 70/15/15 target proportions. Group rounding and excluded images can change exact image-level proportions. Print the distribution and retain the exclusions audit. The class weights use the training images only.

## Preprocessing and augmentation

Pillow fully decodes the source, applies EXIF orientation and converts to RGB. Exact duplicate checks hash decoded pixels together with shape. Repeated pixels within a component contribute a single example. Exact repeats across different components are excluded entirely. OpenCV letterboxes images to a square to preserve geometry. Prepared PNGs are decoded by TensorFlow and divided by 255. For uploads, the same OpenCV letterboxing and normalization are applied before inference.

Keras augmentation layers flip, rotate, zoom and adjust brightness only during training. Validation, test and inference use the original prepared input. The visualizations capture both original/prepared pairs and actual training transformations.

## Model and evaluation

Three Conv–ReLU–BatchNorm–MaxPool blocks learn texture and shape features. The first convolution uses stride 2 to reduce CPU and memory costs. Global average pooling reduces each final feature channel to a scalar. A 64-unit dense layer and dropout feed a scalar logit and sigmoid. Adam minimizes weighted binary cross-entropy. Early stopping and learning-rate reduction monitor validation loss. The best checkpoint is evaluated on test data after training is complete.

Accuracy measures all correct decisions. Precision measures how many predicted cracks were actual cracks. Recall measures how many actual cracks were detected. F1 is their harmonic mean. ROC AUC measures how well the crack scores rank positives above negatives. The false-negative rate measures the fraction of actual cracks the fixed-threshold classifier misses. The report is at image level, even though split assignment is at component level.

## Explainability and inspection

Grad-CAM differentiates the chosen class's signed logit with respect to the last convolutional feature maps. It spatially averages the gradients to obtain channel weights, combines the feature maps, clips negative values and rescales the result. It removes letterboxing before mapping the activation to the source image. A flat zero map indicates no positive activation for that calculation. The app stores text and numeric inspection metadata locally, and images stay out of SQLite. Manual review is a separate status driven by the predicted class score.

[Dataset source](https://zenodo.org/records/18731788) · [Grad-CAM paper](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
