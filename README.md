# SteelScan AI

SteelScan AI is a UCS321 academic prototype for the Tata Steel quality-inspection problem statement. It trains a custom CNN to classify surface images as **Crack Detected** or **No Crack Detected**. The Streamlit application provides single-image inspection, batch triage, Grad-CAM overlays, held-out analytics and a local SQLite history. It has no Tata Steel affiliation or industrial safety certification.

## Installation

Use 64-bit Python 3.11 with the Windows Python launcher. Run the PowerShell commands from the directory containing `app.py`. [Python installer downloads](https://www.python.org/downloads/windows/)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On Linux or macOS, create the environment with `python3.11 -m venv .venv` and use `./.venv/bin/python` in place of the Windows interpreter. Native Windows runs TensorFlow on CPU. For a supported NVIDIA setup on Linux or WSL2, install the driver and then run `python -m pip install "tensorflow[and-cuda]==2.18.1"` in the virtual environment. [TensorFlow installation guide](https://www.tensorflow.org/install/pip)

The stack uses TensorFlow/Keras, OpenCV, Pillow, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn, Streamlit, custom CSS and SQLite. The default batch size is 16. Lower it to 8 or 4 if memory is limited.

## Download and label the dataset

The reference is **Sheet Metal Components with Crack Defects**, published by Davide Pasanisi and Consorzio Intellimech. It contains real sheet-metal components in two publisher-labeled classes, cracked and non-defective, with four controlled backlit views per physical component. The publisher does not specify the alloy. The ZIP directory contains 441 PNGs under `broken/` and 441 under `ok/`. NEU-DET contains defect categories and cannot supply a healthy class for this setup. [Dataset record](https://zenodo.org/records/18731788) · [Download ZIP, 676.5 MB](https://zenodo.org/records/18731788/files/sheet_metal_component.zip?download=1)

1. Extract the ZIP into `data/raw/` so it contains `broken/` and `ok/`. Keep the original filenames.
2. Review capture membership. The archive names use a timestamp followed by a camera ID. The command below groups simultaneous views by timestamp. The ZIP has 238 broken timestamps and 111 normal timestamps. View counts vary. A timestamp groups simultaneous images but provides no evidence that distinct timestamps always represent different physical components. If the publisher supplies component IDs, use those in place of timestamps.
3. For your own data, use the same manifest format with columns `image,class,component`. Use paths relative to `data/raw/`, labels `crack` and `normal`, and a unique ID per physical component shared by every view.

```powershell
.\.venv\Scripts\python.exe -m src.organize --crack-dir data/raw/broken --normal-dir data/raw/ok --group-pattern '(?P<component>[0-9]{4}-[0-9]{2}-[0-9]{2}--[0-9]{2}-[0-9]{2}-[0-9]{2})_GX[0-9]+'
```

## Included pilot dataset

The project includes 60 original images, 30 from each class, sampled across the July 26 session for camera GX433723. The prepared split has 42 training images (21 cracked), 9 validation images (6 cracked), and 9 test images (3 cracked). The manifest `data/pilot_labels.csv` groups neighboring captures in blocks of three before splitting. This controls the camera angle and keeps neighboring images together. Separate blocks may still contain recaptures of the same component. Treat the pilot as a workflow demonstration. The image source is Pasanisi and Consorzio Intellimech, [Zenodo 18731788](https://zenodo.org/records/18731788), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Generated sample figures include resized versions of source images.

For the included pilot, use this preparation command, then run the training, evaluation and launch commands below.

```powershell
.\.venv\Scripts\python.exe -m src.dataset --manifest data/pilot_labels.csv --image-size 224
```

## Prepare, train, evaluate and launch

The first command below prepares the full archive. If you already prepared the pilot, start at the training command.

```powershell
.\.venv\Scripts\python.exe -m src.dataset --manifest data/raw/labels.csv --image-size 224
.\.venv\Scripts\python.exe -m src.train --epochs 25 --batch-size 16 --learning-rate 0.001
.\.venv\Scripts\python.exe -m src.evaluate --batch-size 16
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit opens at `http://localhost:8501`. You can launch it before training to explore the interface and see its setup states. The active texture checkpoint is included, so you can launch directly after installing dependencies. Retrain after preparing a different dataset. Preparation leaves the raw images intact and excludes corrupt and repeated views from the generated manifest. It writes exact post-filter class and split counts and exclusions to `data/processed/audit.json`. Review split sizes, class imbalance and the sample chart before training.

Training uses weighted binary cross-entropy, Adam and a checkpoint selected by minimum validation loss. The decision uses a fixed crack probability threshold of 0.5. Confidence is the predicted class score and is uncalibrated. The adjustable minimum confidence controls which results are routed to manual review during inspection.

## Active texture CNN

The dashboard uses the included `models/steelscan_texture.keras` checkpoint. It scored 23/27 on the newer same-camera cohort and missed 1 of 16 crack images. See the [texture evaluation](docs/texture_evaluation.md). To reproduce texture training with the included data, run `python -m src.train_texture` from the project root. Training writes to `results/texture-retrain/`. The original pilot commands and results below document the baseline.

## Original pilot results

The included `models/steelscan.keras` was trained on the 60-image pilot using a 12-epoch cap, batch size 16 and initial learning rate 0.001. Early stopping ended training after seven epochs. Minimum validation loss selected epoch 1.

| Held-out pilot metric | Observed |
| --- | ---: |
| Accuracy | 0.0% (0/9) |
| Crack precision, recall and F1 | 0.0% each |
| ROC AUC | 0.000 |
| Missed cracks | 3/3 |
| False alarms | 6/6 |

The checkpoint reversed every test label. All nine confidence scores were below 51%, so the default 70% rule flags them for manual review. Use it to demonstrate how to identify a failed experiment and review missed cracks. The tiny, time-confounded pilot leaves performance on future parts unresolved. Preparation generates original/prepared samples and class/split distribution charts. Training writes augmentation examples and `results/training.json`. Evaluation writes `results/metrics.json`, `results/test_predictions.csv` and figures in `results/graphs/`. The analytics page shows metrics when the checkpoint and split match the evaluation report. Examine false negatives first, including their denominator and the missed-crack examples.

See the [follow-up experiment](docs/followup_experiment.md) for a comparison on 22 additional captures.

## Project structure

```text
SteelScan-AI/
├── app.py, config.py, requirements.txt, README.md
├── .streamlit/config.toml
├── assets/styles.css
├── data/{raw,processed}/
├── models/
├── notebooks/exploration.ipynb
├── pages_ui/{overview,inspections,analytics,common}.py
├── results/graphs/
├── src/{organize,dataset,preprocessing,model,train,evaluate}.py
├── src/{predict,gradcam,database,utils}.py
├── tests/{test_core,test_dataset,test_tensorflow}.py
└── docs/{methodology,flowchart,project_report,viva_questions}.md
```

## Viva demonstration

1. Open the workflow and architecture diagrams. Explain why every view of one component stays in one split.
2. Open the preprocessing chart and class distribution. Explain the held-out split and the training-only augmentation.
3. With the included pilot split, try `data/raw/broken/2024-07-26--16-30-24_GX433723.png` and `data/raw/ok/2024-07-26--14-46-21_GX433723.png`. These held-out images carry the publisher’s cracked and non-defective labels, respectively. Discuss the classification, confidence and Grad-CAM opacity. Keep the default 70% threshold to show why these low-confidence pilot predictions go to manual review.
4. Run a small batch, download its CSV and locate a record in history. Demonstrate deletion using only a disposable demo entry.
5. Open Model Analytics. Read the false negatives and false-negative rate, then distinguish recall from precision. Explain the limits of backlit sheet metal and 224 × 224 inputs.

## Limitations and future work

Image-level results describe components in the prepared dataset. Similar manufacturing lots may still share visual characteristics across splits because grouping uses the known physical component or capture IDs. Exact-pixel filtering does not find every near duplicate. Downsampling can hide fine cracks. Grad-CAM highlights evidence used by the classifier and cannot segment or measure cracks. Validate on coil- or lot-held-out production steel, study calibration and report manual-review coverage before considering deployment.

Open the exploration notebook in a Python 3.11 Jupyter environment after preparing the dataset. See [methodology](docs/methodology.md), [diagrams](docs/flowchart.md), [project report](docs/project_report.md) and [viva preparation](docs/viva_questions.md).
