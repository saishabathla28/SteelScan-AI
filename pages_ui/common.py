import io

import pandas as pd
import streamlit as st

from config import APP_MODEL, APP_RESULTS, APP_SPLITS, LABELS
from src.predict import load_model
from src.preprocessing import read_rgb
from src.utils import file_hash, read_json

STATUSES = (*LABELS, "Manual Review")


@st.cache_resource(show_spinner=False)
def checkpoint(signature):
    return load_model(APP_MODEL)


def get_model():
    if not APP_MODEL.is_file():
        st.info("A trained checkpoint is required. Restore the included texture checkpoint or retrain it using the README.")
        return None
    try:
        return checkpoint(file_hash(APP_MODEL))
    except (ValueError, OSError, ImportError, TypeError) as error:
        st.error(f"Could not load checkpoint. {error}")
        return None


def evaluation():
    try:
        metrics = read_json(APP_RESULTS / "metrics.json")
        if (metrics["model_sha256"] == file_hash(APP_MODEL)
                and metrics["splits_sha256"] == file_hash(APP_SPLITS)):
            return metrics
    except (OSError, ValueError, KeyError):
        pass
    return None


def decode_upload(upload):
    data = upload.getvalue()
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("File exceeds 20 MB.")
    return read_rgb(io.BytesIO(data))


def metrics_row(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def scores(metrics):
    metrics_row([(label, f"{metrics[key]:.1%}") for label, key in
                 (("Accuracy", "accuracy"), ("Precision", "precision"),
                  ("Recall", "recall"), ("F1 score", "f1"))])


def inspection_totals(rows):
    metrics_row([("Images inspected", len(rows)), ("Cracks detected", sum(
        row["status"] == LABELS[1] for row in rows)), ("Non-cracked", sum(
        row["status"] == LABELS[0] for row in rows)), ("Manual review", sum(
        row["status"] == "Manual Review" for row in rows))])


def table(rows):
    return pd.DataFrame(rows).rename(columns={"confidence": "confidence_fraction"})


def export_csv(label, frame, name):
    # Escape spreadsheet formula prefixes in user-provided filenames.
    safe = frame.copy()
    if "filename" in safe:
        safe["filename"] = safe["filename"].map(
            lambda value: "'" + value if value.lstrip().startswith(("=", "+", "-", "@"))
            or value.startswith(("\t", "\r", "\n")) else value)
    st.download_button(label, safe.to_csv(index=False).encode("utf-8"),
                       file_name=name, mime="text/csv")
