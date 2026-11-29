import hashlib
import sqlite3

import streamlit as st

from config import LABELS
from pages_ui.common import (STATUSES, decode_upload, export_csv, get_model,
                             inspection_totals, table)
from src.database import add_many, delete, history
from src.predict import inspect


def confidence_control(key):
    return st.slider("Minimum confidence for automatic triage", 50, 100, 70, key=key,
                     format="%d%%", help="Lower-confidence predictions are flagged for manual inspection.") / 100


def single():
    st.title("AI Surface Inspection")
    upload = st.file_uploader("Upload a surface image", type=["jpg", "jpeg", "png"])
    if not upload:
        st.session_state.pop("single_result", None)
        st.info("Choose a JPG or PNG image to begin.")
        return
    try:
        rgb = decode_upload(upload)
    except ValueError as error:
        st.error(str(error))
        return
    minimum = confidence_control("single_threshold")
    signature = (upload.name, hashlib.sha256(upload.getvalue()).hexdigest(), minimum)
    previous = st.session_state.get("single_result")
    if previous and previous[0] != signature:
        st.session_state.pop("single_result")
    if "single_result" not in st.session_state:
        st.image(rgb, caption="Image preview", width=420)
    if st.button("Analyze Surface", type="primary"):
        model = get_model()
        if model is not None:
            try:
                with st.spinner("Analyzing surface and generating Grad-CAM…"):
                    result, heat = inspect(model, rgb, minimum, explain=True)
                    record = add_many([(upload.name, result)])[0]
                    st.session_state.single_result = (signature, record, heat)
            except (ValueError, RuntimeError, sqlite3.Error) as error:
                st.error(f"Inspection failed. {error}")
    if "single_result" not in st.session_state:
        return
    from src.gradcam import colorize, overlay

    _, record, heat = st.session_state.single_result
    status = record["status"]
    color = {LABELS[0]: "#64e3a5", LABELS[1]: "#ff858a", "Manual Review": "#ffcb6b"}[status]
    st.markdown(f'<div class="inspection-status" style="color:{color};border:1px solid {color}">'
                f'{status}</div>', unsafe_allow_html=True)
    if status == "Manual Review":
        st.warning("Confidence is below the selected threshold. Inspect the surface manually.")
    st.write(f"Predicted class **{record['prediction']}** · Model confidence "
             f"**{record['confidence']:.1%}** · {record['processing_ms']:.0f} ms")
    opacity = st.slider("Heatmap opacity", 0.0, 1.0, 0.55, step=0.05)
    for column, image, caption in zip(st.columns(3), (rgb, colorize(heat), overlay(rgb, heat, opacity)),
                                      ("Original", "Grad-CAM heatmap", "Heatmap overlay")):
        column.image(image, caption=caption, use_container_width=True)
    st.caption("Grad-CAM highlights regions that influenced classification. It cannot segment or measure a crack.")
    export_csv("Download inspection report", table([record]), "steelscan-inspection.csv")


def batch():
    st.title("Batch Inspection")
    uploads = st.file_uploader("Upload surface images", type=["jpg", "jpeg", "png"],
                               accept_multiple_files=True)
    minimum = confidence_control("batch_threshold")
    signature = (tuple((item.name, hashlib.sha256(item.getvalue()).hexdigest())
                       for item in uploads), minimum)
    previous = st.session_state.get("batch_result")
    if previous and previous[0] != signature:
        st.session_state.pop("batch_result")
    if st.button("Analyze Batch", type="primary", disabled=not uploads):
        model = get_model()
        if model is not None:
            progress = st.progress(0, text="Analyzing batch")
            items, errors = [], []
            for i, upload in enumerate(uploads, 1):
                try:
                    result, _ = inspect(model, decode_upload(upload), minimum)
                    items.append((upload.name, result))
                except (ValueError, RuntimeError) as error:
                    errors.append(f"{upload.name} — {error}")
                progress.progress(i / len(uploads), text=f"Processed {i} of {len(uploads)} uploads")
            progress.empty()
            try:
                records = add_many(items) if items else []
                st.session_state.batch_result = (signature, records, errors)
            except sqlite3.Error as error:
                st.error(f"Could not save batch results. {error}")
    if "batch_result" in st.session_state:
        _, records, errors = st.session_state.batch_result
        inspection_totals(records)
        for error in errors:
            st.warning(error)
        if records:
            frame = table(records)
            display = frame.assign(confidence=frame.confidence_fraction.map("{:.1%}".format))
            st.dataframe(display.drop(columns="confidence_fraction"), hide_index=True)
            export_csv("Download batch report", frame, "steelscan-batch.csv")
    elif not uploads:
        st.info("Upload multiple images to produce a batch report.")


def show_history():
    st.title("Inspection History")
    try:
        rows = history()
    except sqlite3.Error as error:
        st.error(f"Could not open local history. {error}")
        return
    if not rows:
        st.info("Completed inspections will appear here.")
        return
    search = st.text_input("Search by filename")
    statuses = st.multiselect("Filter by triage status", STATUSES)
    by_id = {row["id"]: row for row in rows if search.casefold() in row["filename"].casefold()
             and (not statuses or row["status"] in statuses)}
    if not by_id:
        st.info("No matching inspections.")
        return
    frame = table(list(by_id.values()))
    display = frame.assign(confidence=frame.confidence_fraction.map("{:.1%}".format))
    st.caption("Timestamps are in UTC.")
    st.dataframe(display.drop(columns="confidence_fraction"), hide_index=True)
    export_csv("Export filtered history", frame, "steelscan-history.csv")
    with st.expander("Delete inspections"):
        ids = st.multiselect("Select inspection records", list(by_id),
                             format_func=lambda i: f"#{i} · {by_id[i]['filename']}")
        confirm = st.checkbox("Confirm permanent deletion of the selected records")
        if st.button("Delete selected records", disabled=not ids or not confirm):
            try:
                delete(ids)
                st.rerun()
            except sqlite3.Error as error:
                st.error(f"Could not delete records. {error}")
