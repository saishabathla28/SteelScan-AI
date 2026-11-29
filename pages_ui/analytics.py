import pandas as pd
import streamlit as st

from config import APP_GRAPHS, APP_MODEL
from pages_ui.common import evaluation, get_model, metrics_row, scores


def show_chart(name, caption, destination=st):
    path = APP_GRAPHS / f"{name}.png"
    if path.is_file():
        destination.image(str(path), caption=caption)
    else:
        destination.caption(f"{caption} · No examples or artifact available.")


def show():
    st.title("Model Analytics")
    result = evaluation()
    if result:
        scores(result)
        st.caption(result["cohort"])
        metrics_row([("ROC AUC", f"{result['auc']:.3f}"), ("Missed cracks", result["false_negative"]),
                     ("False-negative rate", f"{result['false_negative_rate']:.1%}"),
                     ("Test images", result["test_images"])])
        if result["true_positive"] == 0:
            st.warning("The checkpoint missed every labeled crack in this test split.")
        st.caption(f"Held-out image-level results at a crack threshold of {result['threshold']:.2f}. "
                   "The manual-review setting applies during inspection.")
        left, right = st.columns(2)
        show_chart("confusion", "Confusion matrix", left)
        show_chart("roc", "ROC curve", right)
        left, right = st.columns(2)
        show_chart("accuracy", "Training and validation accuracy", left)
        show_chart("loss", "Training and validation loss", right)
        with st.expander("Classification report"):
            report = pd.DataFrame(result["classification_report"]).drop(columns="accuracy").T
            st.dataframe(report)
        st.subheader("Held-out prediction examples")
        if result["true_positive"] + result["true_negative"]:
            show_chart("correct", "Correct predictions")
        else:
            st.caption("No correct predictions in this run.")
        show_chart("incorrect", "Incorrect predictions · missed cracks shown first")
    else:
        st.info("The saved texture-model evaluation is unavailable.")
    st.subheader("Dataset")
    for name, title in (("source_samples", "Labeled sheet-metal examples from the pilot"),
                        ("distribution", "Class and split distribution"),
                        ("preprocessing", "Original and prepared images"),
                        ("augmentation", "Training-only augmentation")):
        show_chart(name, title)
    st.subheader("CNN architecture")
    if APP_MODEL.is_file() and (model := get_model()) is not None:
        lines = []
        model.summary(print_fn=lines.append)
        st.code("\n".join(lines), language=None)
    else:
        st.write("RGB → augmentation → 32/64/128-filter Conv–BN–Pool blocks → "
                 "spatial and max pooling → dense → dropout → sigmoid.")
