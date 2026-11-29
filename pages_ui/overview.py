import streamlit as st

from config import DATASET_URL
from pages_ui.common import evaluation, inspection_totals, scores
from src.database import history


def dashboard(inspection_page):
    st.title("SteelScan AI")
    st.write("Inspect steel surface images for cracks and review the regions that influenced each prediction.")
    st.page_link(inspection_page, label="Start a surface inspection", icon=":material/arrow_forward:")
    st.subheader("Local inspection activity")
    inspection_totals(history())
    st.subheader("Held-out model performance")
    metrics = evaluation()
    if metrics:
        scores(metrics)
        st.caption(f"{metrics['test_images']} test images · ROC AUC {metrics['auc']:.3f} · "
                   f"{metrics['false_negative']} missed cracks")
    else:
        st.info("Held-out metrics appear after training and evaluation.")
    with st.container(border=True):
        st.markdown("#### Industrial problem")
        st.write("The UCS321 problem statement asks for a CNN to identify surface cracks in steel "
                 "plates for a Tata Steel quality-inspection scenario. The prototype explores how "
                 "image screening could support inspection and maintenance decisions.")


def about():
    st.title("About the Model")
    st.info("SteelScan AI is an independent UCS321 academic prototype. It has no Tata Steel "
            "affiliation or certification for industrial safety decisions.")
    st.subheader("Problem statement")
    st.write("Tata Steel Ltd. is automating quality inspection in its manufacturing process. "
             "Develop a CNN-based image recognition system to identify surface cracks in steel plates "
             "from high-resolution images, enabling predictive maintenance and reducing defects in production.")
    st.subheader("Dataset and preprocessing")
    st.write("The reference dataset contains backlit images of cracked and non-defective sheet-metal "
             "components. The archive has 441 images per class, and the alloy is unspecified. Decoded duplicates "
             "and corrupt files are excluded, and capture timestamps are assigned to stratified 70/15/15 "
             "splits. Images are letterboxed to 224 × 224 by default and scaled to [0, 1].")
    st.link_button("Open the dataset record", DATASET_URL)
    st.subheader("Training and evaluation")
    st.write("The active texture CNN emphasizes local image detail and uses spatial and max pooling, dropout and a sigmoid score. "
             "Training uses augmentation, Adam and binary cross-entropy. Validation loss selects the "
             "checkpoint. Held-out evaluation reports accuracy, precision, recall, F1, ROC AUC and missed cracks.")
    st.subheader("Grad-CAM")
    st.write("Grad-CAM highlights image regions that influenced the predicted class. It cannot "
             "delineate a crack precisely or measure its length or width.")
    st.subheader("Applications and next steps")
    st.write("Potential uses include operator triage, batch screening and inspection traceability. "
             "Backlighting, part geometry and downsampling can affect performance. Validate on labeled "
             "production steel plates across coils, lighting and cameras. Calibration and segmentation "
             "are separate future experiments.")
