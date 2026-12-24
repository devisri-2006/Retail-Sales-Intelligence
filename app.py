import json
from pathlib import Path
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="Brain MRI Review Assistant", page_icon="🧠", layout="wide")

DATA_DIR = Path(__file__).parent

@st.cache_data
def load_data():
    flags_df = pd.read_csv(DATA_DIR / "test_flags.csv")
    cohort = json.loads((DATA_DIR / "cohort_summary.json").read_text())
    judge_df = pd.read_csv(DATA_DIR / "judge_scores.csv")
    rubric_log = json.loads((DATA_DIR / "rubric_revision_log.json").read_text())
    report_text = (DATA_DIR / "REPORT.md").read_text()
    return flags_df, cohort, judge_df, rubric_log, report_text

@st.cache_resource
def load_model():
    weights_path = DATA_DIR / "resnet50_flag_best.pt"
    if not weights_path.exists():
        return None, "cpu"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, device

EVAL_TFM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def predict_uploaded_image(img: Image.Image, model, device):
    tensor = EVAL_TFM(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = float(torch.sigmoid(model(tensor)).squeeze().cpu().item())
    return prob

def find_local_image(raw_path: str):
    p = Path(raw_path)
    candidates = [
        DATA_DIR / "sample_images" / p.name,
        DATA_DIR.parent / "Mars-Shot-X-Dataset--main" / p.parent.name / p.name,
        Path("G:/My Drive/Mars-Shot-X-Dataset--main") / p.parent.name / p.name,
        p,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None

flags_df, cohort, judge_df, rubric_log, report_text = load_data()
model, device = load_model()

st.title("🧠 Brain MRI Review Assistant")
st.caption("AI Track Hackathon Demo — Screening aid only. A radiologist always makes the final call.")

total_slices = len(flags_df)
fp_count = int((flags_df["error_type"] == "false_positive").sum())
fn_count = int((flags_df["error_type"] == "false_negative").sum())
accuracy = float((flags_df["true_abnormal"] == flags_df["flagged"]).mean()) * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Unseen Test Slices", total_slices)
c2.metric("Accuracy", f"{accuracy:.2f}%")
c3.metric("False Positives / Negatives", f"{fp_count} FP | {fn_count} FN")
c4.metric("Judge Mean Score", f"{rubric_log.get('judge_mean_overall', 0)} / 5.0")

st.info(cohort["summary"])

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🩺 Doctor Upload Review",
    "🔍 Test Slice Reviewer",
    "📋 All 857 Slices",
    "⚖️ Judge & Manual Audit",
    "📄 Full Report",
])

with tab1:
    st.subheader("Upload a Brain MRI Scan for Live Screening")
    doc_threshold = st.slider("Doctor Flag Threshold", 0.10, 0.90, 0.50, 0.05, key="doc_thr")
    uploaded_file = st.file_uploader("Upload MRI image (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        col_img, col_out = st.columns([1, 1.4])
        with col_img:
            st.image(img, caption=uploaded_file.name, use_container_width=True)
        with col_out:
            if model is None:
                st.error("`resnet50_flag_best.pt` not found in `mri_assistant_outputs/`.")
            else:
                prob = predict_uploaded_image(img, model, device)
                flagged = prob >= doc_threshold
                if flagged:
                    st.error(f"🚩 **FLAGGED FOR REVIEW** (prob={prob:.4f} ≥ {doc_threshold:.2f})")
                else:
                    st.success(f"✅ **NO ABNORMALITY FLAG** (prob={prob:.4f} < {doc_threshold:.2f})")

                draft_summary = (
                    f"Uploaded scan {uploaded_file.name}: flagged={flagged} (prob={prob:.4f}, threshold={doc_threshold:.2f}). "
                    f"Screening aid only; no tumor subtype claimed. "
                    f"Limitations: Trained only on the open MRI dataset; may not generalize to unseen scanners or protocols. "
                    f"Final clinical decision belongs to the radiologist."
                )
                st.text_area("Grounded Draft Summary", draft_summary, height=140)
                st.download_button(
                    "Download Summary (.txt)",
                    data=draft_summary,
                    file_name=f"{Path(uploaded_file.name).stem}_review_summary.txt",
                )

with tab2:
    st.subheader("Interactive Threshold & Slice Review")
    col_ctrl, col_view = st.columns([1, 2])
    with col_ctrl:
        idx = st.slider("Select Test Slice Index", 0, total_slices - 1, 0)
        threshold = st.slider("Flag Threshold", 0.10, 0.90, 0.50, 0.05, key="test_thr")
        row = flags_df.iloc[idx]
        prob = float(row["prob_abnormal"])
        flagged = prob >= threshold

        st.error(f"🚩 FLAGGED (p={prob:.4f})") if flagged else st.success(f"✅ NOT FLAGGED (p={prob:.4f})")
        st.write(f"**Error Type:** `{row['error_type']}` | **Reference Class:** `{row['true_class']}`")

    with col_view:
        img_match = find_local_image(row["path"])
        if img_match:
            st.image(Image.open(img_match).convert("RGB"), caption=img_match.name, width=360)
        else:
            st.warning(f"Local image preview not found for `{Path(row['path']).name}`.")
        st.text_area(
            "Grounded Draft Summary",
            f"Slice {Path(row['path']).name}: flagged={flagged} (prob={prob:.4f}). Screening aid only; radiologist makes the final call.",
            height=100,
        )

with tab3:
    st.subheader(f"All {total_slices} Unseen Test Slices")
    filter_choice = st.selectbox("Filter", ["all", "flagged", "false_negative", "false_positive", "correct"])
    view_df = flags_df.copy()
    if filter_choice == "flagged":
        view_df = view_df[view_df["flagged"] == 1]
    elif filter_choice != "all":
        view_df = view_df[view_df["error_type"] == filter_choice]

    st.bar_chart(flags_df["error_type"].value_counts())
    st.dataframe(view_df, use_container_width=True, height=420)
    st.download_button(
        "Download Filtered CSV",
        data=view_df.to_csv(index=False),
        file_name=f"test_flags_{filter_choice}.csv",
        mime="text/csv",
    )

with tab4:
    st.subheader("LLM-as-a-Judge & Manual Audit")
    st.write(f"**Agreement (|judge - manual| ≤ 0.5):** `{rubric_log.get('agreement_within_0_5', 0) * 100:.1f}%`")
    st.write(f"**Rubric Revision:** {rubric_log.get('rubric_revision', '')}")
    st.dataframe(judge_df, use_container_width=True)

with tab5:
    st.markdown(report_text)