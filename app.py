from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.config import (
    ALLOWED_EXTENSIONS,
    CONFIDENCE_THRESHOLD,
    MOBILENET_MODEL_PATH,
)
from src.prediction import predict_waste_image

st.set_page_config(
    page_title="SmartWaste AI",
    page_icon="♻️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-banner {
        background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 60%, #43a047 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .result-card {
        background-color: #f1f8e9;
        border-left: 5px solid #2e7d32;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .warn-card {
        background-color: #fff8e1;
        border-left: 5px solid #f9a825;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_home() -> None:
    st.markdown(
        """
        <div class="main-banner">
            <h1>♻️ SmartWaste AI</h1>
            <p>Deep Learning Based Waste Classification with Smart Recycling Advisor</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(
        "Upload a waste image to identify its material category using a "
        "MobileNetV2 deep learning model, inspect prediction confidence, "
        "and view practical recycling recommendations."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("**1. Waste Classification**\n\nIdentifies six waste categories.")

    with col2:
        st.info(
            "**2. Plastic Condition**\n\nSeparate Clean vs Dirty Plastic model "
            "is not trained yet."
        )

    with col3:
        st.info("**3. Smart Advisor**\n\nCategory-specific recycling and disposal guidance.")


def render_classifier() -> None:
    st.header("🔍 Waste Image Classifier & Smart Recycling Advisor")

    if not MOBILENET_MODEL_PATH.exists():
        st.error(
            f"MobileNetV2 model not found: `{MOBILENET_MODEL_PATH}`. "
            "Please train the MobileNetV2 model first."
        )
        return

    uploaded_file = st.file_uploader(
        "Upload a waste image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.caption("Upload an image to begin classification.")
        return

    file_ext = Path(uploaded_file.name).suffix.lower()

    if file_ext not in ALLOWED_EXTENSIONS:
        st.error("Unsupported file format. Please upload JPG, JPEG, or PNG.")
        return

    try:
        image = Image.open(uploaded_file)
        image.verify()
        uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file appears corrupted or is not a valid image.")
        return

    left_col, right_col = st.columns([1, 1.3])

    with left_col:
        st.image(
            image,
            caption=f"Uploaded Image: {uploaded_file.name}",
            use_container_width=True,
        )
        predict_clicked = st.button(
            "Predict Waste Category",
            type="primary",
            use_container_width=True,
        )

    with right_col:
        if not predict_clicked:
            st.caption("Click Predict Waste Category to analyze the image.")
            return

        with st.spinner("Analyzing waste image..."):
            result = predict_waste_image(image)

        if not result.get("model_available"):
            st.error(result.get("error", "Model unavailable."))
            return

        category = result["predicted_category"]
        confidence = result["confidence"]

        st.markdown(
            f"""
            <div class="result-card">
                <h3>Predicted Category: {category.title()}</h3>
                <p><strong>Model Confidence:</strong> {confidence}%
                (not a guarantee of real-world accuracy)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result["is_low_confidence"]:
            st.markdown(
                f"""
                <div class="warn-card">
                    <strong>⚠️ Low Confidence Warning:</strong>
                    Prediction confidence is below
                    {int(CONFIDENCE_THRESHOLD * 100)}%.
                    Please verify the result manually.
                </div>
                """,
                unsafe_allow_html=True,
            )

        probs = result["probabilities"]
        prob_df = pd.DataFrame(
            {
                "Category": list(probs.keys()),
                "Probability (%)": list(probs.values()),
            }
        ).sort_values("Probability (%)", ascending=False)

        st.subheader("Category Probability Distribution")
        st.bar_chart(prob_df.set_index("Category"))

        if category.lower() == "plastic" and result.get("plastic_condition"):
            p_info = result["plastic_condition"]
            st.subheader("🧴 Plastic Condition Assessment")
            st.write(f"**Condition Status:** {p_info.get('condition')}")

            if p_info.get("confidence") is not None:
                st.write(f"**Condition Confidence:** {p_info.get('confidence')}%")

            if p_info.get("status") == "unavailable":
                st.info(
                    "Clean vs Dirty Plastic classification is not available yet "
                    "because its separate model has not been trained."
                )
            elif p_info.get("message"):
                st.info(p_info["message"])

        advice = result["recycling_advice"]

        st.subheader("♻️ Smart Recycling Advisor")

        if advice.get("condition_note"):
            st.success(advice["condition_note"])

        st.markdown("**Recycling Instructions:**")
        for item in advice["recycling_instructions"]:
            st.write(f"- {item}")

        st.markdown("**Disposal Recommendations:**")
        for item in advice["disposal_recommendations"]:
            st.write(f"- {item}")

        st.markdown("**Environmental Benefits:**")
        for item in advice["environmental_benefits"]:
            st.write(f"- {item}")

        st.markdown("**Practical Handling Tips:**")
        for item in advice["handling_tips"]:
            st.write(f"- {item}")


def render_about() -> None:
    st.header("📘 About SmartWaste AI")

    st.markdown(
        """
        - **Objective:** Classify waste images into six categories and provide
          practical recycling guidance.
        - **Categories:** Cardboard, Glass, Metal, Paper, Plastic, and Trash.
        - **Tech Stack:** Python, TensorFlow/Keras, NumPy, Pandas, Pillow,
          and Streamlit.
        - **Deep Learning Model:** MobileNetV2 transfer learning with a
          six-class softmax output.
        - **Workflow:** Dataset inspection → preprocessing and splitting →
          model training → test evaluation → image prediction →
          recycling advisor.
        - **Plastic Condition:** A separate Clean vs Dirty Plastic model is
          planned but has not been trained yet.
        """
    )


def main() -> None:
    page = st.sidebar.radio(
        "Navigation",
        ["Home", "Classifier", "About Project"],
    )

    if page == "Home":
        render_home()
    elif page == "Classifier":
        render_classifier()
    else:
        render_about()


if __name__ == "__main__":
    main()
