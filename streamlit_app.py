import os

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import streamlit as st

from inference import CHECKPOINT_PATH, ModelRuntime

st.set_page_config(page_title="Plant Disease Detector", layout="wide")

@st.cache_resource
def load_runtime():
    return ModelRuntime(CHECKPOINT_PATH, top_k=3)


LOW_CONFIDENCE_THRESHOLD = 0.25


def pretty_condition(condition):
    if condition.lower() == "healthy":
        return "Healthy leaf"
    return condition.replace("_", " ").strip()


def render_result(result):
    predictions = result["predictions"]
    if not predictions:
        st.warning("No predictions returned.")
        return

    top = predictions[0]
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.subheader(pretty_condition(top["condition"]))
        st.caption(f"{top['predicted_crop']} · {top['class']}")
        st.metric("Confidence", f"{top['confidence']:.2%}")
        st.progress(top["confidence"], text="Top prediction confidence")

    with right:
        st.markdown("**Top 3 predictions**")
        for item in predictions:
            with st.container(border=True):
                name_col, score_col = st.columns([4, 1])
                with name_col:
                    st.markdown(f"**{item['rank']}. {item['class']}**")
                    st.caption(f"{item['predicted_crop']} · {pretty_condition(item['condition'])}")
                with score_col:
                    st.markdown(f"**{item['confidence']:.2%}**")
                st.progress(item["confidence"])

    constraint = result.get("crop_constraint", {})
    if constraint.get("applied"):
        class_count = constraint["allowed_class_count"]
        class_label = "class" if class_count == 1 else "classes"
        st.info(
            f"Crop type '{constraint['crop']}' is limiting results to {class_count} matching {class_label}. "
            "Confidence is the model's image-level likelihood."
        )
        if result.get("unconstrained_top_crop") != constraint["crop"]:
            st.warning(
                f"Before limiting to the selected crop, the strongest image match was {result['unconstrained_top_class']} "
                f"({result['unconstrained_top_confidence']:.2%}). Check the selected crop if that seems correct."
            )
    elif not result["crop_recognized"]:
        st.warning(f"Crop '{result['supplied_crop']}' was not recognized. Running with crop unknown.")

    if top["confidence"] < LOW_CONFIDENCE_THRESHOLD:
        st.warning(
            "Low confidence. This symptom may be outside the trained disease list, so do not rely on this prediction."
        )


def main():
    st.header(
        "Plant Disease Detector"
    )

    runtime = load_runtime()

    with st.sidebar:
        st.header("About")
        st.write("This app combines a leaf image with crop type as basic information.")
        st.write("Selecting a crop limits predictions to conditions known for that crop. Use `unknown` to let the image decide.")
        st.write("Only the 38 trained classes can be predicted; for example, apple mites is not supported.")
        st.divider()
        st.caption("Best results: one leaf, close-up, good lighting, minimal background.")
        st.caption("Research aid only. Confirm important decisions with a plant pathology expert.")
        st.divider()
        st.caption("Launch command: streamlit run streamlit_app.py")

    if "result" not in st.session_state:
        st.session_state.result = None
    if "error" not in st.session_state:
        st.session_state.error = None
    if "upload_key" not in st.session_state:
        st.session_state.upload_key = None

    input_col, output_col = st.columns([1, 1], gap="large")

    with input_col:
        st.subheader("Input")
        uploaded = st.file_uploader(
            "Upload a leaf image",
            type=["jpg", "jpeg", "png", "webp"],
            help="JPG, PNG, or WEBP up to 12 MB.",
        )
        crop_options = list(runtime.crop_names)
        crop = st.selectbox(
            "Crop type (filters predictions)",
            options=crop_options,
            index=len(crop_options) - 1,
            help="When selected, only conditions for this crop are shown.",
        )

        upload_key = getattr(uploaded, "file_id", uploaded.name) if uploaded is not None else None
        if upload_key != st.session_state.upload_key:
            st.session_state.upload_key = upload_key
            st.session_state.result = None
            st.session_state.error = None

        too_large = uploaded is not None and uploaded.size > 12 * 1024 * 1024
        if uploaded is not None:
            size_mb = uploaded.size / (1024 * 1024)
            if too_large:
                st.error(f"Image is {size_mb:.2f} MB. Please use an image under 12 MB.")
            else:
                st.image(uploaded, caption=f"{uploaded.name} · {size_mb:.2f} MB", width="stretch")

        analyze = st.button(
            "Analyze leaf",
            type="primary",
            disabled=uploaded is None or too_large,
            width="stretch",
        )

    with output_col:
        st.subheader("Prediction")

        if analyze and uploaded is not None:
            with st.spinner("Running inference..."):
                try:
                    st.session_state.result = runtime.predict(uploaded.getvalue(), crop)
                    st.session_state.error = None
                except Exception as error:
                    st.session_state.result = None
                    st.session_state.error = str(error)

        if st.session_state.error:
            st.error(st.session_state.error)
        elif st.session_state.result:
            render_result(st.session_state.result)
        else:
            st.info("Upload a leaf image and click Analyze leaf to see predictions.")

    st.divider()
    st.caption(
        "PlantVillage images were collected under controlled conditions. Field images with varied backgrounds, lighting, or mixed symptoms may reduce accuracy."
    )


if __name__ == "__main__":
    main()
