import io
import os
from typing import Optional

import requests
import streamlit as st
from PIL import Image


def get_api_base_url() -> str:
    return os.getenv("API_BASE_URL", "http://localhost:8000")


def preprocess_image(image: Image.Image, size: tuple[int, int] = (150, 150)) -> bytes:
    # The FastAPI service handles preprocessing; we still convert to a sensible format
    img = image.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.getvalue()


def call_predict_api(api_url: str, image_bytes: bytes) -> Optional[dict]:
    url = f"{api_url.rstrip('/')}/predict"
    files = {"file": ("image.jpg", image_bytes, "image/jpeg")}
    try:
        resp = requests.post(url, files=files, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"API error {resp.status_code}: {resp.text}")
            return None
    except requests.RequestException as e:
        st.error(f"Request failed: {e}")
        return None


def main() -> None:
    st.set_page_config(page_title="Cats vs Dogs Classifier", page_icon="🐾", layout="centered")
    st.title("Cats vs Dogs Classifier")
    st.caption("Uploads an image, calls FastAPI, and shows prediction from MLflow model")

    # Sarcastic login gate
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if not st.session_state.authenticated:
        st.subheader("Let's first verify you're neither dog nor cat 🕵️")
        st.write("Answer this highly scientific question to proceed.")
        choice = st.radio(
            "Which one sounds most like you today?",
            [
                "Meow (cat)",
                "Woof (dog)",
                "I'm a sophisticated human (neither)",
            ],
            index=2,
        )
        phrase = st.text_input(
            "Type the sacred phrase to prove humanity",
            placeholder="I solemnly swear I'm not a cat or a dog",
        )
        if st.button("Verify and Continue"):
            if choice == "I'm a sophisticated human (neither)" and phrase.strip():
                st.session_state.authenticated = True
                st.success("Verification complete. Clearly not a cat. Probably not a dog.")
            else:
                st.error("Suspicious. Try picking 'neither' and typing the phrase.")
        st.stop()

    api_base = get_api_base_url()
    with st.sidebar:
        st.subheader("Settings")
        st.text_input("API Base URL", value=api_base, key="api_base")
        if st.button("Check Health"):
            try:
                r = requests.get(f"{st.session_state.api_base.rstrip('/')}/health", timeout=10)
                st.success(f"Health: {r.status_code} {r.text}")
            except Exception as e:
                st.error(f"Health check failed: {e}")

    uploaded = st.file_uploader("Upload an image of a cat or dog", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        try:
            image = Image.open(uploaded)
        except Exception:
            st.error("Invalid image file")
            return

        st.image(image, caption="Preview", use_container_width=True)

        if st.button("Predict"):
            with st.spinner("Calling API..."):
                img_bytes = preprocess_image(image)
                result = call_predict_api(st.session_state.api_base, img_bytes)
            if result is not None:
                label = result.get("label")
                prob = result.get("probability")
                st.success(f"Prediction: {label}")
                if isinstance(prob, (float, int)):
                    st.progress(min(max(float(prob), 0.0), 1.0))
                    st.write(f"Probability: {float(prob):.4f}")


if __name__ == "__main__":
    main()


