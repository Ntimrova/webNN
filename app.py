import streamlit as st
from PIL import Image
from model import predict_efficientnet, predict_hf

st.set_page_config(page_title="webNN — Image Classifier", page_icon="🧠", layout="centered")

st.title("webNN: Класифікація зображень (2 моделі)")
st.write("Тimrova Nadia 4-IST")
st.write("Завантаж зображення, обери модель і натисни кнопку **Розпізнати**.")

UA_LABELS = {
    "lemon": "лимон",
    "orange": "апельсин",
    "banana": "банан",
}

model_choice = st.radio(
    "Оберіть модель:",
    ["EfficientNetB0 (Keras)", "ViT (HuggingFace)"],
    horizontal=True
)

uploaded_file = st.file_uploader("Завантажте JPG/PNG", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Завантажене зображення", use_container_width=True)

    if st.button("🔎 Розпізнати"):
        with st.spinner("Класифікація..."):
            if model_choice.startswith("EfficientNet"):
                preds = predict_efficientnet(image)
                st.subheader("Результати (EfficientNetB0):")
                for (_, label, prob) in preds:
                    ua = UA_LABELS.get(label, label)
                    st.write(f"**{ua}** ({label}) — {prob*100:.2f}%")
            else:
                preds = predict_hf(image)
                st.subheader("Результати (HuggingFace ViT):")
                for item in preds:
                    label = item["label"]
                    score = item["score"]
                    st.write(f"**{label}** — {score*100:.2f}%")
