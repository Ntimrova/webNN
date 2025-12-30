from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np

from transformers import pipeline
import os
import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# ===== 1) EfficientNetB0 (Keras Applications) =====
keras_model = EfficientNetB0(weights="imagenet")

def prepare_image(image: Image.Image, target_size=(224, 224)):
    image = image.convert("RGB").resize(target_size)
    arr = img_to_array(image)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return arr

def predict_efficientnet(image: Image.Image):
    x = prepare_image(image)
    preds = keras_model.predict(x, verbose=0)
    return decode_predictions(preds, top=3)[0]  # [(id, label, prob), ...]

# ===== 2) HuggingFace (PyTorch) =====
hf_classifier = pipeline(
    task="image-classification",
    model="google/vit-base-patch16-224",
    framework="pt"   # КЛЮЧЕВО: заставляем использовать PyTorch
)

def predict_hf(image: Image.Image):
    image = image.convert("RGB")
    out = hf_classifier(image, top_k=3)
    # out: [{'label': '...', 'score': 0.99}, ...]
    return out
