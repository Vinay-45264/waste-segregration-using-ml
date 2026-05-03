import cv2
import numpy as np
import requests
from tensorflow.keras.models import load_model
import uuid
from datetime import datetime

STREAM_URL = "http://10.17.193.185:81/stream"
MODEL_PATH = "../models/waste_classifier_best.keras"
IMG_SIZE = (224, 224)
CLASSES = ["Organic", "Paper", "Plastic"]
CONF_THRESH = 0.6

print("Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model loaded!")


def preprocess(frame):
    img = cv2.resize(frame, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img


def capture_frame():
    """Grabs a single frame from the stream."""
    response = requests.get(STREAM_URL, stream=True, timeout=10)
    bytes_data = b""

    for chunk in response.iter_content(chunk_size=16384):
        bytes_data += chunk

        start = bytes_data.find(b'\xff\xd8')
        end = bytes_data.find(b'\xff\xd9')

        if start != -1 and end != -1:
            jpg = bytes_data[start:end + 2]
            frame = cv2.imdecode(np.frombuffer(
                jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            response.close()   # ✅ close stream after one frame
            return frame

    return None


def predict(frame):
    inp = preprocess(frame)
    preds = model.predict(inp, verbose=0)[0]
    class_idx = np.argmax(preds)
    confidence = preds[class_idx]
    label = CLASSES[class_idx] if confidence >= CONF_THRESH else "Uncertain"
    return label, confidence, preds


# ── Main Loop ──────────────────────────────────────────────────────────────────
print("\n📷 Type anything and press Enter to capture & classify")
print("   Type 'exit' to quit\n")

while True:
    user_input = input(">>> ")

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    print("Capturing frame...")
    frame = capture_frame()

    if frame is None:
        print("❌ Failed to capture frame. Check stream URL.")
        continue

    label, confidence, preds = predict(frame)

    print(f"\n🗑️  Prediction : {label}")
    print(f"📊 Confidence : {confidence * 100:.1f}%")
    print(f"📈 All scores : {dict(zip(CLASSES, (preds * 100).round(1)))}\n")

    # Save image with label
    filename = f"capture_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    cv2.imwrite(filename, frame)
    print(f"💾 Saved as   : {filename}\n")
