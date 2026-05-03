from dotenv import load_dotenv
import os

load_dotenv()

WEBCAM_URL = os.getenv("WEBCAM_URL", "http://192.168.1.100:8080/video")
MODEL_PATH = os.getenv("MODEL_PATH", "models/waste_classifier_best.keras")


import cv2
import numpy as np
import tensorflow as tfq
from tensorflow.keras.models import load_model
import time
import os

# Load model
model = load_model("../models/waste_classifier_best.keras")

labels = ["Organic", "Paper", "Plastic"]

# 🔥 Use your IP webcam
web_cam_url = "http://192.0.0.4:8080/video"
cap = cv2.VideoCapture(web_cam_url, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("❌ Cannot access IP camera")
    exit()

# Output folder
output_dir = "../outputs"
os.makedirs(output_dir, exist_ok=True)
img_count = 0

print("Starting IP Webcam... Press 'q' to exit, 's' to save 📸")

# FPS
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame not received")
        continue

    # ---------- PREPROCESS ----------
    img = cv2.resize(frame, (224, 224))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    # ---------- PREDICTION ----------
    predictions = model.predict(img, verbose=0)
    score = np.max(predictions)
    class_idx = np.argmax(predictions)
    result = labels[class_idx]

    # ---------- COLOR ----------
    if result == "Organic":
        color = (0, 255, 0)
    elif result == "Paper":
        color = (255, 0, 0)
    else:
        color = (0, 0, 255)

    # ---------- LABEL ----------
    label = f"{result} ({score * 100:.1f}%)"

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.8, 2)

    x, y = 20, 40

    cv2.rectangle(frame, (x, y - th - 10), (x + tw, y + 5), (0, 0, 0), -1)
    cv2.putText(frame, label, (x, y), font, 0.8, color, 2, cv2.LINE_AA)

    # ---------- FPS ----------
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {int(fps)}", (20, 80), font, 0.7, (255, 255, 0), 2)

    # ---------- DISPLAY ----------
    display_frame = cv2.resize(frame, (800, 600))
    cv2.imshow("Waste Classifier", display_frame)

    # ---------- KEY ----------
    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        filename = f"{output_dir}/{result}_{img_count}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Saved: {filename}")
        img_count += 1

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
