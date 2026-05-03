import serial
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import time
import os

# ── Your settings ──────────────────────────────────────────
MODEL_PATH = "../models/c-waste_classifier_final.keras"
COM_PORT   = "COM3"
BAUD_RATE  = 115200
IMG_SIZE   = (224, 224)
COOLDOWN   = 5
SAVE_DIR   = os.path.dirname(os.path.abspath(__file__))  # same folder as script
# ───────────────────────────────────────────────────────────

CLASS_NAMES = {1: "Organic", 2: "Paper", 3: "Plastic"}

print("Loading model...")
model = load_model(MODEL_PATH)
print("Model loaded!")

print("Opening camera...")
cam = cv2.VideoCapture("http://192.0.0.4:8080/video")
print("Camera ready!")

print("Connecting to ESP32 on COM3...")
esp = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
print("ESP32 connected!")

img_counter = 1  # image numbering

def capture_and_classify():
    global img_counter

    ret, frame = cam.read()
    if not ret:
        print("ERROR: Camera not working")
        return None

    # Save image to same folder as script with timestamp name
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename  = f"capture_{img_counter:03d}_{timestamp}.jpg"
    save_path = os.path.join(SAVE_DIR, filename)
    cv2.imwrite(save_path, frame)
    print(f"  Saved     : {filename}")
    img_counter += 1

    img = cv2.resize(frame, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)

    prediction = model.predict(img, verbose=0)
    print(prediction)
    class_index = np.argmax(prediction) + 1
    confidence  = np.max(prediction) * 100

    print(f"  Result    : {CLASS_NAMES[class_index]}")
    print(f"  Confidence: {confidence:.1f}%")
    print(f"  Sending   : {class_index} to ESP32")
    return class_index  # always send regardless of confidence

print("\nSystem ready — waiting for waste...\n")

last_trigger_time = 0

while True:
    line = esp.readline().decode(errors="ignore").strip()

    if line == "IR_TRIGGERED":
        now = time.time()

        if now - last_trigger_time >= COOLDOWN:
            last_trigger_time = now
            print("─" * 40)
            print("Waste detected! Capturing image...")
            result = capture_and_classify()

            if result:
                esp.write(f"{result}\n".encode())
        else:
            remaining = COOLDOWN - (now - last_trigger_time)
            print(f"Cooldown... wait {remaining:.1f}s")

    elif line:
        print(f"ESP32: {line}")