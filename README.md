# ♻️ Waste Segregation System

An AI-powered waste classification system using **MobileNetV2** (Transfer Learning) and **ESP32-CAM** to automatically segregate waste into **Organic**, **Paper**, and **Plastic** categories in real time.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Future Enhancements — IoT](#future-enhancements--iot)

---

## Overview

The system uses a camera feed (IP Webcam or ESP32-CAM) to capture images of waste items. A trained deep learning model classifies the waste type and sends a signal back to an ESP32 microcontroller, which physically sorts the waste using a servo motor.

**Tech Stack:**
- Python 3, TensorFlow / Keras (MobileNetV2)
- OpenCV (live camera feed)
- ESP32-CAM (image capture via Wi-Fi)
- Arduino / C++ (servo control via IR trigger)
- `pyserial` (Python ↔ ESP32 serial communication)

---

## Project Structure

```
waste-segregration-project/
│
├── src/
│   ├── train.py          # Model training (Phase 1 + Phase 2 fine-tuning)
│   ├── train_again.py    # Resume/continue training
│   ├── predict.py        # Real-time prediction via IP Webcam
│   ├── predict1.py       # Alternate prediction script
│   └── manual_test.py    # Manual image testing
│
├── serial_output/
│   └── predict.py        # ESP32 serial trigger → classify → send result back
│
├── iot-part/
│   ├── CameraWebServer/  # ESP32-CAM firmware (serves video stream)
│   └── sketch_apr6a/     # ESP32 main sketch (IR sensor + servo control)
│
├── models/               # Trained model files (not tracked by Git)
├── dataset/              # Training dataset (not tracked by Git)
├── outputs/              # Saved prediction captures
│
├── .env                  # Environment variables (not tracked by Git)
├── .env.example          # Safe template to share
├── .gitignore
└── README.md
```

---

## How It Works

```
Waste placed on conveyor
        │
        ▼
IR Sensor (ESP32) detects object
        │
        ▼
ESP32 sends "IR_TRIGGERED" via Serial (COM3)
        │
        ▼
Python (serial_output/predict.py) receives trigger
        │
        ▼
Camera captures frame → MobileNetV2 classifies
        │
        ▼
Result (1=Organic / 2=Paper / 3=Plastic) sent to ESP32
        │
        ▼
ESP32 rotates servo → waste drops into correct bin
```

---

## Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/waste-segregration-project.git
cd waste-segregration-project
```

### 2. Create & Activate Virtual Environment

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install tensorflow opencv-python pyserial python-dotenv matplotlib numpy
```

### 4. Configure Environment Variables

```bash
# Copy the example file
copy .env.example .env    # Windows
cp .env.example .env      # macOS/Linux

# Edit .env with your actual values
# e.g., set your camera IP, COM port, model path
```

### 5. Flash ESP32 Firmware

- Open `iot-part/CameraWebServer/CameraWebServer.ino` in Arduino IDE
- Set your Wi-Fi credentials in the sketch
- Flash to your ESP32-CAM board

---

## Usage

### Train the Model

```bash
cd src
python train.py
```

### Run Real-Time Prediction (IP Webcam)

```bash
cd src
python predict.py
# Press 's' to save a frame, 'q' to quit
```

### Run Full IoT Pipeline (ESP32 + Serial)

```bash
cd serial_output
python predict.py
# Waits for IR trigger from ESP32, classifies, sends result back
```

---

## Model Performance

| Metric | Value |
|---|---|
| Architecture | MobileNetV2 (Transfer Learning) |
| Input Size | 224 × 224 px |
| Classes | Organic, Paper, Plastic |
| Training Strategy | Phase 1 (frozen base) + Phase 2 (fine-tuning) |
| Best Model | `waste_classifier_best.keras` |

---

## Future Enhancements — IoT

These are planned improvements to extend the system with more advanced IoT capabilities:

### 🌐 1. Cloud Connectivity (MQTT / HTTP API)
- Send classification results to a cloud dashboard (e.g., AWS IoT, Firebase, Adafruit IO) in real time
- Log every detected waste item with timestamp, class, and confidence score
- View live stats from anywhere via a web dashboard

### 📊 2. Real-Time Monitoring Dashboard
- Build a web dashboard (Node.js / Flask) that displays:
  - Live waste count per category
  - Bin fill levels (using ultrasonic sensors)
  - Daily/weekly segregation statistics
- Alert notifications when a bin is full

### 🔔 3. Bin Full Detection & Alerts
- Add **HC-SR04 ultrasonic sensors** to each bin to measure fill level
- Send WhatsApp / SMS / Email alerts when a bin exceeds 80% capacity using Twilio or similar APIs

### 📷 4. On-Device Inference (ESP32-CAM)
- Convert the Keras model to **TensorFlow Lite** (`.tflite`) format
- Run inference directly on the ESP32-CAM (no PC required)
- Fully standalone embedded system with no dependency on a laptop

### 🔋 5. Solar-Powered Operation
- Integrate a solar panel + LiPo battery circuit for outdoor deployment
- Low-power sleep modes on ESP32 between IR triggers

### 🗃️ 6. Multi-Class Expansion
- Add more waste categories: **Glass**, **Metal**, **E-Waste**, **Cardboard**
- Retrain the model with a larger, more diverse dataset

### 🤖 7. Robotic Arm Integration
- Replace the servo flap with a **robotic arm** for precise bin placement
- Support more than 3 bins without mechanical complexity

### 🏭 8. Multiple Conveyor Support
- Connect multiple conveyor units to a central Raspberry Pi hub
- Each unit runs its own ESP32; the Pi orchestrates classification and logging

### 📱 9. Mobile App
- React Native app for:
  - Live camera feed viewer
  - Classification history
  - Push notifications for full bins
  - Manual override of servo position

### 🔒 10. Tamper Detection
- Detect if a waste item was placed in the wrong bin by adding a **color sensor** post-sorting
- Log mismatches and retrain the model with hard examples
