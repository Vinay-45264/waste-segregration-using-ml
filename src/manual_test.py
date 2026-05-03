# import cv2
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras.models import load_model

# model = load_model('../models/waste_classifier.h5')
# labels = ['Organic', 'Paper', 'Plastic']


# cap = cv2.VideoCapture(0)

# print("--- Manual Waste Classifier ---")
# print("Instructions:")
# print("1. Hold the object in front of the camera.")
# print("2. Press 's' to Capture and Classify.")
# print("3. Press 'q' to Quit.")

# while True:
#     ret, frame = cap.read()
#     if not ret: break

#     cv2.imshow('Manual Capture (Press S to Classify)', frame)

#     key = cv2.waitKey(1) & 0xFF

#     if key == ord('s'):
#         print("\n📸 Capturing image...")
        
#         img = cv2.resize(frame, (224, 224))
#         img = img / 255.0
#         img = np.expand_dims(img, axis=0)

#         predictions = model.predict(img, verbose=0)
#         class_idx = np.argmax(predictions)
#         confidence = np.max(predictions) * 100
        
#         result = labels[class_idx]
#         print(f"RESULT: {result}")
#         print(f"CONFIDENCE: {confidence:.2f}%")
#         print("-------------------------------")

#     elif key == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

# 1. Configuration
MODEL_PATH = '../models/waste_classifier_best.keras'
TEST_DIR = '../dataset/val'  # You can also use a separate 'test' folder
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# 2. Load the Model
print("🔄 Loading the brain... Please wait.")
model = load_model(MODEL_PATH)

# 3. Prepare the Test Data (Only Normalization, NO Augmentation here!)
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False  # Keep this False so labels match predictions!
)

# 4. Run the Final Evaluation
print("\n📊 Evaluating on the test set...")
loss, accuracy = model.evaluate(test_generator)
print(f'\n✅ Final Test Accuracy: {accuracy * 100:.2f}%')

# 5. Detailed Predictions
# Get the predicted probabilities
Y_pred = model.predict(test_generator)
# Convert probabilities to class indices (0, 1, 2)
y_pred = np.argmax(Y_pred, axis=1)

# 6. Confusion Matrix
cm = confusion_matrix(test_generator.classes, y_pred)
labels = list(test_generator.class_indices.keys())

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title('Vinnu\'s Waste Classifier - Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.show()

# 7. Classification Report (Precision, Recall, F1-Score)
print("\n📝 Detailed Classification Report:")
print(classification_report(test_generator.classes, y_pred, target_size_names=labels))