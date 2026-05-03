import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# 1. Setup Paths
DATASET_PATH = '../dataset'
MODEL_PATH = '../models/waste_classifier2.h5'

# 2. Setup your Augmentation (Same as before for consistency)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=180,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

# 3. Load the images (now including your banana waste)
train_generator = train_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, 'train'),
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, 'val'),
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# 4. LOAD THE EXISTING BRAIN
print(f"🔄 Loading {MODEL_PATH}...")
model = load_model(MODEL_PATH)

# 5. THE CRITICAL FIX: Re-compile
# We use a smaller learning rate (0.0001) to "fine-tune" rather than reset.
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

# 6. Train for exactly 2 more epochs
print("🚀 Starting incremental training for 2 epochs...")
model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=2 
)

# 7. Save the updated version
model.save('../models/waste_classifier_v3.h5')
print("✅ Done! Banana knowledge has been integrated into v3.")