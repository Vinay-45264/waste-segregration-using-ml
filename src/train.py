import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np

# print("🎮 GPU Status:")
# gpus = tf.config.list_physical_devices('GPU')
# if gpus:
#     print(f"   ✅ GPU Available: {gpus[0].name}")
# else:
#     print("   ⚠️  No GPU detected!")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
DATASET_PATH = 'dataset'

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

print("\n📥 Loading dataset...")
train_generator = train_datagen.flow_from_directory(
    f'{DATASET_PATH}/train',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    f'{DATASET_PATH}/val',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

num_classes = len(train_generator.class_indices)
class_names = list(train_generator.class_indices.keys())

print(f"\n📊 Dataset Summary:")
print(f"   Classes: {class_names}")
print(f"   Number of classes: {num_classes}")
print(f"   Training images: {train_generator.samples}")
print(f"   Validation images: {val_generator.samples}")
print(f"   Class mapping: {train_generator.class_indices}")

print("\n🏗️  Building model...")
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
x = BatchNormalization()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(f"\n📋 Model Parameters:")
print(f"   Total parameters: {model.count_params():,}")
trainable_count = sum([tf.size(w).numpy() for w in model.trainable_weights])
print(f"   Trainable parameters: {trainable_count:,}")

callbacks = [
    ModelCheckpoint(
        'waste_classifier_best.keras',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

print("\n" + "="*60)
print("🚀 PHASE 1: Training with frozen base model")
print("="*60)

history_phase1 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=15,
    callbacks=callbacks,
    verbose=1
)

print(f"\n📊 Phase 1 Complete!")
print(f"   Best validation accuracy: {max(history_phase1.history['val_accuracy']):.4f}")

print("\n" + "="*60)
print("🔧 PHASE 2: Fine-tuning (unfreezing top layers)")
print("="*60)

base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

print(f"   Unfrozen layers: {sum([1 for layer in base_model.layers if layer.trainable])}")

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_phase2 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    initial_epoch=len(history_phase1.history['loss']),
    callbacks=callbacks,
    verbose=1
)

history = {
    key: history_phase1.history[key] + history_phase2.history[key]
    for key in history_phase1.history.keys()
}

model.save('waste_classifier_final.keras')

print("\n" + "="*60)
print("✅ TRAINING COMPLETE!")
print("="*60)

best_val_acc = max(history['val_accuracy'])
final_train_acc = history['accuracy'][-1]
final_val_acc = history['val_accuracy'][-1]

print(f"\n📈 Final Results:")
print(f"   Best validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
print(f"   Final training accuracy: {final_train_acc:.4f} ({final_train_acc*100:.2f}%)")
print(f"   Final validation accuracy: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)")

gap = final_train_acc - final_val_acc
if gap > 0.15:
    print(f"\n⚠️  Warning: Overfitting detected (gap: {gap:.4f})")
    print("   Consider: More data, stronger augmentation, or higher dropout")
else:
    print(f"\n✅ Good generalization (train-val gap: {gap:.4f})")

print("\n📊 Generating training plots...")
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(history['accuracy'], label='Training Accuracy', linewidth=2)
axes[0].plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
axes[0].axhline(y=best_val_acc, color='g', linestyle='--', alpha=0.5, label=f'Best Val: {best_val_acc:.4f}')
axes[0].set_title('Model Accuracy Over Time', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Accuracy', fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

axes[1].plot(history['loss'], label='Training Loss', linewidth=2)
axes[1].plot(history['val_loss'], label='Validation Loss', linewidth=2)
axes[1].set_title('Model Loss Over Time', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Loss', fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Training plot saved as 'training_history.png'")

print(f"\n📁 Model Files Created:")
print(f"   ✅ waste_classifier_best.keras (best model during training)")
print(f"   ✅ waste_classifier_final.keras (final model)")
print(f"   ✅ training_history.png (accuracy/loss plots)")

print("\n💡 Next step: Run the download cell to get your trained models!")