import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

# ===== PATH (UPDATED) =====
train_dir = "D:/cancer_detect_p/cancer_dataset/train"
test_dir  = "D:/cancer_detect_p/cancer_dataset/test"

# ===== CHECK PATH =====
print("Train path exists:", os.path.exists(train_dir))
print("Test path exists:", os.path.exists(test_dir))

if not os.path.exists(train_dir) or not os.path.exists(test_dir):
    print("❌ Dataset path is wrong. Fix it before training.")
    exit()

# ===== IMAGE SETTINGS =====
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# ===== DATA GENERATOR =====
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# ===== MODEL =====
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

# ===== COMPILE =====
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ===== TRAIN =====
print("\n🚀 Training started...\n")

history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=5
)

# ===== SAVE MODEL =====
model.save("cancer_model.h5")

print("\n✅ Model saved as cancer_model.h5")

# ===== FINAL RESULT =====
print("\n📊 Final Accuracy:", history.history['accuracy'][-1])
print("📊 Validation Accuracy:", history.history['val_accuracy'][-1])