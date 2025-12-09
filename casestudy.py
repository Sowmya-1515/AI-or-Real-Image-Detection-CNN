import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import os
import numpy as np

BASE_DIR = "/Users/sowmyaalamuri/Desktop/Projects/archive (2)"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "test")
IMG_SIZE = (64, 64)
BATCH_SIZE = 64

# --------- 1. Data generators (lighter augmentation for speed) ---------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=5,
    width_shift_range=0.05,
    height_shift_range=0.05,
    zoom_range=0.05,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

print("Class indices:", train_gen.class_indices)

model = models.Sequential([
    layers.Input(shape=(64, 64, 3)),

    layers.Conv2D(16, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()



steps_per_epoch = 250   
validation_steps = 50

EPOCHS = 10  


steps_per_epoch = 250       
validation_steps = 50

history = model.fit(
    train_gen,
    epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_gen,
    validation_steps=validation_steps
)


# --------- 4. Save training history ---------
np.save("training_history.npy", history.history, allow_pickle=True)
print("Training history saved to training_history.npy")

# --------- 5. Save model ---------
os.makedirs("saved_models", exist_ok=True)
model.save("saved_models/ai_image_detector_cnn_fast.h5")
print("Model saved to saved_models/ai_image_detector_cnn_fast.h5")
