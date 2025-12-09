import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os
import random

MODEL_PATH = "saved_models/ai_image_detector_cnn.h5"
IMG_SIZE = (64, 64)


# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

class_indices = {'FAKE': 0, 'REAL': 1}
index_to_class = {v: k for k, v in class_indices.items()}

SAMPLE_DIR = "/Users/sowmyaalamuri/Desktop/Projects/sample_images"

def pick_random_images(folder, count=5):
    files = [f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if len(files) < count:
        count = len(files)
    return [os.path.join(folder, f) for f in random.sample(files, count)]

def predict(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)[0][0]
    predicted_class = "REAL" if pred >= 0.5 else "FAKE"
    return predicted_class, pred

if __name__ == "__main__":
    print("\n🔹 Predicting multiple random images...\n")

    random_images = pick_random_images(SAMPLE_DIR, count=5)

    for img_path in random_images:
        label, score = predict(img_path)
        print(f"Image: {os.path.basename(img_path)}")
        print(f"Prediction score: {score:.4f}")
        print(f"Predicted label: {label}")
        if label == "FAKE":
            print("👉 AI-GENERATED IMAGE\n")
        else:
            print("👉 REAL IMAGE\n")
