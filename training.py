import os
import cv2
import numpy as np
from PIL import Image

PATH = "dataset"
if not os.path.exists(PATH) or not os.listdir(PATH):
    raise FileNotFoundError("No samples in dataset/. Run dataset.py first.")

# Use LBPH face recognizer (opencv-contrib)
recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def getImagesAndLabels(path):
    imagePaths = [
        os.path.join(path, f)
        for f in os.listdir(path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    faceSamples = []
    ids = []

    for imagePath in imagePaths:
        # Convert to grayscale
        PIL_img = Image.open(imagePath).convert("L")
        img_numpy = np.array(PIL_img, "uint8")

        # Extract ID from filename pattern User.<id>.<count>.jpg
        id = int(os.path.split(imagePath)[-1].split(".")[1])

        faces = detector.detectMultiScale(img_numpy)
        for x, y, w, h in faces:
            faceSamples.append(img_numpy[y : y + h, x : x + w])
            ids.append(id)

    return faceSamples, ids


print("\n [INFO] Training faces. Please wait ...")
faces, ids = getImagesAndLabels(PATH)
recognizer.train(faces, np.array(ids))

# Save trained model
if not os.path.exists("trainer"):
    os.makedirs("trainer")

recognizer.write("trainer/trainer.yml")

print(f"\n [INFO] {len(np.unique(ids))} faces trained. Model saved as trainer.yml")
