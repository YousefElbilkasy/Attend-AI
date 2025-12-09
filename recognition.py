import os
from datetime import datetime
import cv2

# Load trained model and face detector
recognizer = cv2.face.LBPHFaceRecognizer_create()

MODEL_PATH = "trainer/trainer.yml"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Missing trainer model. Run training.py after collecting samples."
    )

recognizer.read(MODEL_PATH)
faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

font = cv2.FONT_HERSHEY_SIMPLEX

# IDs start at 1; index 0 is unused placeholder
names = ["None", "Youssef", "Abdelrahman", "Mohamed"]


# Append a timestamped attendance entry for a recognized name
def markAttendance(name):
    filename = "Attendance.csv"
    if not os.path.exists(filename):
        with open(filename, "w") as f:
            f.write("Name,Time\n")

    with open(filename, "r") as f:
        nameList = [line.split(",")[0] for line in f.readlines() if line.strip()]

    if name in nameList:
        return

    now = datetime.now().strftime("%H:%M:%S")
    with open(filename, "a") as f:
        f.write(f"{name},{now}\n")
    print(f"Recorded: {name}")


cam = cv2.VideoCapture(0)

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(gray, 1.2, 5)

    for x, y, w, h in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        id, confidence = recognizer.predict(gray[y : y + h, x : x + w])

        # Lower confidence = better match. Tighten threshold to reduce false positives.
        CONF_THRESHOLD = 100

        if confidence < CONF_THRESHOLD and 0 <= id < len(names):
            name = names[id]
            confidence_text = f"{round(100 - confidence)}%"
            markAttendance(name)
        else:
            name = "Unknown"
            confidence_text = f"{round(100 - confidence)}%"

        cv2.putText(img, str(name), (x + 5, y - 5), font, 1, (255, 255, 255), 2)
        cv2.putText(
            img, str(confidence_text), (x + 5, y + h - 5), font, 1, (255, 255, 0), 1
        )

    cv2.imshow("Smart Attendance", img)

    if cv2.waitKey(10) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()
