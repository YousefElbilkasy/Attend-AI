import os
import cv2

# Create dataset folder if missing
if not os.path.exists("dataset"):
    os.makedirs("dataset")

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("Cannot access webcam")

# Lightweight face detector for sample capture
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Enter a numeric ID for the current subject
face_id = input("\n Enter user id (1, 2, 3...): ")
if not face_id.isdigit() or int(face_id) <= 0:
    raise ValueError("User id must be a positive integer")

TARGET_SAMPLES = 30
print(f"\n [INFO] Look at the camera and wait ... (target {TARGET_SAMPLES} samples)")

count = 0
while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for x, y, w, h in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        count += 1
        # Save cropped face sample
        cv2.imwrite(
            f"dataset/User.{face_id}.{count}.jpg",
            gray[y : y + h, x : x + w],
        )
        cv2.imshow("Recording Data", img)

    # Stop after TARGET_SAMPLES images
    if count >= TARGET_SAMPLES:
        break

    k = cv2.waitKey(100) & 0xFF
    if k == 27:
        break

print("\n [INFO] Done. Cleaning up...")
cam.release()
cv2.destroyAllWindows()
