import cv2
import os

# load image (needs a face in it, obviously)
#No Face
image_path = "no_face.jpg"

#Image with face in it:
image_path = "person.webp"

if not os.path.exists(image_path):
    print(f"File not found: {image_path}")
    exit()

img = cv2.imread(image_path)

if img is None:
    print("Couldn't read the image.")
    exit()

print(f"Loaded: {image_path} | shape: {img.shape}")

# go grayscale — face detection works faster on single channel
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# --- load haar cascade classifiers ---
# these come built-in with OpenCV, no download needed
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# --- detect faces ---
# detectMultiScale: image, scaleFactor, minNeighbors
# scaleFactor — how much the image size shrinks each pass (1.1 = 10%)
# minNeighbors — higher = stricter detection, fewer false positives
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

print(f"Found {len(faces)} face(s).")

# draw rectangles around each face
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)  # green box

    # --- detect eyes inside each face region ---
    # only search within the face area for speed
    face_roi_gray = gray[y:y + h, x:x + w]
    face_roi_color = img[y:y + h, x:x + w]

    eyes = eye_cascade.detectMultiScale(face_roi_gray, scaleFactor=1.1, minNeighbors=3)

    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(face_roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)  # blue box

    # label the face count
    cv2.putText(img, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# save
cv2.imwrite("output_faces.jpg", img)
print(f"Saved: output_faces.jpg with {len(faces)} face(s) detected.")

# --- live webcam face detection (uncomment to try) ---

# cap = cv2.VideoCapture(0)  # 0 = default webcam
# print("Webcam started. Press 'q' to quit.")

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     faces_live = face_cascade.detectMultiScale(gray_frame, 1.1, 5)

#     for (x, y, w, h) in faces_live:
#         cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
#         cv2.putText(frame, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

#     cv2.imshow("Live Face Detection", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()

print("Done.")
