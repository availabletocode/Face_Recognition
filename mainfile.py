import cv2
import face_recognition
import pickle
import requests

# Load trained face encodings
with open("face_encodings.pkl", "rb") as f:
    known_encodings, known_names = pickle.load(f)

# ESP32 IP address (update this after uploading ESP32 code)
ESP32_URL = "http://192.168.137.133/"  # <-- Change this!

# Start video capture
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture image")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for face_encoding, (top, right, bottom, left) in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
        name = "Unknown"

        if True in matches:
            matched_index = matches.index(True)
            name = known_names[matched_index]

            # Send signal to ESP32 to unlock door
            try:
                response = requests.get(ESP32_URL, timeout=1)
                print(f"[INFO] Door unlock triggered for {name}")
            except Exception as e:
                print(f"[ERROR] Could not send signal to ESP32: {e}")

        # Draw box and name
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
