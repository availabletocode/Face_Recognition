import cv2
import face_recognition
import pickle
import requests
import time

# --- CONFIGURATIONS ---
ESP32_URL = "http://192.168.137.241/unlock"   # <-- Update this IP!
AUTHORIZED_NAMES = {"ananya","seema","mine"}               # <-- Set your allowed face names here
SKIP_FRAMES = 5                            # <-- Check every Nth frame
UNLOCK_COOLDOWN = 10                       # <-- Cooldown in seconds    q`w1`

# --- Load trained encodings ---
with open("face_encodings.pkl", "rb") as f:
    known_encodings, known_names = pickle.load(f)

# --- Initialize ---
cap = cv2.VideoCapture(0)
frame_count = 0
last_unlock_time = 0

print("[INFO] Starting face recognition... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to capture image.")
        break

    frame_count += 1

    # Process every SKIP_FRAMES frames
    if frame_count % SKIP_FRAMES != 0:
        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for face_encoding, (top, right, bottom, left) in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
        name = "Unknown"

        if True in matches:
            matched_index = matches.index(True)
            name = known_names[matched_index]

            if name in AUTHORIZED_NAMES:
                current_time = time.time()
                if current_time - last_unlock_time >= UNLOCK_COOLDOWN:
                    try:
                        response = requests.get(ESP32_URL, timeout=1)
                        print(f"[INFO] Door unlock triggered for {name}")
                        last_unlock_time = current_time
                    except Exception as e:
                        print(f"[ERROR] Could not send signal to ESP32: {e}")
                else:
                    print(f"[INFO] {name} recognized but cooldown active.")
            else:
                print(f"[WARNING] {name} is not authorized.")

        # Draw face box
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()