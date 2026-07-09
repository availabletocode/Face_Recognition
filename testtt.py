import os
import face_recognition
import pickle

known_faces_dir = r"photos"
known_encodings = []
known_names = []

for person_name in os.listdir(known_faces_dir):
    person_dir = os.path.join(known_faces_dir, person_name)

    if not os.path.isdir(person_dir):
        continue

    for filename in os.listdir(person_dir):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        image_path = os.path.join(person_dir, filename)
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)

        if encodings:
            known_encodings.append(encodings[0])
            known_names.append(person_name)
            print(f"[ENCODED] {filename} as {person_name}")
        else:
            print(f"[WARNING] No face found in {filename}")

# Save to a .pkl file
with open("face_encodings.pkl", "wb") as f:
    pickle.dump((known_encodings, known_names), f)

print("[SUCCESS] Encodings saved to face_encodings.pkl")