import face_recognition
import os
import pickle

KNOWN_FACES_DIR = "photos"
MODEL_PATH = "face_encodings.pkl"

known_encodings = []
known_names = []

# Encode known faces
for person_name in os.listdir(KNOWN_FACES_DIR):
    person_folder = os.path.join(KNOWN_FACES_DIR, person_name)
    
    for filename in os.listdir(person_folder):
        image_path = os.path.join(person_folder, filename)
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)
        
        if len(encodings) > 0:
            known_encodings.append(encodings[0])
            known_names.append(person_name)

# Save face encodings
with open(MODEL_PATH, "wb") as f:
    pickle.dump((known_encodings, known_names), f)

print("Face Training Complete! Model saved as face_encodings.pkl")
