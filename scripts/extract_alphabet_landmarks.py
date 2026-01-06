import cv2
import mediapipe as mp
import numpy as np
import os

DATASET_PATH = "../dataset/alphabets"
SAVE_PATH = "../processed/alphabet_landmarks.npy"

print("Dataset folders:", os.listdir(DATASET_PATH))

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

data = []
labels = []

for letter in os.listdir(DATASET_PATH):
    letter_path = os.path.join(DATASET_PATH, letter)

    if not os.path.isdir(letter_path):
        continue

    for img_name in os.listdir(letter_path):

        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        img_path = os.path.join(letter_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(img_rgb)

        if result.multi_hand_landmarks:
            landmarks = []
            for lm in result.multi_hand_landmarks[0].landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            data.append(landmarks)
            labels.append(letter)

data = np.array(data)
labels = np.array(labels)

os.makedirs("../processed", exist_ok=True)
np.save(SAVE_PATH, {"X": data, "y": labels})

print("Alphabet landmarks saved:", data.shape)
