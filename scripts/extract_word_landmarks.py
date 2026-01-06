import cv2
import mediapipe as mp
import numpy as np
import os

DATASET_PATH = "../dataset/words"
SAVE_PATH = "../processed/word_landmarks.npy"
MAX_FRAMES = 30   # fixed for LSTM

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)

sequences = []
labels = []

for word in os.listdir(DATASET_PATH):
    word_path = os.path.join(DATASET_PATH, word)

    for sample in os.listdir(word_path):
        sample_path = os.path.join(word_path, sample)
        sequence = []

        for img_name in sorted(os.listdir(sample_path))[:MAX_FRAMES]:
            img_path = os.path.join(sample_path, img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = hands.process(img_rgb)

            if result.multi_hand_landmarks:
                landmarks = []
                for lm in result.multi_hand_landmarks[0].landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])
                sequence.append(landmarks)

        if len(sequence) == MAX_FRAMES:
            sequences.append(sequence)
            labels.append(word)

sequences = np.array(sequences)
labels = np.array(labels)

os.makedirs("../processed", exist_ok=True)
np.save(SAVE_PATH, {"X": sequences, "y": labels})

print("Word gesture sequences saved:", sequences.shape)
