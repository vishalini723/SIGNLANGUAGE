import cv2
import numpy as np
import mediapipe as mp
import os
import pandas as pd
from tensorflow.keras.models import load_model

# =========================
# ABSOLUTE PATHS (Windows)
# =========================
VIDEO_DIR_ORIGINAL = r"F:\sign\test_videos\original"
VIDEO_DIR_AUGMENTED = r"F:\sign\test_videos\augmented"
OLD_MODEL_PATH = r"F:\sign\models\old_cnn_model.h5"
NEW_MODEL_PATH = r"F:\sign\models\cnn_lstm_model_augmented.h5"
LABELS_PATH = r"F:\sign\models\label_encoder_augmented.npy"
RESULT_CSV = r"F:\sign\results\video_predictions.csv"

# =========================
# LOAD MODELS & LABELS
# =========================
old_model = load_model(OLD_MODEL_PATH)
new_model = load_model(NEW_MODEL_PATH)
labels = np.load(LABELS_PATH, allow_pickle=True)

# =========================
# MEDIAPIPE SETUP
# =========================
mp_hands = mp.solutions.hands
hands_static = mp_hands.Hands(static_image_mode=True, max_num_hands=1)
hands_video = mp_hands.Hands(static_image_mode=False, max_num_hands=1)

# =========================
# FUNCTIONS
# =========================
def extract_single_frame_landmarks(video_path, max_frames=5):
    cap = cv2.VideoCapture(video_path)
    for _ in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands_static.process(rgb)
        if res.multi_hand_landmarks:
            lm = []
            for p in res.multi_hand_landmarks[0].landmark:
                lm.extend([p.x, p.y, p.z])
            cap.release()
            return np.array(lm).reshape(1, 63)
    cap.release()
    return None

def extract_video_landmarks(video_path, max_frames=30):
    cap = cv2.VideoCapture(video_path)
    sequence = []
    while len(sequence) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands_video.process(rgb)
        if res.multi_hand_landmarks:
            lm = []
            for p in res.multi_hand_landmarks[0].landmark:
                lm.extend([p.x, p.y, p.z])
            sequence.append(lm)
    cap.release()
    if len(sequence) == 0:
        return None
    # Pad sequence if less than max_frames
    while len(sequence) < max_frames:
        sequence.append(sequence[-1])
    return np.array(sequence).reshape(1, max_frames, 63)

# =========================
# PROCESS VIDEOS
# =========================
results = []

for video_dir in [VIDEO_DIR_ORIGINAL, VIDEO_DIR_AUGMENTED]:
    if not os.path.exists(video_dir):
        print(f"⚠️ Folder not found: {video_dir}")
        continue

    for video_file in os.listdir(video_dir):
        if not video_file.endswith((".mp4", ".avi", ".mov")):
            continue

        video_path = os.path.join(video_dir, video_file)
        true_label = video_file.split("_")[0]  # Assumes filenames like "hello_01.mp4"

        # Old Model (single frame)
        X_old = extract_single_frame_landmarks(video_path)
        if X_old is not None:
            old_idx = np.argmax(old_model.predict(X_old, verbose=0))
            old_label = labels[old_idx] if old_idx < len(labels) else "unknown"
            old_correct = int(old_label == true_label)
        else:
            old_label = "fail"
            old_correct = 0

        # New Model (video sequence)
        X_new = extract_video_landmarks(video_path)
        if X_new is not None:
            new_idx = np.argmax(new_model.predict(X_new, verbose=0))
            new_label = labels[new_idx] if new_idx < len(labels) else "unknown"
            new_correct = int(new_label == true_label)
        else:
            new_label = "fail"
            new_correct = 0

        results.append([
            video_file, true_label,
            old_label, new_label,
            old_correct, new_correct
        ])
        print(f"{video_file} → Old:{old_label}, New:{new_label}")

# =========================
# SAVE RESULTS CSV
# =========================
os.makedirs(os.path.dirname(RESULT_CSV), exist_ok=True)
df = pd.DataFrame(results, columns=[
    "Video", "True_Label",
    "Old_Pred", "New_Pred",
    "Old_Correct", "New_Correct"
])
df.to_csv(RESULT_CSV, index=False)
print(f"✅ CSV saved successfully at: {RESULT_CSV}")
