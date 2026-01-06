# import cv2
# import numpy as np
# import mediapipe as mp
# from tensorflow.keras.models import load_model
# import os

# # Load augmented model
# model = load_model("../models/cnn_lstm_model_augmented.h5")
# classes = np.load("../models/label_encoder_augmented.npy", allow_pickle=True)

# # MediaPipe
# mp_hands = mp.solutions.hands
# hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)

# # Folder containing videos
# VIDEO_FOLDER = "../test_videos"

# # Extract landmarks from video frames
# def extract_video_landmarks(video_path, max_frames=30):
#     cap = cv2.VideoCapture(video_path)
#     sequence = []

#     while len(sequence) < max_frames:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         result = hands.process(rgb)

#         if result.multi_hand_landmarks:
#             landmarks = []
#             for lm in result.multi_hand_landmarks[0].landmark:
#                 landmarks.extend([lm.x, lm.y, lm.z])
#             sequence.append(landmarks)

#     cap.release()

#     if len(sequence) == 0:
#         return None

#     # Pad sequence if less than max_frames
#     while len(sequence) < max_frames:
#         sequence.append(sequence[-1])

#     return np.array(sequence).reshape(1, max_frames, 63)

# # Loop through all videos
# for video_file in os.listdir(VIDEO_FOLDER):
#     if video_file.endswith((".mp4", ".avi", ".mov")):
#         video_path = os.path.join(VIDEO_FOLDER, video_file)
#         X = extract_video_landmarks(video_path)

#         if X is not None:
#             pred = model.predict(X)
#             predicted_word = classes[np.argmax(pred)]
#             print(f"Video: {video_file} → Predicted Word: {predicted_word}")
#         else:
#             print(f"Video: {video_file} → No hand detected")


# -------------------------------
# 4️⃣ New CNN+LSTM Video Predictions
# -------------------------------
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

import pandas as pd
import os
VIDEO_FOLDER = "../test_videos/original"
model_new = load_model("../models/cnn_lstm_model_augmented.h5")
classes = np.load("../models/label_encoder_augmented.npy", allow_pickle=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)

video_names = []
true_labels_videos = []  # Fill manually with actual labels if available
new_pred_videos = []

def extract_video_landmarks(video_path, max_frames=30):
    cap = cv2.VideoCapture(video_path)
    sequence = []

    while len(sequence) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            landmarks = []
            for lm in result.multi_hand_landmarks[0].landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            sequence.append(landmarks)

    cap.release()

    if len(sequence) == 0:
        return None

    while len(sequence) < max_frames:
        sequence.append(sequence[-1])

    return np.array(sequence).reshape(1, max_frames, 63)

for video_file in os.listdir(VIDEO_FOLDER):
    if video_file.endswith((".mp4", ".avi", ".mov")):
        video_path = os.path.join(VIDEO_FOLDER, video_file)
        video_names.append(video_file)
        # Set true label manually or extract from filename
        true_labels_videos.append(video_file.replace(".mp4", ""))

        X = extract_video_landmarks(video_path)
        if X is not None:
            pred = model_new.predict(X)
            predicted_word = classes[np.argmax(pred)]
            new_pred_videos.append(predicted_word)
        else:
            new_pred_videos.append("fail")

df_new_video = pd.DataFrame({
    "Video": video_names,
    "True": true_labels_videos,
    "New_Pred": new_pred_videos
})
df_new_video.to_csv("../results/new_video_predictions.csv", index=False)
print("New CNN+LSTM video predictions saved to ../results/new_video_predictions.csv")
