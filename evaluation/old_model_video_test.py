# import cv2
# import numpy as np
# import mediapipe as mp
# from tensorflow.keras.models import load_model
# import os

# # Load the trained old CNN model
# model = load_model("../models/old_cnn_model.h5")

# # Initialize MediaPipe
# mp_hands = mp.solutions.hands
# hands = mp_hands.Hands(static_image_mode=True)

# # Folder containing test videos
# VIDEO_FOLDER = "../test_videos"

# # Function to extract first valid frame landmarks
# def extract_first_valid_frame(video_path, max_frames=5):
#     cap = cv2.VideoCapture(video_path)
#     for _ in range(max_frames):
#         ret, frame = cap.read()
#         if not ret:
#             break

#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         result = hands.process(rgb)

#         if result.multi_hand_landmarks:
#             landmarks = []
#             for lm in result.multi_hand_landmarks[0].landmark:
#                 landmarks.extend([lm.x, lm.y, lm.z])
#             cap.release()
#             return np.array(landmarks).reshape(1, 63)
#     cap.release()
#     return None

# # Loop through all videos in the folder
# for video_file in os.listdir(VIDEO_FOLDER):
#     if video_file.endswith((".mp4", ".avi", ".mov")):
#         video_path = os.path.join(VIDEO_FOLDER, video_file)
#         X = extract_first_valid_frame(video_path)

#         if X is not None:
#             pred = model.predict(X)
#             predicted_class = np.argmax(pred)
#             print(f"Video: {video_file} → Old Model Prediction: {predicted_class}")
#         else:
#             print(f"Video: {video_file} → No hand detected")



import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import os
import pandas as pd

# -------------------------------
# Settings
# -------------------------------
VIDEO_FOLDER = "../test_videos/original"
MODEL_PATH = "../models/old_cnn_model.h5"

# Load the trained Old CNN model
model_old = load_model(MODEL_PATH)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

# Lists to store results
video_names = []
true_labels_videos = []  # Fill manually with actual labels if available
old_pred_videos = []

# -------------------------------
# Function to extract first valid hand frame
# -------------------------------
def extract_first_valid_frame(video_path, max_frames=5):
    cap = cv2.VideoCapture(video_path)
    for _ in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            landmarks = []
            for lm in result.multi_hand_landmarks[0].landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            cap.release()
            return np.array(landmarks).reshape(1, 63)
    cap.release()
    return None

# -------------------------------
# Loop through videos
# -------------------------------
for video_file in os.listdir(VIDEO_FOLDER):
    if video_file.endswith((".mp4", ".avi", ".mov")):
        video_path = os.path.join(VIDEO_FOLDER, video_file)
        video_names.append(video_file)
        # Set true label manually or extract from filename
        true_labels_videos.append(video_file.replace(".mp4", ""))

        X = extract_first_valid_frame(video_path)
        if X is not None:
            pred = model_old.predict(X)
            predicted_class = np.argmax(pred)
            old_pred_videos.append(predicted_class)  # Map to label later if needed
            print(f"Video: {video_file} → Old Model Prediction: {predicted_class}")
        else:
            old_pred_videos.append("fail")
            print(f"Video: {video_file} → No hand detected")

# -------------------------------
# Save predictions to CSV
# -------------------------------
os.makedirs("../results", exist_ok=True)
df_old_video = pd.DataFrame({
    "Video": video_names,
    "True": true_labels_videos,
    "Old_Pred": old_pred_videos
})
df_old_video.to_csv("../results/old_video_predictions.csv", index=False)
print("Old Model video predictions saved to ../results/old_video_predictions.csv")
