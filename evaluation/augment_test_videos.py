import cv2
import os

# --------------------------------------------------
# Resolve paths correctly (IMPORTANT FIX)
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_DIR = os.path.join(BASE_DIR, "..", "test_videos", "original")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "test_videos", "augmented")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# Check input directory
# --------------------------------------------------
if not os.path.exists(INPUT_DIR):
    print(f"ERROR: Input directory not found -> {INPUT_DIR}")
    exit()

# --------------------------------------------------
# Video augmentation: Horizontal Flip
# --------------------------------------------------
for video_file in os.listdir(INPUT_DIR):
    if video_file.lower().endswith(".mp4"):
        input_path = os.path.join(INPUT_DIR, video_file)

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            print(f"Could not open video: {video_file}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_file = video_file.replace(".mp4", "_flip.mp4")
        output_path = os.path.join(OUTPUT_DIR, output_file)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            flipped_frame = cv2.flip(frame, 1)
            out.write(flipped_frame)

        cap.release()
        out.release()

        print(f"Created augmented video: {output_file}")

print("✅ Video augmentation completed successfully")
