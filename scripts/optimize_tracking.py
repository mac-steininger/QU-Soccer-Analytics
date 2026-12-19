import cv2
import torch
import time

from pathlib import Path
from ultralytics import YOLO
from collections import Counter

# ==========================================
# PROJECT SETTINGS
# ==========================================

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

INPUT_VIDEO = PROJECT_FOLDER / "outputs" / "test_clip_001.mp4"

OUTPUT_VIDEO = (
    PROJECT_FOLDER / "outputs" / "player_tracking_002.mp4"
)

MODEL_NAME = "yolo26s.pt"

CONFIDENCE = 0.10
IMAGE_SIZE = 1280


# ==========================================
# SYSTEM INFORMATION
# ==========================================

print("=" * 55)
print("QUINNIPIAC WOMEN'S SOCCER")
print("AI Performance Analytics System")
print("Player Tracking Optimization - Version 0.3.1")
print("=" * 55)

device = "mps" if torch.backends.mps.is_available() else "cpu"

print()
print("Processing device:", device)
print("AI model:", MODEL_NAME)
print("Confidence threshold:", CONFIDENCE)
print("Image size:", IMAGE_SIZE)


# ==========================================
# LOAD ARTIFICIAL INTELLIGENCE MODEL
# ==========================================

print()
print("Loading YOLO model...")

model = YOLO(MODEL_NAME)

print("AI model loaded successfully.")


# ==========================================
# LOAD GAME FOOTAGE
# ==========================================

video = cv2.VideoCapture(str(INPUT_VIDEO))

if not video.isOpened():
    raise RuntimeError(f"Unable to open: {INPUT_VIDEO}")

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0 or total_frames <= 0:
    video.release()
    raise RuntimeError("Invalid video information.")

print()
print("Resolution:", width, "x", height)
print("Total frames:", total_frames)
print("Video FPS:", fps)


# ==========================================
# CREATE OUTPUT VIDEO
# ==========================================

codec = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    codec,
    fps,
    (width, height)
)

if not writer.isOpened():
    video.release()
    raise RuntimeError("Unable to create output video.")


# ==========================================
# BEGIN AI DETECTION
# ==========================================

print()
print("Starting player detection...")
print()

start_time = time.perf_counter()

frame_count = 0
total_detections = 0
maximum_detections = 0
unique_track_ids = set()
track_duration = Counter()

try:
    while True:

        success, frame = video.read()

        if not success:
            break

        # Run YOLO on the current frame

        results = model.track(
            source=frame,
            device=device,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            classes=[0],
            tracker="botsort.yaml",
            persist=True,
            verbose=False
        )

        boxes = results[0].boxes

        people_detected = len(boxes)

        total_detections += people_detected

        maximum_detections = max(
            maximum_detections,
            people_detected
        )

        # Draw detection boxes

        for box in boxes.cpu():
            
            if box.id is None:
                continue

            track_id = int(box.id.item())
            unique_track_ids.add(track_id)
            track_duration[track_id] += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            confidence = float(box.conf[0])

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"ID {track_id}"

            cv2.putText(
                frame,
                label,
                (x1, max(15, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )

        # Display detection statistics

        cv2.putText(
            frame,
            f"People detected: {people_detected}",
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        writer.write(frame)

        frame_count += 1

        # Display progress in Terminal

        if frame_count % 30 == 0:

            elapsed = time.perf_counter() - start_time

            processing_fps = frame_count / elapsed

            progress = frame_count / total_frames * 100

            print(
                f"Progress: {progress:.1f}% | "
                f"Frame: {frame_count} | "
                f"People: {people_detected} | "
                f"Speed: {processing_fps:.2f} FPS"
            )

finally:
    video.release()
    writer.release()


# ==========================================
# FINAL PERFORMANCE REPORT
# ==========================================

elapsed_time = time.perf_counter() - start_time

if frame_count != total_frames:
    raise RuntimeError(
        f"Processed {frame_count} of {total_frames} frames."
    )

average_detections = total_detections / frame_count

average_fps = frame_count / elapsed_time

print()
print("=" * 55)
print("AI DETECTION COMPLETE")
print("=" * 55)

print("Frames analyzed:", frame_count)
print("Processing time:", round(elapsed_time, 2), "seconds")
print("Processing speed:", round(average_fps, 2), "FPS")
print("Average people detected:", round(average_detections, 2))
print("Maximum people detected:", maximum_detections)
print("Unique tracking IDs:", len(unique_track_ids))
print()
print("TRACKING STABILITY REPORT")
print("-" * 45)

durations = list(track_duration.values())

if durations:

    average_duration = sum(durations) / len(durations) / fps

    longest_duration = max(durations) / fps

    short_tracks = sum(
        1 for frames in durations if frames < fps
    )

    stable_tracks = sum(
        1 for frames in durations if frames >= fps * 5
    )

    long_tracks = sum(
        1 for frames in durations if frames >= fps * 10
    )

    short_percentage = short_tracks / len(durations) * 100

    print("Average visible time:", round(average_duration, 2), "sec")

    print("Longest visible time:", round(longest_duration, 2), "sec")

    print("IDs visible under 1 second:", short_tracks)

    print("IDs visible at least 5 seconds:", stable_tracks)

    print("IDs visible at least 10 seconds:", long_tracks)

    print("Short ID percentage:", round(short_percentage, 2), "%")

    print()
    print("TOP 10 LONGEST VISIBLE TRACKS")
    print("-" * 45)

    for track_id, frames in track_duration.most_common(10):

        seconds_visible = frames / fps

        print(
            f"ID {track_id}: "
            f"{frames} frames | "
            f"{seconds_visible:.2f} seconds"
        )

print()
print("Output saved to:", OUTPUT_VIDEO)
print("=" * 55)