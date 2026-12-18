import cv2
import math
from pathlib import Path

# PROJECT SETTINGS

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

INPUT_VIDEO = PROJECT_FOLDER / "videos" / "game_001.mp4"
OUTPUT_VIDEO = PROJECT_FOLDER / "outputs" / "test_clip_001.mp4"

START_MINUTES = 16
START_SECONDS = 56
CLIP_DURATION = 30


# PROGRAM HEADER

print("=" * 50)
print("QUINNIPIAC WOMEN'S SOCCER")
print("AI Performance Analytics System")
print("Video Preparation")
print("=" * 50)


# LOCATE THE VIDEO

if not INPUT_VIDEO.is_file():
    raise FileNotFoundError(f"Video not found: {INPUT_VIDEO}")

OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

video = cv2.VideoCapture(str(INPUT_VIDEO))

if not video.isOpened():
    raise RuntimeError("Unable to open game footage.")


# READ VIDEO INFORMATION

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

if not math.isfinite(fps) or fps <= 0 or total_frames <= 0:
    video.release()
    raise RuntimeError("Unable to read video timing information.")

duration = total_frames / fps

print()
print("GAME FOOTAGE INFORMATION")
print("-----------------------------")
print("File:", INPUT_VIDEO.name)
print("Resolution:", width, "x", height)
print("Frames per second:", round(fps, 3))
print("Total frames:", f"{total_frames:,}")
print("Estimated minutes:", round(duration / 60, 2))


# CALCULATE THE TESTING SEQUENCE

start_time = START_MINUTES * 60 + START_SECONDS
start_frame = round(start_time * fps)
frames_to_extract = round(CLIP_DURATION * fps)

if start_frame + frames_to_extract > total_frames:
    video.release()
    raise ValueError("The selected clip exceeds the video duration.")

print()
print("PREPARING TEST CLIP")
print("-----------------------------")
print("Starting second:", start_time)
print("Starting frame:", start_frame)
print("Frames to extract:", frames_to_extract)


# CREATE OUTPUT VIDEO

if not video.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
    video.release()
    raise RuntimeError("Unable to seek to the selected frame.")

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


# EXTRACT VIDEO FRAMES

frames_written = 0

try:
    for frame_number in range(frames_to_extract):

        success, frame = video.read()

        if not success:
            break

        writer.write(frame)
        frames_written += 1

        if frames_written % 100 == 0:
            progress = frames_written / frames_to_extract * 100
            print(f"Progress: {progress:.1f}%")

finally:
    video.release()
    writer.release()


# VERIFY THE RESULT

if frames_written != frames_to_extract:
    raise RuntimeError("Video ended before extraction completed.")

print()
print("VIDEO EXTRACTION COMPLETE")
print("-----------------------------")
print("Progress: 100%")
print("Frames extracted:", frames_written)
print("Clip duration:", round(frames_written / fps, 2), "seconds")
print("Saved to:", OUTPUT_VIDEO)
print("=" * 50)