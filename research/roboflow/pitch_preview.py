"""R1.2 | Local landmark review. Run from the QU-Soccer-Analytics root."""
from pathlib import Path
import csv
import cv2
import numpy as np
from ultralytics import YOLO

clip = Path("outputs/test_clip_001.mp4")
weights = Path("models/roboflow/football-pitch-detection.pt")
out = Path("outputs/research/pitch_preview")
for path in (clip, weights):
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Check the download and project folder.")
out.mkdir(parents=True, exist_ok=True)
model = YOLO(str(weights))
print("Model type:", model.task)
if model.task != "pose":
    raise SystemExit("Expected the pitch keypoint model. Check the model filename.")
cap = cv2.VideoCapture(str(clip))
tiles = []
try:
    with (out/"timings.csv").open("w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["second","points_at_0.5","pre_ms","inference_ms","post_ms"])
        for sec in (1,4,7,10,13,16,19,22,25,28):
            cap.set(cv2.CAP_PROP_POS_MSEC,sec*1000)
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f"Could not read clip at {sec}s.")
            result = model.predict(frame, device="mps", verbose=False)[0]
            key = result.keypoints
            count = 0
            if key is not None and len(key):
                if key.conf is None:
                    raise SystemExit("Missing landmark confidence scores.")
                # Use the highest scoring pitch instance.
                best = int(result.boxes.conf.argmax().item())
                for i,(x,y,p) in enumerate(key.data[best].cpu().numpy(),1):
                    if p < 0.5 or (x==0 and y==0):
                        continue
                    count += 1
                    pt = int(x),int(y)
                    cv2.circle(frame,pt,9,(0,0,0),-1)
                    cv2.circle(frame,pt,6,(0,240,255),-1)
                    for color,width in [((0,0,0),5),((0,240,255),2)]:
                        cv2.putText(frame,str(i),(pt[0]+10,pt[1]-6),0,.8,color,width)
            rows.writerow([sec,count]+[round(result.speed[k],2) for k in ("preprocess","inference","postprocess")])
            title = f"{sec}s   |   {count} landmarks"
            print(title)
            cv2.putText(frame,title,(22,46),0,1,(255,255,255),2)
            if not cv2.imwrite(str(out/f"frame_{sec:02}.jpg"),frame):
                raise SystemExit("Could not save preview.")
            tiles.append(cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA))
finally:
    cap.release()
sheet = np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,10,2)])
if not cv2.imwrite(str(out/"review.jpg"),sheet):
    raise SystemExit("Could not save review sheet.")
print("Saved review and timings in",out)
