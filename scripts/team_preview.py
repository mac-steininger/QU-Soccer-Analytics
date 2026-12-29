"""QU vs Fairfield, v0.4.0 preview. Run from the project's scripts folder via uv."""
from pathlib import Path
import json
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["Light", "Dark", "Purple", "Teal", "Unknown"]
DEFAULT = ["QU", "FAIR", "REF", "QU_GK", "UNKNOWN"]

def jersey(person):
    # Ignore most of the head, shorts, and turf beside the player.
    h,w = person.shape[:2]
    if h < 24 or w < 7 or w > .95*h:
        return "Unknown"
    patch = person[int(.19*h):int(.48*h), int(.22*w):int(.78*w)]
    b,g,r = patch.astype(float).transpose(2,0,1)
    purple = ((b-g>27)&(r-g>6)&(b>92)).mean()
    teal = ((b-r>34)&(g-r>14)&(b>130)).mean()
    light = ((np.minimum(np.minimum(r,g),b)>160)&(abs(r-b)<45)).mean()
    dark = ((np.maximum(np.maximum(r,g),b)<110)&(g-r<10)).mean()
    if purple>.14 and teal>.14: return "Unknown"
    if purple>.14: return "Purple"
    if teal>.14: return "Teal"
    if light>.28 and light>dark*1.35: return "Light"
    if dark>.23 and dark>light*1.15: return "Dark"
    return "Unknown"

def main():
    import cv2
    from ultralytics import YOLO
    out = ROOT / "outputs"
    clip = out / "test_clip_001.mp4"
    weights = ROOT / "yolo26s.pt"
    if not weights.exists(): weights = ROOT / "models/yolo26s.pt"
    for path in (clip, weights):
        if not path.is_file(): raise SystemExit(f"Missing {path}")
    model = YOLO(str(weights))
    video = cv2.VideoCapture(str(clip))
    if not video.isOpened(): raise SystemExit("Cannot read the test clip.")
    samples = {k:[] for k in GROUPS}
    for sec in [1,4,7,10,13,16,19,22,25,28]:
        video.set(cv2.CAP_PROP_POS_MSEC, sec*1000)
        ok, frame = video.read()
        if not ok: raise SystemExit(f"Cannot read second {sec}")
        result = model.predict(frame,classes=[0],conf=.25,imgsz=1280,device="mps",verbose=False)[0]
        for x,y,X,Y in result.boxes.xyxy.cpu().numpy().astype(int):
            crop = frame[max(y,0):Y,max(x,0):X]
            if crop.size: samples[jersey(crop)].append((sec,crop.copy()))
        print(f"Sampled {sec}s")
    video.release()
    sheet = np.full((910,1220,3),32,np.uint8)
    def label(s,x,y):
        cv2.putText(sheet,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.6,(245,245,245),1,cv2.LINE_AA)
    label("QU vs Fairfield   /   Jersey review   /   Counts include repeated appearances",20,32)
    for i,key in enumerate(GROUPS):
        top=50+i*170
        items=samples[key]
        label(key,20,top+45)
        label(DEFAULT[i],20,top+75)
        label(f"{len(items)} crops",20,top+105)
        for j,index in enumerate(np.linspace(0,len(items)-1,min(10,len(items)),dtype=int)):
            sec,crop=items[index]
            h,w=crop.shape[:2]
            scale=min(94/w,124/h)
            small=cv2.resize(crop,(max(1,int(w*scale)),max(1,int(h*scale))))
            h,w=small.shape[:2]
            x=160+104*j
            sheet[top:top+h,x:x+w]=small
            label(f"{sec}s",x,top+148)
    preview=out/"jersey_review_001.jpg"
    if not cv2.imwrite(str(preview),sheet): raise SystemExit("Preview save failed")
    print(preview)
    subprocess.run(["open",str(preview)],check=False)
    print("Review each row. For mixed groups use UNKNOWN. Type STOP to cancel.")
    mapping={}
    for key,default in zip(GROUPS,DEFAULT):
        choice=default if samples[key] else "UNKNOWN"
        if key!="Unknown" and samples[key]:
            while True:
                choice=input(f"{key} [Return = {default}] or QU, FAIR, REF, QU_GK, UNKNOWN: ").strip().upper() or default
                if choice=="STOP": return
                if choice in DEFAULT: break
        mapping[key]=choice
    print(mapping)
    if input("Type SAVE to write the mapping for this clip: ").strip().upper()=="SAVE":
        target=out/"team_map_001.json"
        target.write_text(json.dumps(mapping,indent=2))
        print("Saved",target)

if __name__=="__main__": main()
