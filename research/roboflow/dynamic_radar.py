"""QU R1.3 | Fairfield test clip, frames 30–899. Run from project root."""
from pathlib import Path
import csv,json
import numpy as np
import cv2 as cv

root=Path('outputs/research')
out=root/'dynamic_radar'
navy=(40,25,9)
white=(245,247,240)
gold=(76,207,255)
teal=(196,226,80)
def label(img,s,p,size=.65,color=white):
    cv.putText(img,s,p,cv.FONT_HERSHEY_SIMPLEX,size,color,2,cv.LINE_AA)
def xy(x,y):
    return round(240+x*8),round(875+y*8)
def canvas():
    a=np.full((1540,1440,3),navy,np.uint8)
    for x in range(0,120,10):
        cv.rectangle(a,xy(x,0),xy(x+10,75),(72,86,24) if x%20 else (65,78,20),-1)
    cv.rectangle(a,xy(0,0),xy(120,75),white,2)
    cv.line(a,xy(60,0),xy(60,75),white,2)
    cv.circle(a,xy(60,37.5),80,white,2)
    cv.circle(a,xy(60,37.5),3,white,-1)
    for x,d in [(0,1),(120,-1)]:
        for depth,w in [(18,22),(6,10)]:
            cv.rectangle(a,xy(x,37.5-w),xy(x+d*depth,37.5+w),white,2)
        c=xy(x+d*12,37.5)
        cv.circle(a,c,3,white,-1)
        cv.ellipse(a,c,(80,80),0 if d==1 else 180,-53,53,white,2)
    label(a,'QU   /   FAIRFIELD     +     HOME RADAR     R1.3',(36,850),.78,gold)
    label(a,'INTERIOR',(36,1050),.6,teal)
    label(a,'EDGE  < 2 YD',(36,1100),.6,gold)
    label(a,'People include officials     /     Outside points hidden     /     120 x 75 yd provisional',(240,1517))
    return a
def calibration():
    maps=np.load(root/'camera_drift/from_frame_30.npy')
    if maps.shape!=(870,3,3) or not np.isfinite(maps).all(): raise ValueError('Rerun camera_drift.py')
    clicks=json.loads((root/'home_calibration/clicks.json').read_text())
    field=json.loads(Path('configs/QU_home_field.json').read_text())
    if (field['length'],field['width'])!=(120,75): raise ValueError('Expected home field geometry')
    ratios=[]
    for k,p in clicks.items():
        if not p or not k.startswith('16-'): continue
        x=field['landmarks'][k.split('-')[1]][0]
        if x<60:
            q=maps[450]@[*p,1]
            u=q[0]/q[2]
            ratios.append((x-u)/(60-u))
    scale=np.median(ratios)
    if not abs(scale)<.05: raise ValueError('Check 16s anchors')
    return maps,scale
def render(base,frame,n,points,H,scale):
    a=base.copy()
    a[:810]=cv.resize(frame,(1440,810))
    rows=[]
    shown=0
    for u,v in points:
        q=H@[u,v,1]
        if abs(q[2])<1e-9: continue
        x,y=q[:2]/q[2]
        x+=scale*max(0,60-x)
        margin=min(x,120-x,y,75-y)
        zone='outside' if margin<0 else 'edge' if margin<2 else 'inside'
        rows.append([n,n/30,u,v,x,y,zone])
        if margin<0: continue
        shown+=1
        color=gold if margin<2 else teal
        for p,r in [(xy(x,y),9),((round(.75*u),round(.75*v)),5)]:
            cv.circle(a,p,r+2,navy,-1,cv.LINE_AA)
            cv.circle(a,p,r,color,-1,cv.LINE_AA)
    label(a,f'Clip {n/30:05.2f}s    /    {shown} people shown',(920,850))
    return a,rows
def run():
    from ultralytics import YOLO
    import torch
    maps,scale=calibration()
    weights=next((p for p in map(Path,['yolo26s.pt','models/yolo26s.pt']) if p.exists()),None)
    if not weights: raise SystemExit('Missing yolo26s.pt')
    model=YOLO(str(weights))
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    cap=cv.VideoCapture('outputs/test_clip_001.mp4')
    if cap.get(cv.CAP_PROP_FRAME_COUNT)!=900 or abs(cap.get(cv.CAP_PROP_FPS)-30)>.01:
        raise SystemExit('Expected the 900-frame Fairfield test clip')
    cap.set(cv.CAP_PROP_POS_FRAMES,30)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'radar.mp4'
    writer=cv.VideoWriter(str(out/'temp.mp4'),cv.VideoWriter_fourcc(*'mp4v'),30,(1440,1540))
    if not writer.isOpened(): raise IOError('Video writer unavailable')
    base=canvas()
    try:
        with (out/'temp.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['frame','clip_seconds','foot_x_px','foot_y_px','x_yd','y_yd','zone'])
            for n,H in enumerate(maps,30):
                ok,frame=cap.read()
                if not ok or frame.shape[:2]!=(1080,1920): raise IOError(f'Check frame {n}')
                boxes=model.predict(frame,classes=[0],imgsz=1280,conf=.25,device=device,verbose=False)[0].boxes.xyxy.cpu().tolist()
                image,rows=render(base,frame,n,[((x+X)/2,Y) for x,y,X,Y in boxes],H,scale)
                writer.write(image)
                w.writerows(rows)
                if (n+1)%30==0: print(n-29,'of 870 frames',flush=True)
    finally:
        writer.release()
        cap.release()
    check=cv.VideoCapture(str(out/'temp.mp4'))
    count=check.get(cv.CAP_PROP_FRAME_COUNT)
    check.release()
    if count!=870: raise IOError('Incomplete video')
    (out/'temp.mp4').replace(path)
    (out/'temp.csv').replace(out/'people.csv')
    print('Saved',path)
if __name__=='__main__': run()
