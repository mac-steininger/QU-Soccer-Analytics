"""QU home R1.2E. Estimate image motion without looking at the endpoint labels."""
from pathlib import Path
import csv, json
import cv2 as cv
import numpy as np

cv.setNumThreads(3)
cv.setRNGSeed(42)
out=Path('outputs/research/camera_drift')
out.mkdir(parents=True,exist_ok=True)
field=json.loads(Path('configs/QU_home_field.json').read_text())['landmarks']
marks=json.loads(Path('outputs/research/home_calibration/clicks.json').read_text())
def anchors(t):
    ids=[k.split('-')[1] for k,v in marks.items() if k.startswith(str(t)+'-') and v]
    if len(ids)<1: raise SystemExit(f'Check saved clicks for {t}s')
    return ids,np.float64([marks[f'{t}-{i}'] for i in ids]),np.float64([field[i] for i in ids])
def project(H,p):
    return cv.perspectiveTransform(p[:,None,:],H)[:,0]
def gray(im):
    return cv.cvtColor(im,cv.COLOR_BGR2GRAY)

cap=cv.VideoCapture('outputs/test_clip_001.mp4')
if abs(cap.get(cv.CAP_PROP_FPS)-30)>.01: raise SystemExit('Use the original 30 fps test clip.')
cap.set(cv.CAP_PROP_POS_FRAMES,30)
ok,frame=cap.read()
if not ok or frame.shape[:2]!=(1080,1920): raise SystemExit('Expected the original 1080p clip.')
_,px,yd=anchors(1)
start=cv.findHomography(px,yd,0)[0]
H=start.copy()
prev=gray(frame)
maps=[H]
for n in range(31,900):
    ok,frame=cap.read()
    if not ok: raise SystemExit(f'Cannot read frame {n}')
    cur=gray(frame)
    # Avoid the black border. Track distributed corners, then reject motion outliers.
    mask=cv.erode((prev>18).astype('uint8'),np.ones((19,19),np.uint8))
    a=cv.goodFeaturesToTrack(prev,900,.002,27,mask=mask,blockSize=5)
    if a is None or len(a)<20: raise SystemExit(f'Too few features at {n}')
    b,s,_=cv.calcOpticalFlowPyrLK(prev,cur,a,None,winSize=(31,31),maxLevel=3)
    back,q,_=cv.calcOpticalFlowPyrLK(cur,prev,b,None,winSize=(31,31),maxLevel=3)
    valid=(s*q).ravel().astype(bool)&(np.linalg.norm(back-a,axis=2).ravel()<1)
    if valid.sum()<20: raise SystemExit(f'Unstable flow at {n}')
    motion,inliers=cv.findHomography(a[valid],b[valid],cv.RANSAC,1.5)
    if motion is None or inliers.sum()<20: raise SystemExit(f'Lost camera at {n}')
    H=H@np.linalg.inv(motion)
    H=H/H[2,2]
    maps.append(H)
    prev=cur
    if n%90==0: print(n-30,'of 869 transitions')
    if n%90==30: cv.imwrite(str(out/f'frame_{n//30:02}.jpg'),frame)
cap.release()
np.save(out/'from_frame_30.npy',maps)
rows=[]
lines=[]
for t in range(4,30,3):
    if not any(v for k,v in marks.items() if k.startswith(f'{t}-')):
        lines.append(f'{t}s no labels')
        continue
    ids,p,y=anchors(t)
    H=maps[t*30-30]
    e=np.linalg.norm(project(H,p)-y,axis=1)
    image=cv.imread(str(out/f'frame_{t:02}.jpg'))
    for key,a,b,d in zip(ids,p,project(np.linalg.inv(H),y),e):
        rows.append((t,key,*a,*b,round(d,4)))
        a,b=tuple(a.astype(int)),tuple(b.round().astype(int))
        cv.line(image,a,b,(0,40,255),2)
        cv.circle(image,a,9,(255,240,30),3)
        cv.drawMarker(image,b,(0,210,255),cv.MARKER_CROSS,22,3)
        cv.putText(image,key,(a[0]+10,a[1]-10),0,.6,(255,255,255),2)
    msg=f'{t}s | median {np.median(e):.2f} yd | worst {max(e):.2f} yd at #{ids[e.argmax()]} | under 2 yd {sum(e<2)}/{len(e)}'
    lines.append(msg)
    cv.rectangle(image,(0,0),(1919,60),(45,26,9),-1)
    cv.putText(image,msg,(20,40),0,.95,(255,255,255),2)
    if not cv.imwrite(str(out/f'check_{t:02}.jpg'),image): raise IOError('Save failed')
with (out/'errors.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['second','id','manual_x','manual_y','projected_x','projected_y','error_yd'])
    w.writerows(rows)
lines.append(f'Overall median {np.median([r[-1] for r in rows]):.2f} yd | under 2 yd {sum(r[-1]<2 for r in rows)}/{len(rows)}')
print(*lines,sep='\n')
(out/'summary.txt').write_text('\n'.join(lines))
