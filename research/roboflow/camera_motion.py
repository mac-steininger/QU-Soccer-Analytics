"""QU home R1.2D. Estimate image motion without looking at the endpoint labels."""
from pathlib import Path
import csv, json
import cv2 as cv
import numpy as np

cv.setNumThreads(3)
cv.setRNGSeed(42)
out=Path('outputs/research/camera_motion')
out.mkdir(parents=True,exist_ok=True)
field=json.loads(Path('configs/QU_home_field.json').read_text())['landmarks']
marks=json.loads(Path('outputs/research/home_calibration/clicks.json').read_text())
def anchors(t):
    ids=[k.split('-')[1] for k,v in marks.items() if k.startswith(str(t)+'-') and v]
    if len(ids)<4: raise SystemExit(f'Check saved clicks for {t}s')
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
for n in range(31,121):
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
    if n%15==0: print(n-30,'of 90 transitions')
cap.release()
np.save(out/'pixel_to_yards.npy',maps)
# First use of 4-second labels. Compare against a fixed-camera baseline.
ids,points,target=anchors(4)
pred=project(H,points)
err=np.linalg.norm(pred-target,axis=1)
fixed=np.linalg.norm(project(start,points)-target,axis=1)
expected=project(np.linalg.inv(H),target)
with (out/'checkpoint.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['id','field_x','field_y','estimated_x','estimated_y','error_yd','fixed_error_yd'])
    for i,k in enumerate(ids):
        w.writerow([k,*target[i],*pred[i].round(3),round(err[i],3),round(fixed[i],3)])
        p=tuple(points[i].astype(int))
        r=tuple(np.rint(expected[i]).astype(int))
        cv.line(frame,p,r,(0,60,255),2)
        cv.circle(frame,p,9,(255,240,30),3)
        cv.drawMarker(frame,r,(0,210,255),cv.MARKER_CROSS,22,3)
        cv.putText(frame,k,(p[0]+10,p[1]-9),0,.65,(255,255,255),2)
cv.rectangle(frame,(0,0),(1919,66),(45,26,9),-1)
cv.putText(frame,'QU   /   4s     Cyan ring = manual     Gold cross = projected     Red = gap',(26,44),0,1,(255,255,255),2)
if not cv.imwrite(str(out/'checkpoint.jpg'),frame): raise IOError('Image save failed')
msg=f'Fixed median {np.median(fixed):.2f} yd | Motion median {np.median(err):.2f} yd | Worst {max(err):.2f} yd at #{ids[err.argmax()]} | Under 2 yd: {sum(err<2)}/{len(ids)}'
print(msg)
(out/'summary.txt').write_text(msg)
