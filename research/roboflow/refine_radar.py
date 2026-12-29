"""Clip-specific trial. Run after camera_drift.py from the project root."""
from pathlib import Path
import csv,json
import cv2 as cv
import numpy as np

root=Path('outputs/research')
out=root/'radar_refinement'
out.mkdir(exist_ok=True)
maps=np.load(root/'camera_drift/from_frame_30.npy')
marks=json.loads((root/'home_calibration/clicks.json').read_text())
field=json.loads(Path('configs/QU_home_field.json').read_text())['landmarks']
def correct(x,scale):
    return x+scale*np.maximum(0,60-x)

def points(t):
    ids=[k.split('-')[1] for k,v in marks.items() if v and k.startswith(f'{t}-')]
    px=np.float64([marks[f'{t}-{i}'] for i in ids])
    target=np.float64([field[i] for i in ids])
    H=maps[t*30-30]
    est=cv.perspectiveTransform(px[:,None],H)[:,0]
    return ids,px,target,est,H

_,_,target,est,_=points(16)
left=target[:,0]<60
scale=np.median(((target[left,0]-est[left,0])/(60-est[left,0])))
if not np.isfinite(scale) or abs(scale)>.05: raise ValueError('Check calibration at 16s')
print(f'Left end adjustment {60*scale:.2f} yd, tapering to zero at halfway')
rows=[]
for t in (16,19,22,25,28):
    ids,px,target,est,H=points(t)
    adj=est.copy()
    adj[:,0]=correct(est[:,0],scale)
    before=np.linalg.norm(est-target,axis=1)
    after=np.linalg.norm(adj-target,axis=1)
    left=target[:,0]<60
    if left.any():
        print(t,'seconds, left landmarks, median yards',round(np.median(before[left]),3),'->',round(np.median(after[left]),3))
    inv=target.copy()
    inv[left,0]=(target[left,0]-60*scale)/(1-scale)
    image=cv.imread(str(root/f'camera_drift/frame_{t:02}.jpg'))
    for i,(a,b,c) in enumerate(zip(px,target,inv)):
        rows.append([t,ids[i],before[i],after[i]])
        old,new=cv.perspectiveTransform(np.array([[b,c]]),np.linalg.inv(H))[0].round().astype(int)
        cv.drawMarker(image,tuple(old),(95,95,255),cv.MARKER_TILTED_CROSS,18,2)
        cv.circle(image,tuple(a.astype(int)),10,(255,240,30),2)
        cv.drawMarker(image,tuple(new),(0,210,255),cv.MARKER_CROSS,20,2)
    cv.rectangle(image,(0,0),(1919,66),(45,26,9),-1)
    cv.putText(image,f'QU   /   {t}s    Cyan ring = manual     Red x = original     Gold + = adjusted',(26,44),0,1,(255,255,255),2)
    if not cv.imwrite(str(out/f'compare_{t}.jpg'),image): raise IOError('Save failed')
with (out/'comparison.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['second','id','before_yd','after_yd'])
    w.writerows(rows)
print('Saved',out)
