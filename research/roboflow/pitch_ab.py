"""R1.2b. Run from QU-Soccer-Analytics. Only the pitch model sees the edited frame."""
from pathlib import Path
import csv
import numpy as np

def suppress(frame):
    import cv2
    b,g,r = frame.astype(np.int16).transpose(2,0,1)
    mask = ((r-b>28)&(g-b>15)&(r>=g-6)&(r-g<52)&(r>68)).astype('uint8')
    # Require neighboring green turf. Avoid recoloring white paint.
    turf = ((g>r+4)&(g>b+3)).astype('float32')
    mask *= (cv2.blur(turf,(27,27))>.32).astype('uint8')
    mask = cv2.dilate(mask,np.ones((3,3),np.uint8))
    mask[(np.maximum(r,g)-b<10)|(g>r+12)] = 0
    return cv2.inpaint(frame,mask,4,cv2.INPAINT_TELEA),mask

def main():
    import cv2
    from ultralytics import YOLO
    root = Path.cwd()
    out=root/'outputs/research/pitch_ab'
    out.mkdir(exist_ok=True,parents=True)
    model=YOLO(str(root/'models/roboflow/football-pitch-detection.pt'))
    if model.task!='pose': raise SystemExit('Expected pitch pose weights')
    cap=cv2.VideoCapture(str(root/'outputs/test_clip_001.mp4'))
    tiles=[]
    with (out/'landmarks.csv').open('w',newline='') as file:
        log=csv.writer(file)
        log.writerow(['second','variant','id','x_px','y_px','confidence','shown'])
        for sec in (1,4,7,10,13,16,19,22,25,28):
            cap.set(cv2.CAP_PROP_POS_MSEC,1000*sec)
            ok,frame=cap.read()
            if not ok: raise SystemExit(f'Cannot read clip at {sec}s')
            filtered,mask=suppress(frame)
            cv2.imwrite(str(out/f'filtered_{sec:02}.jpg'),filtered)
            pair=[]
            for name,img in [('A Original',frame),('B Yellow reduced',filtered)]:
                result=model.predict(img,device='mps',verbose=False)[0]
                canvas=frame.copy()
                n=0
                if result.keypoints is not None and len(result.keypoints):
                    best=int(result.boxes.conf.argmax().item())
                    for i,(x,y,p) in enumerate(result.keypoints.data[best].cpu().numpy(),1):
                        show=bool(p>=.5 and (x or y))
                        log.writerow([sec,name,i,x,y,p,show])
                        if not show: continue
                        n+=1
                        pt=int(x),int(y)
                        cv2.circle(canvas,pt,9,(0,0,0),-1)
                        cv2.circle(canvas,pt,6,(255,255,0),-1)
                        for color,size in [((0,0,0),5),((255,255,255),2)]:
                            cv2.putText(canvas,str(i),(pt[0]+9,pt[1]-4),0,.85,color,size)
                else: log.writerow([sec,name,'','','','',False])
                cv2.putText(canvas,f'{sec}s   {name}   |   {n} points',(16,44),0,1,(255,255,255),2)
                pair.append(canvas)
            row=np.hstack(pair)
            if not cv2.imwrite(str(out/f'pair_{sec:02}.jpg'),row): raise IOError('Image save failed')
            tiles.append(cv2.resize(row,(1920,540),interpolation=cv2.INTER_AREA))
            print(f'Compared {sec}s')
    cap.release()
    if not cv2.imwrite(str(out/'review_ab.jpg'),np.vstack(tiles)): raise IOError('Review save failed')
    print('Saved',out)
if __name__=='__main__': main()
