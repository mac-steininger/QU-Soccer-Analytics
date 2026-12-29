"""QU home radar, R1.2C.2. Run from the project root. No model downloads."""
import csv,json
from pathlib import Path
import cv2 as cv
import numpy as np

def fit(sec,clicks,field):
    pairs=[(v,field['landmarks'][k.split('-')[1]]) for k,v in clicks.items()
           if k.startswith(str(sec)+'-') and v is not None]
    if len(pairs)<6: raise ValueError('Too few anchors for this preview')
    a,b=map(lambda x:np.array(x,dtype=float),zip(*pairs))
    if cv.contourArea(cv.convexHull(b.astype('float32')))<1800:
        raise ValueError('Landmarks too concentrated')
    H=cv.findHomography(a,b,0)[0]
    if H is None: raise ValueError('Cannot fit this view')
    err=np.linalg.norm(project(a,H)-b,axis=1)
    if max(err)>2: raise ValueError('Recheck landmark clicks')
    return H,cv.convexHull(a.astype('float32')),err

def project(pts,H):
    return cv.perspectiveTransform(np.array(pts,dtype=float).reshape(-1,1,2),H)[:,0]

def draw(sec,pts,H,hull,err,source):
    board=np.full((958,1440,3),(45,27,9),np.uint8)
    white=(248,247,231);gold=(78,204,255);aqua=(205,227,95)
    def text(s,p,size=.65,col=white):
        cv.putText(board,s,p,cv.FONT_HERSHEY_SIMPLEX,size,col,2,cv.LINE_AA)
    def xy(x,y):return (round(120+10*x),round(117+10*y))
    def rect(x,y,X,Y,col=white,w=2):cv.rectangle(board,xy(x,y),xy(X,Y),col,w,cv.LINE_AA)
    text('QU  /  HOME FIELD     +     R1.2C.2',(48,40),.65,gold)
    text(f'Fairfield    /    00:{sec:02d}    /    {source}',(48,82),.9)
    text('120 x 75 yd   /   provisional',(1040,48),.69)
    rect(0,0,120,75,(73,82,24),-1)
    for x in range(0,120,20):rect(x,0,x+10,75,(78,89,26),-1)
    rect(0,0,120,75)
    cv.line(board,xy(60,0),xy(60,75),white,2)
    cv.circle(board,xy(60,37.5),100,white,2,cv.LINE_AA)
    for x,d in [(0,1),(120,-1)]:
        rect(x,15.5,x+18*d,59.5);rect(x,27.5,x+6*d,47.5)
        cv.circle(board,xy(x+12*d,37.5),4,white,-1)
        cv.ellipse(board,xy(x+12*d,37.5),(100,100),0 if d==1 else 180,-53,53,white,2,cv.LINE_AA)
    rows=[]
    for i,(pt,(x,y)) in enumerate(zip(pts,project(pts,H)),1):
        margin=min(x,y,120-x,75-y)
        inside=cv.pointPolygonTest(hull,tuple(map(float,pt)),False)>=0
        flag='outside' if margin<0 else 'edge' if margin<=2 else 'inside'
        color=gold if margin<=2 else aqua
        rows.append([sec,i,*pt,round(x,2),round(y,2),flag,inside])
        if margin < -3:continue
        p=xy(x,y)
        cv.circle(board,p,15,(43,25,8),-1,cv.LINE_AA)
        cv.circle(board,p,12,color,-1,cv.LINE_AA)
        text(str(i),(p[0]-(5 if i<10 else 10),p[1]+5),.46,(43,25,8))
    text('Teal: interior    /    Gold: within 2 yd of edge or outside    /    Numbers apply only to this frame',(55,925),.69)
    return board,rows

def run():
    from ultralytics import YOLO
    root=Path('outputs')
    field=json.loads(Path('configs/QU_home_field.json').read_text())
    clicks=json.loads((root/'research/home_calibration/clicks.json').read_text())
    if (field['length'],field['width'])!=(120,75): raise ValueError('Expected QU 120 x 75 geometry')
    weights=next((p for p in map(Path,['yolo26s.pt','models/yolo26s.pt']) if p.exists()),None)
    if not weights: raise SystemExit('Missing yolo26s.pt')
    model=YOLO(str(weights))
    cap=cv.VideoCapture(str(root/'test_clip_001.mp4'))
    out=root/'research/home_radar'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'positions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['second','local_id','image_x','image_y','x_yd','y_yd','boundary','inside_anchor_hull'])
        for sec in [1,4]:
            H,hull,err=fit(sec,clicks,field)
            cap.set(cv.CAP_PROP_POS_MSEC,sec*1000)
            ok,img=cap.read()
            if not ok or img.shape[:2]!=(1080,1920):raise SystemExit('Expected original 1080p clip')
            boxes=model.predict(img,classes=[0],imgsz=1280,conf=.25,device='mps',verbose=False)[0].boxes.xyxy.cpu().tolist()
            pts=sorted([(round((x+X)/2),round(Y)) for x,y,X,Y in boxes])
            if not pts:raise SystemExit('No people detected')
            board,rows=draw(sec,pts,H,hull,err,'Person detections')
            w.writerows(rows)
            for i,p in enumerate(pts,1):
                cv.circle(img,p,5,(78,204,255),-1)
                for col,th in [((0,0,0),5),((255,255,255),2)]:
                    cv.putText(img,str(i),(p[0]+6,p[1]),0,.75,col,th,cv.LINE_AA)
            if not cv.imwrite(str(out/f'review_{sec:02}.jpg'),np.vstack([cv.resize(img,(1440,810)),board])):
                raise IOError('Could not save review')
            print(f'{sec}s | {len(pts)} people | {len(err)} anchors | mean fit residual {err.mean():.2f} yd')
    cap.release()
    print('Saved to',out)
if __name__=='__main__':run()
