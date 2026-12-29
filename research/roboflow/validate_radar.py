"""Leave one landmark out at a time. Run from QU-Soccer-Analytics."""
import csv, json
from pathlib import Path
import cv2
import numpy as np
base=Path('outputs/research')
out=base/'home_radar'
out.mkdir(parents=True,exist_ok=True)
points=json.loads((base/'home_calibration/clicks.json').read_text())
field=json.loads(Path('configs/QU_home_field.json').read_text())['landmarks']
with (out/'validation.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['second','held_out_id','true_x_yd','true_y_yd','predicted_x_yd','predicted_y_yd','error_yd'])
    for t in [1,4]:
        ids=[k.split('-')[1] for k,v in points.items() if k.startswith(str(t)+'-') and v is not None]
        a=np.float64([points[f'{t}-{i}'] for i in ids])
        b=np.float64([field[i] for i in ids])
        errors=[]
        for j,i in enumerate(ids):
            keep=np.arange(len(ids))!=j
            H=cv2.findHomography(a[keep],b[keep],0)[0]
            if H is None: raise ValueError('Unable to fit remaining landmarks')
            xy=cv2.perspectiveTransform(a[j].reshape(1,1,2),H)[0,0]
            e=np.linalg.norm(xy-b[j])
            w.writerow([t,i,*b[j],*xy.round(3),round(e,3)])
            errors.append(e)
        print(f'{t}s | median {np.median(errors):.2f} yd | max {max(errors):.2f} yd at #{ids[np.argmax(errors)]}')
