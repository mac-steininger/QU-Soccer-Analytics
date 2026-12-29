"""R1.2C | Run from QU-Soccer-Analytics. Local manual benchmarks, no training."""
import csv, json, math, os, secrets, webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
import cv2

clip=Path("outputs/test_clip_001.mp4")
source=Path("outputs/research/pitch_ab/landmarks.csv")
out=Path("outputs/research/home_calibration")
for p in (clip,source):
    if not p.is_file(): raise SystemExit(f"Missing {p}. Run from QU-Soccer-Analytics.")
out.mkdir(parents=True,exist_ok=True)
state=out/"clicks.json"
data=json.loads(state.read_text()) if state.exists() else {}
pred={}
with source.open() as f:
    for r in csv.DictReader(f):
        if r['shown'].lower()=='true':
            pred[r['second']+'-'+r['id'],r['variant'][0]]=float(r['x_px']),float(r['y_px'])
# Landmark IDs follow github.com/roboflow/sports/blob/main/sports/configs/soccer.py
mid=[15,16,14,17]
left=[10,13,2,5,1,6]
right=[18,21,26,29,25,30]
tasks=[]
frames={}
cap=cv2.VideoCapture(str(clip))
for t in [13,1,4,7,10,16,19,22,25,28]:
    cap.set(cv2.CAP_PROP_POS_MSEC,t*1000)
    ok,im=cap.read()
    if not ok or im.shape[:2]!=(1080,1920): raise SystemExit("Expected original 1080p test clip.")
    frames[str(t)]=cv2.imencode('.png',im)[1].tobytes()
    ids=(mid if t in [13,1,4,16,22,25,28] else [])+(right if t in [1,4,7,10] else left if t in [16,19,22,25] else [])
    tasks.extend(f'{t}-{i}' for i in ids)
cap.release()

def save():
    tmp=state.with_suffix('.tmp')
    tmp.write_text(json.dumps(data))
    os.replace(tmp,state)
    stats={'A':[],'B':[]}
    paired=[]
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['second','id','status','manual_x','manual_y','original_error_px','filtered_error_px'])
        for k in tasks:
            if k not in data: continue
            pt=data[k]
            if pt is None:
                w.writerow([*k.split('-'),'skipped','','','',''])
                continue
            errors=[]
            for v in stats:
                e=round(math.dist(pt,pred[k,v]),2) if (k,v) in pred else 'miss'
                errors.append(e)
                if e!='miss': stats[v].append(e)
            if 'miss' not in errors: paired.append(errors)
            w.writerow([*k.split('-'),'marked',*pt,*errors])
    n=sum(p is not None for p in data.values())
    lines=[f'{n} marked, {len(data)-n} skipped. Matches on marked points: original {len(stats["A"])}, filtered {len(stats["B"])}.',
           f'{len(paired)} points detected by both.']
    if paired:
        for name,values in zip(['Original','Filtered'],zip(*paired)):
            lines.append(f'{name} mean error on shared points = {sum(values)/len(values):.1f} pixels')
    (out/'summary.txt').write_text('\n'.join(lines))
save()
page="""<!doctype html><meta charset=utf-8><title>QU | Home field review</title>
<style>body{background:#091930;color:#f7fafc;font:16px system-ui;margin:16px auto;width:96%}
header,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header{justify-content:space-between}
b{color:#ffd34e}h2{margin:5px 0;font-size:21px}button,select{padding:9px;border:0;border-radius:5px;font-weight:bold}
button{cursor:pointer}#skip{background:#ffd34e}#photo{width:100%;display:block;cursor:crosshair}
main{display:grid;grid-template-columns:1fr 240px;gap:16px;margin:10px auto}aside{font-size:14px}
canvas,svg{width:100%;background:#123e42}#msg{color:#66e5cc}nav{margin:10px 0}</style>
<header><b>QU WOMEN’S SOCCER &nbsp; / &nbsp; HOME FIELD REVIEW</b><span id="progress"></span></header>
<nav><button id="prev">← Back</button><select id="jump"></select><button id="next">Next →</button>
<button id="skip">Skip hidden or unclear</button><button id="undo">Undo last edit</button><span id="msg"></span></nav>
<h2 id="title"></h2>
<main><div><img id="photo" draggable="false"></div><aside>
<svg viewBox="-8 -8 216 146"><g stroke="white" fill="none" stroke-width="1">
<path d="M0 0H200V130H0Z M100 0V130 M0 25H32V105H0 M200 25H168V105H200 M0 47H11V83H0 M200 47H189V83H200"/>
<circle cx="100" cy="65" r="18"/></g><circle id="dot" r="5" fill="#ffd34e" stroke="#091930"/></svg>
<p>Yellow dot = target. Top is the far sideline. Click the center of the white paint. Ignore yellow and black lines.</p>
<canvas id="zoom" width="240" height="126"></canvas>
<p id="prior"></p>Each click saves and advances. Use Back to replace a click. Skip when the target is outside the frame or hard to locate.</aside></main>
<script>
const $=s=>document.getElementById(s), tasks=TASKS, data=DATA, photo=$('photo'), c=$('zoom').getContext('2d');
const coords={14:[100,0],15:[100,47],16:[100,83],17:[100,130],1:[0,0],6:[0,130],2:[0,25],5:[0,105],10:[32,25],13:[32,105],18:[168,25],21:[168,105],26:[200,25],29:[200,105],25:[200,0],30:[200,130]};
let index=tasks.findIndex(k=>!(k in data)),busy=false,historyList=[];
tasks.forEach((k,i)=>$('jump').add(new Option(k.replace('-','s  •  Point '),i)));
function show(i){
 index=Math.max(0,Math.min(tasks.length-1,i));let k=tasks[index],[t,id]=k.split('-'),[x,y]=coords[id];
 $('jump').value=index;$('dot').setAttribute('cx',x);$('dot').setAttribute('cy',y);
 let target=x===100?'Halfway line meets '+({14:'far sideline',15:'far side of center circle',16:'near side of center circle',17:'near sideline'})[id]:
 (x<100?'Left':'Right')+' end • '+(y<65?'far':'near')+([0,130].includes(y)?' corner of field':' corner of large penalty box '+([0,200].includes(x)?'on goal line':'toward midfield'));
 $('title').textContent=t+'s  /  #'+id+'   '+target;
 $('progress').textContent=Object.keys(data).length+' of '+tasks.length+' reviewed';
 $('prior').textContent=!(k in data)?'Awaiting click':data[k]?'Saved at '+data[k].join(', '):'Skipped';
 if(photo.getAttribute('src')!==t+'.png') photo.src=t+'.png';
 c.clearRect(0,0,240,126)
}
function xy(e){let r=photo.getBoundingClientRect();return [Math.min(1919,Math.floor((e.clientX-r.left)*1920/r.width)),Math.min(1079,Math.floor((e.clientY-r.top)*1080/r.height))]}
photo.onmousemove=e=>{if(!photo.complete)return;let [x,y]=xy(e);c.clearRect(0,0,240,126);c.drawImage(photo,x-40,y-21,80,42,0,0,240,126);c.fillStyle='#ffcf30';c.fillRect(119,0,2,126);c.fillRect(0,62,240,2)};
async function edit(p,undo=false){
 if(busy)return;busy=true;
 let i=undo?historyList.at(-1)[0]:index,k=tasks[i],old=data[k];
 try{
 let res=await fetch('save',{method:'POST',body:JSON.stringify([k,p===undefined?'remove':p])});
 if(!res.ok)throw Error();
 if(undo)historyList.pop();else historyList.push([i,old]);
 if(p===undefined)delete data[k];else data[k]=p;
 let j=tasks.findIndex((a,n)=>n>i&&!(a in data));if(j<0)j=tasks.findIndex(a=>!(a in data));
 show(undo||old!==undefined||j<0?i:j);
 $('msg').textContent=j<0?'Complete • results saved':'Saved on Mac'
 }catch{$('msg').textContent='Save failed. Check Terminal.'}finally{busy=false}
}
photo.onclick=e=>{if(photo.complete&&photo.naturalWidth&&e.detail===1)edit(xy(e))};
$('skip').onclick=()=>edit(null);$('undo').onclick=()=>{if(historyList.length)edit(historyList.at(-1)[1],true)};
$('prev').onclick=()=>show(index-1);$('next').onclick=()=>show(index+1);$('jump').onchange=e=>show(+e.target.value);show(index)
</script>"""
prefix='/'+secrets.token_hex(16)+'/'
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_GET(self):
        if not self.path.startswith(prefix): return self.send_error(404)
        key=self.path[len(prefix):]
        if not key:
            body=page.replace('TASKS',json.dumps(tasks)).replace('DATA',json.dumps(data)).encode()
            typ='text/html; charset=utf-8'
        elif key.endswith('.png') and key[:-4] in frames:
            body=frames[key[:-4]]
            typ='image/png'
        else: return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',typ)
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        if self.path!=prefix+'save': return self.send_error(404)
        k,p=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if k not in tasks: return self.send_error(400)
        if p=='remove': data.pop(k,None)
        else: data[k]=p
        save()
        self.send_response(204)
        self.end_headers()
with HTTPServer(('127.0.0.1',0),Handler) as server:
    url=f'http://127.0.0.1:{server.server_port}{prefix}'
    print('Open',url,'\nLeave running. Control+C stops the review.',flush=True)
    webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
