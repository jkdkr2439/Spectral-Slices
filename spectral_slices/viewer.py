"""Self-contained, local HTML view. Quantize only the display copy."""

import base64
import json
import numpy as np


def write_viewer(path, m):
    def pack(x):
        return base64.b64encode(
            np.rint(x * 100).clip(-32767, 32767).astype("<i2").tobytes()
        ).decode()

    z = m["z_db"].copy()
    z[~m["active"]] = -327.68
    spec = dict(
        data=pack(z),
        ref=pack(m["bounds_db"]),
        w=len(m["counts"]),
        counts=m["counts"].tolist(),
        pooled=m["pooled"].tolist(),
        edges=m["edges_hz"].round(1).tolist(),
    )
    path.write_text(
        HTML.replace("@@", json.dumps(spec, separators=(",", ":"))), encoding="utf8"
    )


HTML = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spectral Slices</title><style>
*{box-sizing:border-box}body{background:#101011;color:#f8f2e8;font:16px system-ui;margin:4% auto;padding:0 4%;max-width:1200px}
h1{font:normal clamp(36px,5vw,64px) Georgia;margin:.3em 0}header,footer{border-block:1px solid #45413b;padding:18px 0;color:#c8c1b7}
b,output{color:#eace90}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:24px;margin:28px 0}
input,select{accent-color:#e6c17a;width:100%;margin-top:10px}select{background:#222;color:#fff;padding:6px}
canvas{width:100%;display:block}small{color:#bdb6ab}p{line-height:1.55}audio{width:100%;max-width:440px}button{background:#eace90;color:#111;border:0;font-weight:600;padding:10px 16px;border-radius:4px;cursor:pointer}
</style>
<header>SPECTRAL SLICES &nbsp; / &nbsp; <b id="dur"></b></header>
<h1>One frequency band, five slices</h1>
<small>Each row follows the same band over time. The red probe samples one offset across rows. Gaps mark inactive frames.</small>
<section><label>Band<select id="band"></select></label><label>Probe <output id="ms"></output><input type="range" id="probe" min="0"></label>
<label>First slice <output id="num"></output><input id="start" type="range" min="0" value="0"></label></section>
<canvas width="2100" height="980" id="plot"></canvas><p id="summary"></p>
<footer>Values in dB relative to broadband power. The right column gives the signed distance to the reference center. Equal offsets can contain different speech sounds.</footer>
<section><label>Optional playback from the original file<input id="file" type="file" accept="audio/*"></label><audio controls id="player"></audio><div><button id="play">Play visible slices</button></div></section>
<script>
const d=@@, $=id=>document.getElementById(id), unpack=s=>new Int16Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer)
const a=unpack(d.data),r=unpack(d.ref),N=a.length/85,W=d.w,K=Math.ceil(N/W),c=$('plot').getContext('2d')
d.data=d.ref=null
for(let i=0;i<85;i++)$('band').add(new Option((i+1)+'  /  '+d.edges[i]+' – '+d.edges[i+1]+' Hz',i))
$('dur').textContent=W/400+' s per slice'
$('band').value=49;$('start').max=Math.max(0,K-5);$('probe').max=W-1;$('probe').value=Math.round(.62*W)
c.scale(2,2)
function draw(){
 const j=+$('probe').value,b=+$('band').value,k=+$('start').value
 const lo=r[j*85+b]/100,hi=r[(j+W)*85+b]/100,mid=(lo+hi)/2
 $('ms').textContent=((j+.5)*2.5)+' ms';$('num').textContent=(k+1)+' / '+K
 $('summary').textContent=(d.pooled[j]?'Pooled reference':'Offset reference')+'   ·   '+d.counts[j]+' active frames at offset   ·   lower '+lo.toFixed(2)+'   /   center '+mid.toFixed(2)+'   /   upper '+hi.toFixed(2)+' dB'
 c.clearRect(0,0,1050,490);c.font='16px monospace'
 const X=i=>115+665*i/(W-1),v=(s,i)=>a[(s*W+i)*85+b]/100
 const all=Array.from({length:Math.min(5*W,N-k*W)},(_,i)=>v(k,i)).filter(t=>t>-327)
 const mn=Math.min(lo-3,...all),mx=Math.max(hi+3,...all)
 c.fillStyle='#c4bdb3';c.fillText('START',5,22);c.fillText('PROBE',817,22);c.fillText('DELTA',935,22)
 for(let s=k;s<Math.min(k+5,K);s++){
  const y=42+(s-k)*89,Y=t=>y+68*(mx-t)/(mx-mn)
  c.fillStyle='#262525';c.fillRect(115,y,665,68)
  c.fillStyle='#484032';c.fillRect(115,Y(hi),665,Y(lo)-Y(hi))
  c.fillStyle='#d2cab9';c.fillText((s*W/400).toFixed(2)+' s',5,y+40)
  c.beginPath();let up=true
  for(let i=0;i<W;i++){
   let t=v(s,i);if(!(t>-327)){up=true;continue}
   if(up)c.moveTo(X(i),Y(t));else c.lineTo(X(i),Y(t));up=false
  }
  c.strokeStyle='#f5f0e6';c.lineWidth=1.5;c.stroke()
  const t=v(s,j)
  c.fillStyle='#f3ce84';c.fillText(t>-327?t.toFixed(2):'—',817,y+40);c.fillText(t>-327?(t-mid).toFixed(2):'—',935,y+40)
  if(t>-327){c.beginPath();c.arc(X(j),Y(t),4,0,7);c.fillStyle='#ff625a';c.fill()}
 }
 c.fillStyle='#ff625a';c.fillRect(X(j),33,1.6,89*Math.min(5,K-k))
}
for(let id of ['band','probe','start'])$(id).oninput=draw
$('plot').onclick=e=>{$('probe').value=Math.round((e.offsetX*1050/$('plot').clientWidth-115)*(W-1)/665);draw()}
let end=Infinity,p=$('player')
$('file').onchange=e=>{if(e.target.files.length){if(p.src)URL.revokeObjectURL(p.src);p.src=URL.createObjectURL(e.target.files[0]);end=Infinity}}
$('play').onclick=()=>{if(!p.src){$('file').click();return}p.currentTime=+$('start').value*W/400;end=p.currentTime+5*W/400;p.play()}
p.ontimeupdate=()=>{if(p.currentTime>=end){p.pause();end=Infinity}}
draw()</script></html>"""
