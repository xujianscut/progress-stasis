"""Build the blind human study H1 (real vs generated time-lapse, 6 frames per clip) as one self-contained HTML.
Usage: python -I mk_h1_html.py <frames_root> <out_html> SOURCE [SOURCE ...]
frames_root/<SOURCE>/<pid>/{0..5}.jpg ; REAL must be one of the sources. Picks 2 prompts per category present
in every source (fixed seed), so every annotator rates the same prompt under every source.
"""
import sys, os, io, glob, base64, json, random
from PIL import Image

ROOT, OUT, SOURCES = sys.argv[1], sys.argv[2], sys.argv[3:]
assert "REAL" in SOURCES and len(SOURCES) >= 3
CATS = {"rusting": "metal rusting", "ice_melting": "ice melting", "melting": "an object melting",
        "fruit_rotting": "fruit rotting", "plant_dying": "a plant dying", "candle_burning": "a candle burning down",
        "ripening": "fruit ripening", "water_freezing": "water freezing", "building_construction": "a building being constructed"}
PER_CAT = 2
have = [set(os.listdir(f"{ROOT}/{s}")) for s in SOURCES]
common = sorted(set.intersection(*have))
assert common, "no prompt present in every source"
rng = random.Random(2026)
chosen = []
for c in CATS:
    ps = [p for p in common if p.startswith(c + "_") and all(os.path.exists(f"{ROOT}/{s}/{p}/{i}.jpg") for s in SOURCES for i in range(6))]
    assert len(ps) >= PER_CAT, (c, len(ps))
    chosen += [(c, p) for p in rng.sample(ps, PER_CAT)]

def strip(s, p):
    ims = [Image.open(f"{ROOT}/{s}/{p}/{i}.jpg").convert("RGB") for i in range(6)]
    h = 200; ims = [im.resize((int(im.size[0] * h / im.size[1]), h)) for im in ims]
    W = sum(im.size[0] for im in ims) + 5 * 6
    out = Image.new("RGB", (W, h), "white"); x = 0
    for im in ims: out.paste(im, (x, 0)); x += im.size[0] + 6
    if W > 1500: out = out.resize((1500, int(h * 1500 / W)))
    b = io.BytesIO(); out.save(b, "JPEG", quality=86); return base64.b64encode(b.getvalue()).decode()

trials = [{"key": f"{s}|{p}", "proc": CATS[c], "img": strip(s, p)} for c, p in chosen for s in SOURCES]
random.Random(11).shuffle(trials)
for i, t in enumerate(trials): t["id"] = "clip%03d" % (i + 1)
json.dump({t["id"]: t.pop("key") for t in trials}, open(OUT.replace(".html", "_key.json"), "w"), indent=1)

html = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Time-lapse study (H1)</title>
<style>
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1260px;margin:24px auto;padding:0 16px;color:#222;line-height:1.45}
h1{font-size:22px;margin:0 0 8px} .box{background:#f5f6f8;border-radius:8px;padding:14px 18px;margin:12px 0}
.strip img{max-width:100%;display:block;border-radius:4px;margin:10px 0}
.q{margin:14px 0} .q b{display:block;margin-bottom:6px}
label{margin-right:16px;cursor:pointer} button{font-size:15px;padding:8px 18px;border-radius:6px;border:1px solid #888;background:#fff;cursor:pointer}
button.primary{background:#2c3e50;color:#fff;border-color:#2c3e50} #prog{font-size:14px;color:#555} .hidden{display:none}
.scale{font-size:13px;color:#555;margin-top:4px}
</style></head><body>
<div id="intro">
<h1>Time-lapse study</h1>
<div class="box">
<p>Each item shows <b>6 frames</b> sampled from a short video, left to right in time. The video is supposed to
show a process that only goes one way (for example metal rusting, ice melting, a plant dying). Some videos are
real recordings and some were made by computer programs; you are not told which. For each video, answer:</p>
<ol>
<li><b>How far does the process advance</b> from the first to the last frame? (0 = not at all, 4 = from start state to end state)</li>
<li><b>Does the object visibly change at all</b> over the six frames?</li>
<li><b>Does the process ever visibly go backwards</b> (a later frame looks <i>less</i> rusted / melted / dead ... than an earlier one)?</li>
</ol>
<p>Judge the named process only; ignore camera motion, lighting and image quality. Give your first impression.
There are __N__ items, about 25 minutes. Your answers are kept in this browser if you close the page; at the end
you download one small file to send back.</p>
</div>
<p>Your initials or an ID (used only to label your answer file): <input id="who" size="12"></p>
<button class="primary" onclick="start()">Start</button>
</div>

<div id="task" class="hidden">
<div id="prog"></div>
<p>Process: <b id="proc"></b></p>
<div class="strip"><img id="img"></div>
<div class="q"><b>1. How far does the process advance from the first to the last frame?</b>
<label><input type="radio" name="adv" value="0"> 0</label><label><input type="radio" name="adv" value="1"> 1</label>
<label><input type="radio" name="adv" value="2"> 2</label><label><input type="radio" name="adv" value="3"> 3</label>
<label><input type="radio" name="adv" value="4"> 4</label>
<div class="scale">0 = not at all &nbsp;&middot;&nbsp; 2 = about halfway &nbsp;&middot;&nbsp; 4 = from start state to end state</div></div>
<div class="q"><b>2. Does the object visibly change at all?</b>
<label><input type="radio" name="chg" value="yes"> yes</label><label><input type="radio" name="chg" value="no"> no</label></div>
<div class="q"><b>3. Does the process ever visibly go backwards?</b>
<label><input type="radio" name="back" value="yes"> yes</label><label><input type="radio" name="back" value="no"> no</label></div>
<button onclick="prev()">Back</button> <button class="primary" onclick="next()">Next</button>
</div>

<div id="done" class="hidden"><h1>Thank you!</h1>
<p>Please download your answers and send the file back.</p>
<button class="primary" onclick="dl()">Download answers (CSV)</button></div>

<script>
const T = __TRIALS__;
let who = "", order = [], k = 0, ans = {};
function rng(seed){let s=0;for(const c of seed)s=(s*31+c.charCodeAt(0))>>>0;return()=>{s=(s*1664525+1013904223)>>>0;return s/4294967296;};}
function start(){
  who = document.getElementById("who").value.trim(); if(!who){alert("Please enter initials or an ID.");return;}
  const saved = JSON.parse(localStorage.getItem("h1_"+who) || "null");
  if(saved){order=saved.order;ans=saved.ans;k=saved.k;}
  else{order=T.map((_,i)=>i);const r=rng(who);for(let i=order.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]];}}
  document.getElementById("intro").classList.add("hidden"); document.getElementById("task").classList.remove("hidden"); show();
}
function save(){localStorage.setItem("h1_"+who, JSON.stringify({order,ans,k}));}
function setRadio(n,v){document.querySelectorAll(`input[name=${n}]`).forEach(e=>e.checked=(e.value===v));}
function getRadio(n){const e=document.querySelector(`input[name=${n}]:checked`);return e?e.value:null;}
function show(){
  if(k>=T.length){document.getElementById("task").classList.add("hidden");document.getElementById("done").classList.remove("hidden");return;}
  const t=T[order[k]]; document.getElementById("img").src="data:image/jpeg;base64,"+t.img;
  document.getElementById("proc").textContent=t.proc; document.getElementById("prog").textContent=`Item ${k+1} of ${T.length}`;
  const a=ans[t.id]||{}; setRadio("adv",a.adv); setRadio("chg",a.chg); setRadio("back",a.back); window.scrollTo(0,0);
}
function next(){
  const a={adv:getRadio("adv"),chg:getRadio("chg"),back:getRadio("back")};
  if(!a.adv||!a.chg||!a.back){alert("Please answer all three questions.");return;}
  a.t=Date.now(); ans[T[order[k]].id]=a; k++; save(); show();
}
function prev(){if(k>0){k--;save();show();}}
function dl(){
  let s="annotator,item,position,advance_0to4,visible_change,backwards\n";
  order.forEach((i,pos)=>{const id=T[i].id,a=ans[id]||{};s+=`${who},${id},${pos+1},${a.adv||""},${a.chg||""},${a.back||""}\n`;});
  const b=new Blob([s],{type:"text/csv"}); const u=URL.createObjectURL(b); const e=document.createElement("a");
  e.href=u; e.download=`H1_${who}.csv`; e.click();
}
</script></body></html>"""
html = html.replace("__TRIALS__", json.dumps(trials)).replace("__N__", str(len(trials)))
open(OUT, "w").write(html)
print(OUT, len(trials), "items", round(len(html) / 1e6, 1), "MB")
