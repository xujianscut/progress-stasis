"""Build the blind human study H2 (repaired filmstrips) as one self-contained HTML file.
Usage: python -I mk_h2_html.py <strip_dir> <out_html>
Trials: 6 processes x 3 held-out sequences x 6 conditions (unedited, none, guidance, resample, clamp, isotonic) = 108 strips.
Each annotator sees all 108 in an order seeded by their ID; method names are never shown.
"""
import sys, os, io, glob, base64, json
from PIL import Image

SRC, OUT = sys.argv[1], sys.argv[2]
PROCS = {"rust": "a steel plate rusting", "copper": "a copper statue developing green patina",
         "rot": "an apple rotting", "wilt": "a rose wilting", "mold": "bread going moldy",
         "yellowing": "paper yellowing with age"}
METHODS = ["truth", "none", "guidance", "resample", "clamp", "isotonic"]
SEQS = [0, 1, 2]
trials = []
for p in PROCS:
    for l in SEQS:
        for m in METHODS:
            f = f"{SRC}/{p}_l{l}_{m}.png"
            assert os.path.exists(f), f
            im = Image.open(f).convert("RGB")
            im = im.resize((1200, int(im.size[1] * 1200 / im.size[0])))
            b = io.BytesIO(); im.save(b, "JPEG", quality=88)
            trials.append({"key": f"{p}|{l}|{m}", "proc": PROCS[p], "img": base64.b64encode(b.getvalue()).decode()})
assert len(trials) == len(PROCS) * len(SEQS) * len(METHODS)
import random
random.Random(7).shuffle(trials)
for i, t in enumerate(trials): t["id"] = "item%02d" % (i + 1)
json.dump({t["id"]: t.pop("key") for t in trials}, open(OUT.replace(".html", "_key.json"), "w"), indent=1)

html = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Filmstrip study (H2)</title>
<style>
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1260px;margin:24px auto;padding:0 16px;color:#222;line-height:1.45}
h1{font-size:22px;margin:0 0 8px} .box{background:#f5f6f8;border-radius:8px;padding:14px 18px;margin:12px 0}
.strip{position:relative;margin:10px 0} .strip img{width:100%;display:block;border-radius:4px}
.nums{display:flex} .nums span{flex:1;text-align:center;font-size:13px;color:#555}
.nums span.hl{color:#b03a2e;font-weight:600}
.hlbox{position:absolute;top:-3px;bottom:-3px;border:3px solid #b03a2e;border-radius:4px;pointer-events:none}
.q{margin:14px 0} .q b{display:block;margin-bottom:6px}
label{margin-right:16px;cursor:pointer} button{font-size:15px;padding:8px 18px;border-radius:6px;border:1px solid #888;background:#fff;cursor:pointer}
button.primary{background:#2c3e50;color:#fff;border-color:#2c3e50} button:disabled{opacity:.4;cursor:default}
#prog{font-size:14px;color:#555} .hidden{display:none}
</style></head><body>
<div id="intro">
<h1>Filmstrip study</h1>
<div class="box">
<p>Each item shows <b>8 frames</b> of a short sequence, left to right in time, of an object undergoing a
process that only goes one way (for example a steel plate rusting, or an apple rotting). Some sequences
were edited by a computer program. For each sequence, answer three short questions:</p>
<ol>
<li><b>Does the process ever visibly go backwards</b> (a frame looks <i>less</i> rusted / rotten / wilted ... than an earlier frame)?</li>
<li><b>Frame 6</b> (outlined in red): how far along the process is it, from 0 (not started) to 4 (fully developed)?</li>
<li><b>Does frame 6 look like the same object</b> as its neighbours (frames 5 and 7)?</li>
</ol>
<p>There are no right or wrong answers; give your first impression. There are __N__ items, about 20 minutes in total.
Your answers are kept in this browser if you close the page, and at the end you download one small file to send back.</p>
</div>
<p>Your initials or an ID (used only to label your answer file): <input id="who" size="12"></p>
<button class="primary" onclick="start()">Start</button>
</div>

<div id="task" class="hidden">
<div id="prog"></div>
<p>Process: <b id="proc"></b></p>
<div class="strip"><img id="img"><div class="hlbox" style="left:62.5%;width:12.5%"></div></div>
<div class="nums"><span>1</span><span>2</span><span>3</span><span>4</span><span>5</span><span class="hl">6</span><span>7</span><span>8</span></div>
<div class="q"><b>1. Does the process ever visibly go backwards?</b>
<label><input type="radio" name="back" value="yes"> yes</label><label><input type="radio" name="back" value="no"> no</label></div>
<div class="q"><b>2. Frame 6: how far along is the process? (0 = not started, 4 = fully developed)</b>
<label><input type="radio" name="prog" value="0"> 0</label><label><input type="radio" name="prog" value="1"> 1</label>
<label><input type="radio" name="prog" value="2"> 2</label><label><input type="radio" name="prog" value="3"> 3</label>
<label><input type="radio" name="prog" value="4"> 4</label></div>
<div class="q"><b>3. Does frame 6 look like the same object as frames 5 and 7?</b>
<label><input type="radio" name="same" value="yes"> yes</label><label><input type="radio" name="same" value="partly"> partly</label>
<label><input type="radio" name="same" value="no"> no</label></div>
<button onclick="prev()">Back</button> <button class="primary" id="nextb" onclick="next()">Next</button>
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
  const saved = JSON.parse(localStorage.getItem("h2_"+who) || "null");
  if(saved){order=saved.order;ans=saved.ans;k=saved.k;}
  else{order=T.map((_,i)=>i);const r=rng(who);for(let i=order.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]];}}
  document.getElementById("intro").classList.add("hidden"); document.getElementById("task").classList.remove("hidden"); show();
}
function save(){localStorage.setItem("h2_"+who, JSON.stringify({order,ans,k}));}
function setRadio(n,v){document.querySelectorAll(`input[name=${n}]`).forEach(e=>e.checked=(e.value===v));}
function getRadio(n){const e=document.querySelector(`input[name=${n}]:checked`);return e?e.value:null;}
function show(){
  if(k>=T.length){document.getElementById("task").classList.add("hidden");document.getElementById("done").classList.remove("hidden");return;}
  const t=T[order[k]]; document.getElementById("img").src="data:image/jpeg;base64,"+t.img;
  document.getElementById("proc").textContent=t.proc;
  document.getElementById("prog").textContent=`Item ${k+1} of ${T.length}`;
  const a=ans[t.id]||{}; setRadio("back",a.back); setRadio("prog",a.prog); setRadio("same",a.same); window.scrollTo(0,0);
}
function next(){
  const a={back:getRadio("back"),prog:getRadio("prog"),same:getRadio("same")};
  if(!a.back||!a.prog||!a.same){alert("Please answer all three questions.");return;}
  a.t=Date.now(); ans[T[order[k]].id]=a; k++; save(); show();
}
function prev(){if(k>0){k--;save();show();}}
function dl(){
  let s="annotator,item,position,backwards,progress_frame6,same_object\n";
  order.forEach((i,pos)=>{const id=T[i].id,a=ans[id]||{};s+=`${who},${id},${pos+1},${a.back||""},${a.prog||""},${a.same||""}\n`;});
  const b=new Blob([s],{type:"text/csv"}); const u=URL.createObjectURL(b); const e=document.createElement("a");
  e.href=u; e.download=`H2_${who}.csv`; e.click();
}
</script></body></html>"""
html = html.replace("__TRIALS__", json.dumps(trials)).replace("__N__", str(len(trials)))
open(OUT, "w").write(html)
print(OUT, len(trials), "trials", round(len(html) / 1e6, 1), "MB")
