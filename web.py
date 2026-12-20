import base64
import io
import os

import numpy as np
import tensorflow as tf
from flask import Flask, abort, jsonify, request, send_from_directory
from matplotlib import colormaps
from PIL import Image
from tensorflow import keras

from common import CLASS_NAMES, DATA_DIR, IMG_SIZE, OUT_DIR, model_path

app = Flask(__name__)
_models = {}


def get_model(name):
    if name not in _models:
        _models[name] = keras.models.load_model(model_path(name))
    return _models[name]


def gradcam(model, arr):
    base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
    head = model.layers[-1]
    x = keras.applications.mobilenet_v2.preprocess_input(arr.copy())
    with tf.GradientTape() as tape:
        conv = base(x, training=False)
        pooled = tf.reduce_mean(conv, axis=(1, 2))
        pred = head(pooled)
    grads = tape.gradient(pred, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return tf.image.resize(cam[..., None], IMG_SIZE)[..., 0].numpy()


def overlay(img, cam):
    heat = colormaps["jet"](cam)[..., :3]
    base = np.asarray(img, dtype="float32") / 255.0
    out = 0.6 * base + 0.4 * heat
    return (np.clip(out, 0, 1) * 255).astype("uint8")


def to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def home():
    return PAGE


@app.get("/samples/<cls>")
def samples(cls):
    if cls not in CLASS_NAMES:
        abort(404)
    folder = os.path.join(DATA_DIR, "test", cls)
    names = sorted(os.listdir(folder))[:24] if os.path.isdir(folder) else []
    return jsonify(names)


@app.get("/sample/<cls>/<name>")
def sample_img(cls, name):
    if cls not in CLASS_NAMES:
        abort(404)
    return send_from_directory(
        os.path.abspath(os.path.join(DATA_DIR, "test", cls)), name)


@app.get("/outputs/<path:name>")
def outputs(name):
    if not name.endswith(".png"):
        abort(404)
    return send_from_directory(os.path.abspath(OUT_DIR), name)


@app.post("/predict")
def predict():
    name = request.form.get("model", "mobilenet")
    if name not in ("mobilenet", "baseline"):
        abort(400)
    if not os.path.exists(model_path(name)):
        return jsonify(error=f"Model file not found: {model_path(name)}"), 404

    truth, src = None, None
    sample = request.form.get("sample")
    if sample:
        cls, _, fname = sample.partition("/")
        folder = os.path.abspath(os.path.join(DATA_DIR, "test", cls))
        if cls not in CLASS_NAMES or fname != os.path.basename(fname) \
                or not os.path.isfile(os.path.join(folder, fname)):
            return jsonify(error="Sample not found"), 404
        src, truth = os.path.join(folder, fname), cls
    else:
        up = request.files.get("file")
        if up is None:
            return jsonify(error="No image received"), 400
        src = up.stream
    try:
        img = Image.open(src).convert("RGB").resize(IMG_SIZE)
    except Exception:
        return jsonify(error="That file is not a valid image"), 400

    arr = np.asarray(img, dtype="float32")[None, ...]
    model = get_model(name)
    prob = float(model.predict(arr, verbose=0)[0][0])
    out = dict(
        label=CLASS_NAMES[int(prob > 0.5)], prob=prob, conf=max(prob, 1 - prob),
        original=to_b64(img.resize((420, 420), Image.BICUBIC)),
        gradcam=None, truth=truth)
    if name == "mobilenet":
        ov = Image.fromarray(overlay(img, gradcam(model, arr)))
        out["gradcam"] = to_b64(ov.resize((420, 420), Image.BICUBIC))
    return jsonify(out)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PneumoScan AI</title>
<style>
:root{--bg:#f4f6fb;--ink:#0f172a;--muted:#64748b;--line:#e5e9f2;--brand:#2563eb;
--brand2:#06b6d4;--good:#16a34a;--bad:#dc2626}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
background:var(--bg);color:var(--ink)}
nav{position:sticky;top:0;z-index:30;background:rgba(255,255,255,.85);
backdrop-filter:blur(12px);border-bottom:1px solid var(--line)}
.nav-in{max-width:1180px;margin:auto;display:flex;align-items:center;
justify-content:space-between;padding:.85rem 1.4rem}
.logo{font-weight:800;font-size:1.2rem;display:flex;gap:.55rem;align-items:center}
.logo b{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;
background:linear-gradient(135deg,var(--brand),var(--brand2));color:#fff;font-size:1.1rem}
nav a{color:var(--muted);text-decoration:none;font-weight:600;margin-left:1.6rem;font-size:.95rem}
nav a:hover{color:var(--brand)}
.hero{background:radial-gradient(1200px 500px at 80% -10%,#1d4ed8 0%,transparent 60%),
linear-gradient(135deg,#0b1220,#0f2a5f);color:#fff;padding:4.2rem 1.4rem 5.5rem}
.hero-in{max-width:1180px;margin:auto}
.pill{display:inline-block;padding:.3rem .85rem;border-radius:999px;font-size:.8rem;
background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.25)}
.hero h1{font-size:3.1rem;line-height:1.1;margin:1rem 0 .8rem;font-weight:800;max-width:760px}
.hero h1 span{background:linear-gradient(90deg,#7dd3fc,#22d3ee);-webkit-background-clip:text;
background-clip:text;color:transparent}
.hero p{max-width:620px;color:#cbd5e1;font-size:1.1rem;line-height:1.6;margin:0}
.stats{display:flex;gap:1rem;flex-wrap:wrap;margin-top:2rem}
.stats div{background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.18);
border-radius:16px;padding:.9rem 1.3rem;min-width:140px}
.stats b{display:block;font-size:1.6rem}.stats span{color:#94a3b8;font-size:.82rem}
main{max-width:1180px;margin:-3rem auto 0;padding:0 1.4rem 3rem}
.grid{display:grid;grid-template-columns:1fr 1.5fr;gap:1.4rem}
.card{background:#fff;border:1px solid var(--line);border-radius:20px;padding:1.5rem;
box-shadow:0 8px 30px rgba(15,23,42,.06)}
.card h3{margin:0 0 1rem;font-size:1.05rem}
.lbl{font-size:.72rem;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);
font-weight:700;margin:1.1rem 0 .5rem}.lbl:first-of-type{margin-top:0}
.seg{display:flex;background:#eef2f9;border-radius:12px;padding:4px}
.seg button{flex:1;border:0;background:none;padding:.6rem;border-radius:9px;font-weight:600;
color:var(--muted);cursor:pointer;font-size:.9rem}
.seg button.on{background:#fff;color:var(--brand);box-shadow:0 1px 4px rgba(15,23,42,.12)}
.dz{border:2px dashed #c7d2e5;border-radius:16px;padding:1.6rem 1rem;text-align:center;
cursor:pointer;transition:.2s;background:#fafbff}
.dz:hover,.dz.drag{border-color:var(--brand);background:#eff6ff}
.dz .ic{font-size:2rem}.dz b{display:block;margin-top:.3rem}
.dz span{color:var(--muted);font-size:.85rem}
.tabs{display:flex;gap:.5rem;margin-bottom:.7rem}
.tabs button{border:1px solid var(--line);background:#fff;border-radius:999px;
padding:.35rem .9rem;font-weight:600;font-size:.85rem;cursor:pointer;color:var(--muted)}
.tabs button.on{background:var(--brand);border-color:var(--brand);color:#fff}
.gal{display:grid;grid-template-columns:repeat(4,1fr);gap:.5rem}
.thumb{width:100%;aspect-ratio:1;object-fit:cover;border-radius:10px;cursor:pointer;
border:3px solid transparent;background:#e2e8f0}
.thumb:hover{transform:scale(1.04)}.thumb.sel{border-color:var(--brand)}
.empty{text-align:center;padding:4rem 1rem;color:var(--muted)}
.empty .big{font-size:3.4rem}.empty h4{color:var(--ink);margin:.6rem 0 .3rem}
.loading{display:none;align-items:center;justify-content:center;gap:.8rem;padding:4rem;
color:var(--muted);font-weight:600}
.spin{width:26px;height:26px;border-radius:50%;border:3px solid #dbe4f3;
border-top-color:var(--brand);animation:sp .8s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
.err{display:none;background:#fef2f2;color:#b91c1c;border:1px solid #fecaca;
padding:.8rem 1rem;border-radius:12px;margin-top:1rem}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
figure{margin:0}figure img{width:100%;border-radius:14px;display:block;background:#000}
figcaption{font-size:.8rem;color:var(--muted);margin-top:.4rem;font-weight:600}
.legend{height:8px;border-radius:99px;margin-top:.5rem;
background:linear-gradient(90deg,#1d4ed8,#22d3ee,#facc15,#dc2626)}
.lg{display:flex;justify-content:space-between;font-size:.72rem;color:var(--muted)}
.result{display:flex;gap:1.4rem;align-items:center;margin-top:1.2rem;padding:1.2rem 1.4rem;
border-radius:16px;border:1px solid;animation:up .5s ease}
.result.bad{background:#fef2f2;border-color:#fecaca}
.result.good{background:#f0fdf4;border-color:#bbf7d0}
@keyframes up{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.ringbox{position:relative;width:120px;height:120px;flex:none}
.ringbox div{position:absolute;inset:0;display:grid;place-items:center;text-align:center;
font-weight:800;font-size:1.35rem}.ringbox small{display:block;font-size:.65rem;
color:var(--muted);font-weight:600}
.verdict{font-size:2rem;font-weight:800}.vmsg{color:#475569;font-size:.92rem;margin:.2rem 0 .8rem}
.pbar{height:10px;background:#e2e8f0;border-radius:99px;overflow:hidden}
.pbar i{display:block;height:100%;border-radius:99px;width:0;transition:width .8s ease}
.prow{display:flex;justify-content:space-between;font-size:.8rem;color:var(--muted);margin-top:.35rem}
.chip{display:inline-block;margin-top:.7rem;background:#fff;border:1px solid var(--line);
padding:.2rem .7rem;border-radius:99px;font-size:.78rem;font-weight:600;color:#475569}
section{margin-top:3.4rem}
section>h2{font-size:1.7rem;margin:0 0 .4rem}section>p.sub{color:var(--muted);margin:0 0 1.4rem}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:1.4rem}
.kpi{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.2rem 1.3rem;
box-shadow:0 4px 18px rgba(15,23,42,.05)}
.kpi span{font-size:.72rem;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);font-weight:700}
.kpi b{display:block;font-size:2.1rem;margin:.2rem 0}.kpi em{font-style:normal;color:var(--good);
font-weight:700;font-size:.82rem}
.cmp{margin-bottom:1.1rem}.cmp h5{margin:0 0 .4rem;font-size:.95rem}
.crow{display:flex;align-items:center;gap:.8rem;margin:.28rem 0;font-size:.82rem;color:var(--muted)}
.crow u{text-decoration:none;width:104px}.crow .t{flex:1;height:11px;background:#e9eef7;
border-radius:99px;overflow:hidden}.crow .t i{display:block;height:100%;border-radius:99px}
.crow b{width:42px;text-align:right;color:var(--ink)}
.plots{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem}
.plots img{width:100%;border:1px solid var(--line);border-radius:12px;background:#fff}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem}
.step{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.3rem}
.step i{width:34px;height:34px;border-radius:50%;display:grid;place-items:center;font-style:normal;
font-weight:800;color:#fff;background:linear-gradient(135deg,var(--brand),var(--brand2));margin-bottom:.7rem}
.step b{display:block;margin-bottom:.25rem}.step span{color:var(--muted);font-size:.9rem;line-height:1.5}
.disc{margin-top:3rem;background:#fffbeb;border:1px solid #fde68a;color:#92400e;
border-radius:14px;padding:1rem 1.2rem;font-size:.88rem}
footer{text-align:center;color:var(--muted);font-size:.85rem;padding:1.6rem}
@media(max-width:900px){.grid,.steps,.plots{grid-template-columns:1fr}.kpis{grid-template-columns:1fr 1fr}
.hero h1{font-size:2.2rem}.result{flex-direction:column;text-align:center}}
</style></head><body>
<nav><div class="nav-in"><div class="logo"><b>&#129729;</b>PneumoScan AI</div>
<div><a href="#analyze">Analyze</a><a href="#results">Results</a><a href="#method">Method</a></div></div></nav>

<header class="hero"><div class="hero-in">
<span class="pill">Neural Networks &amp; Deep Learning &middot; Mini Project</span>
<h1>Medical image <span>classification</span> with deep learning</h1>
<p>Case study: pneumonia detection from chest X-rays. Upload a chest X-ray to get an instant
prediction, plus a Grad-CAM heatmap that shows exactly where the model looked.</p>
<div class="stats"><div><b>91.0%</b><span>Test accuracy</span></div>
<div><b>0.967</b><span>ROC-AUC</span></div><div><b>5,863</b><span>X-ray images</span></div>
<div><b>2.26M</b><span>Parameters</span></div></div></div></header>

<main>
<div class="grid" id="analyze">
<div class="card"><h3>1 &middot; Choose model &amp; image</h3>
<div class="lbl">Model</div>
<div class="seg"><button class="on" data-model="mobilenet">MobileNetV2</button>
<button data-model="baseline">Baseline CNN</button></div>
<div class="lbl">Upload chest X-ray</div>
<div class="dz" id="dz"><div class="ic">&#128228;</div><b id="dzt">Drop an image or click to browse</b>
<span>Chest X-ray images only (JPG or PNG)</span></div>
<input type="file" id="file" accept="image/*" hidden>
<div class="lbl">Or try a test-set sample</div>
<div class="tabs"><button class="on" data-cls="NORMAL">Normal</button>
<button data-cls="PNEUMONIA">Pneumonia</button></div>
<div class="gal" id="gal"></div></div>

<div class="card"><h3>2 &middot; Analysis</h3>
<div class="empty" id="empty"><div class="big">&#129729;</div><h4>No image selected yet</h4>
Upload a chest X-ray or click a sample to see the prediction.</div>
<div class="loading" id="load"><div class="spin"></div>Analyzing X-ray&hellip;</div>
<div class="err" id="err"></div>
<div id="out" style="display:none">
<div class="imgs"><figure><img id="img1" alt=""><figcaption>Input X-ray</figcaption></figure>
<figure id="fig2"><img id="img2" alt=""><figcaption>Grad-CAM explanation</figcaption>
<div class="legend"></div><div class="lg"><span>Low influence</span><span>High influence</span></div></figure></div>
<div class="result" id="res">
<div class="ringbox"><svg viewBox="0 0 120 120" width="120" height="120">
<circle cx="60" cy="60" r="52" fill="none" stroke="#e5e9f2" stroke-width="10"/>
<circle id="ring" cx="60" cy="60" r="52" fill="none" stroke-width="10" stroke-linecap="round"
transform="rotate(-90 60 60)" style="stroke-dasharray:0 327;transition:stroke-dasharray .9s ease"/></svg>
<div><span id="conf">0%</span><small>CONFIDENCE</small></div></div>
<div style="flex:1"><div class="verdict" id="verdict"></div><div class="vmsg" id="vmsg"></div>
<div class="pbar"><i id="pfill"></i></div>
<div class="prow"><span>Normal</span><span>P(pneumonia) = <b id="pval"></b></span><span>Pneumonia</span></div>
<span class="chip" id="truth" style="display:none"></span></div></div></div></div></div>

<section id="results"><h2>Model performance</h2>
<p class="sub">Evaluated on 624 unseen test X-rays &middot; MobileNetV2 vs baseline CNN</p>
<div class="kpis">
<div class="kpi"><span>Accuracy</span><b>91.0%</b><em>&#9650; +11.0 pts vs baseline</em></div>
<div class="kpi"><span>ROC-AUC</span><b>0.967</b><em>&#9650; +0.064 vs baseline</em></div>
<div class="kpi"><span>Macro F1</span><b>0.904</b><em>&#9650; +0.142 vs baseline</em></div>
<div class="kpi"><span>Normal recall</span><b>87.2%</b><em>&#9650; +33.8 pts vs baseline</em></div></div>
<div class="card"><div id="cmp"></div></div>
<div class="card" style="margin-top:1.2rem"><h3>MobileNetV2 (transfer learning)</h3><div class="plots">
<img src="/outputs/mobilenet_training_curves.png" alt="" onerror="this.style.display='none'">
<img src="/outputs/mobilenet_confusion_matrix.png" alt="" onerror="this.style.display='none'">
<img src="/outputs/mobilenet_roc.png" alt="" onerror="this.style.display='none'"></div></div>
<div class="card" style="margin-top:1.2rem"><h3>Baseline CNN</h3><div class="plots">
<img src="/outputs/baseline_training_curves.png" alt="" onerror="this.style.display='none'">
<img src="/outputs/baseline_confusion_matrix.png" alt="" onerror="this.style.display='none'">
<img src="/outputs/baseline_roc.png" alt="" onerror="this.style.display='none'"></div></div></section>

<section id="method"><h2>How it works</h2>
<p class="sub">Dataset: 5,863 images &middot; 4,173 training &middot; 1,043 validation &middot; 624 test</p>
<div class="steps">
<div class="step"><i>1</i><b>Data</b><span>Kaggle Chest X-Ray Images: Normal vs Pneumonia.</span></div>
<div class="step"><i>2</i><b>Preprocessing</b><span>Resize to 160&times;160 with augmentation: flip, rotation, zoom, contrast.</span></div>
<div class="step"><i>3</i><b>Models</b><span>Baseline CNN (94K parameters) vs MobileNetV2 (2.26M parameters).</span></div>
<div class="step"><i>4</i><b>Training</b><span>Class weights, early stopping, learning-rate scheduling, fine-tuning the last 30 layers.</span></div>
<div class="step"><i>5</i><b>Evaluation</b><span>Precision, recall, F1, ROC-AUC and confusion matrix on the test set.</span></div>
<div class="step"><i>6</i><b>Explainability</b><span>Grad-CAM heatmaps show which lung regions drive each prediction.</span></div></div></section>

<div class="disc">&#9888;&#65039; Educational project only. Not a medical device and not a substitute for professional
diagnosis. This model works only on chest X-ray images (Normal vs Pneumonia). It was trained on
pediatric chest X-rays from a single source and may not generalize to other images.</div></main>
<footer>PneumoScan AI &middot; Neural Networks &amp; Deep Learning mini project</footer>

<script>
const $=s=>document.querySelector(s),$$=s=>document.querySelectorAll(s);
let model="mobilenet",picked=null;
$$(".seg button").forEach(b=>b.onclick=()=>{$$(".seg button").forEach(x=>x.classList.remove("on"));
b.classList.add("on");model=b.dataset.model;if(picked)run()});
const dz=$("#dz"),inp=$("#file");
dz.onclick=()=>inp.click();
inp.onchange=()=>{if(inp.files[0])choose({file:inp.files[0]})};
["dragover","dragenter"].forEach(e=>dz.addEventListener(e,ev=>{ev.preventDefault();dz.classList.add("drag")}));
["dragleave","drop"].forEach(e=>dz.addEventListener(e,ev=>{ev.preventDefault();dz.classList.remove("drag")}));
dz.addEventListener("drop",ev=>{const f=ev.dataTransfer.files[0];if(f)choose({file:f})});
function choose(p){picked=p;if(p.file){$$(".thumb").forEach(t=>t.classList.remove("sel"));
$("#dzt").textContent=p.file.name}else{$("#dzt").textContent="Drop an image or click to browse"}run()}
async function loadSamples(cls){const names=await(await fetch("/samples/"+cls)).json();
const g=$("#gal");g.innerHTML="";names.slice(0,12).forEach(n=>{const im=document.createElement("img");
im.className="thumb";im.loading="lazy";im.src="/sample/"+cls+"/"+encodeURIComponent(n);
im.onclick=()=>{$$(".thumb").forEach(t=>t.classList.remove("sel"));im.classList.add("sel");
choose({sample:cls+"/"+n})};g.appendChild(im)})}
$$(".tabs button").forEach(b=>b.onclick=()=>{$$(".tabs button").forEach(x=>x.classList.remove("on"));
b.classList.add("on");loadSamples(b.dataset.cls)});
async function run(){
$("#empty").style.display="none";$("#out").style.display="none";$("#err").style.display="none";
$("#load").style.display="flex";
const fd=new FormData();fd.append("model",model);
if(picked.file)fd.append("file",picked.file);else fd.append("sample",picked.sample);
try{const r=await fetch("/predict",{method:"POST",body:fd});const d=await r.json();
if(!r.ok)throw new Error(d.error||"Request failed");render(d)}
catch(e){$("#err").textContent=e.message;$("#err").style.display="block"}
finally{$("#load").style.display="none"}}
function render(d){
const bad=d.label==="PNEUMONIA",col=bad?"#dc2626":"#16a34a",C=2*Math.PI*52;
$("#img1").src=d.original;
if(d.gradcam){$("#img2").src=d.gradcam;$("#fig2").style.display="block"}else $("#fig2").style.display="none";
const v=$("#verdict");v.textContent=(bad?"\u26A0\uFE0F ":"\u2705 ")+d.label;v.style.color=col;
$("#vmsg").textContent=bad?"The model detects patterns consistent with pneumonia.":
"The model finds no pattern consistent with pneumonia.";
$("#res").className="result "+(bad?"bad":"good");
$("#conf").textContent=(d.conf*100).toFixed(1)+"%";
const ring=$("#ring");ring.setAttribute("stroke",col);ring.style.strokeDasharray="0 "+C;
$("#pfill").style.width="0";$("#pfill").style.background=col;$("#pval").textContent=d.prob.toFixed(3);
const t=$("#truth");if(d.truth){t.textContent="Ground truth: "+d.truth;t.style.display="inline-block"}
else t.style.display="none";
$("#out").style.display="block";
requestAnimationFrame(()=>requestAnimationFrame(()=>{ring.style.strokeDasharray=(d.conf*C)+" "+C;
$("#pfill").style.width=(d.prob*100)+"%"}))}
const rows=[["Accuracy (%)",80.0,91.0],["ROC-AUC (x100)",90.3,96.7],["Pneumonia recall (%)",95.9,93.3],
["Normal recall (%)",53.4,87.2],["Macro F1 (x100)",76.2,90.4]];
const bar=(n,v,c)=>`<div class="crow"><u>${n}</u><div class="t"><i style="width:${v}%;background:${c}"></i></div><b>${v.toFixed(1)}</b></div>`;
$("#cmp").innerHTML=rows.map(r=>`<div class="cmp"><h5>${r[0]}</h5>${bar("Baseline CNN",r[1],"#94a3b8")}
${bar("MobileNetV2",r[2],"linear-gradient(90deg,#2563eb,#06b6d4)")}</div>`).join("");
loadSamples("NORMAL");
</script></body></html>"""


if __name__ == "__main__":
    for n in ("mobilenet", "baseline"):
        if os.path.exists(model_path(n)):
            get_model(n)
            print("Loaded model:", n)
    print("\nOpen this in your browser:  http://127.0.0.1:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=False)