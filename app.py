import os
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image
from matplotlib import colormaps

from common import CLASS_NAMES, DATA_DIR, IMG_SIZE, OUT_DIR, model_path

st.set_page_config(page_title="PneumoScan AI", page_icon="🫁", layout="wide")


def html(s):
    st.markdown(" ".join(l.strip() for l in s.splitlines() if l.strip()),
                unsafe_allow_html=True)


html("""
<style>
[data-testid="stToolbar"], #MainMenu, footer {display:none !important;}
.stApp {background:#f1f5f9;}
.block-container {padding-top:1.4rem; padding-bottom:2rem; max-width:1250px;}
.hero {background:linear-gradient(120deg,#0b1220 0%,#1e3a8a 55%,#0ea5e9 100%);
 padding:2.1rem 2.4rem; border-radius:20px; margin-bottom:1.2rem;
 box-shadow:0 10px 30px rgba(14,165,233,.18);}
.hero h1 {margin:0; padding:0; font-size:2.2rem; font-weight:800; color:#fff;}
.hero p {margin:.5rem 0 0; color:#e0f2fe; font-size:1.02rem;}
.badge {display:inline-block; background:rgba(255,255,255,.14);
 border:1px solid rgba(255,255,255,.3); color:#fff; padding:.22rem .75rem;
 border-radius:999px; font-size:.76rem; margin:.9rem .4rem 0 0;}
.stTabs [data-baseweb="tab"] {font-weight:600; font-size:1rem; padding:.6rem 1rem;}
.kpi {background:#fff; border:1px solid #e2e8f0; border-radius:16px;
 padding:1rem 1.2rem; box-shadow:0 1px 3px rgba(15,23,42,.06);}
.kpi .l {font-size:.72rem; color:#64748b; text-transform:uppercase;
 letter-spacing:.06em; font-weight:600;}
.kpi .v {font-size:1.9rem; font-weight:800; color:#0f172a; line-height:1.25;}
.kpi .d {font-size:.8rem; color:#16a34a; font-weight:600;}
.card {background:#fff; border:1px solid #e2e8f0; border-radius:16px;
 padding:1.2rem 1.4rem; box-shadow:0 1px 3px rgba(15,23,42,.06);
 margin-bottom:1rem; color:#0f172a;}
.card h4 {margin:.4rem 0; color:#0f172a;}
.card p {margin:0; color:#475569; font-size:.92rem;}
.step {background:#fff; border:1px solid #e2e8f0; border-radius:16px;
 padding:1rem 1.1rem; min-height:140px; margin-bottom:1rem;
 box-shadow:0 1px 3px rgba(15,23,42,.06);}
.step .n {width:30px; height:30px; border-radius:50%; background:#0ea5e9;
 color:#fff; display:flex; align-items:center; justify-content:center;
 font-weight:700; margin-bottom:.6rem;}
.step b {color:#0f172a;}
.step span {display:block; color:#64748b; font-size:.85rem; margin-top:.25rem;}
.result {border-radius:16px; padding:1.2rem 1.4rem; border:1px solid; margin-top:1rem;}
.result.bad {background:#fef2f2; border-color:#fecaca;}
.result.good {background:#f0fdf4; border-color:#bbf7d0;}
.r-title {font-size:.72rem; letter-spacing:.06em; text-transform:uppercase;
 color:#64748b; font-weight:600;}
.r-label {font-size:1.9rem; font-weight:800; margin:.1rem 0 .3rem;}
.r-row {display:flex; justify-content:space-between; font-size:.85rem;
 color:#475569; margin:.45rem 0 .3rem;}
.r-row b {color:#0f172a;}
.bar-wrap {background:#e2e8f0; border-radius:999px; height:12px; overflow:hidden; flex:1;}
.bar-fill {height:100%; border-radius:999px;}
.legend {height:10px; border-radius:999px; margin-top:.5rem;
 background:linear-gradient(90deg,#1d4ed8,#22d3ee,#facc15,#dc2626);}
.cmp {margin-bottom:1rem;}
.cmp-name {font-weight:700; color:#0f172a; margin-bottom:.3rem;}
.cmp-row {display:flex; align-items:center; gap:.7rem; margin:.25rem 0;
 font-size:.85rem; color:#475569;}
.cmp-m {width:110px;}
.cmp-row b {width:44px; text-align:right; color:#0f172a;}
.disclaimer {background:#fffbeb; border:1px solid #fde68a; color:#92400e;
 border-radius:12px; padding:.7rem 1rem; font-size:.85rem; margin-top:1rem;}
</style>
""")


@st.cache_resource
def load_model(name):
    return keras.models.load_model(model_path(name))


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


def kpi(label, value, delta=""):
    d = f'<div class="d">{delta}</div>' if delta else ""
    return (f'<div class="kpi"><div class="l">{label}</div>'
            f'<div class="v">{value}</div>{d}</div>')


def step(n, title, text):
    return (f'<div class="step"><div class="n">{n}</div><b>{title}</b>'
            f'<span>{text}</span></div>')


def result_card(label, conf, prob):
    bad = label == "PNEUMONIA"
    color = "#dc2626" if bad else "#16a34a"
    icon = "⚠️" if bad else "✅"
    cls = "bad" if bad else "good"
    html(f"""
    <div class="result {cls}">
      <div class="r-title">Model prediction</div>
      <div class="r-label" style="color:{color}">{icon} {label}</div>
      <div class="r-row"><span>Confidence</span><b>{conf:.1%}</b></div>
      <div class="bar-wrap"><div class="bar-fill"
        style="width:{prob * 100:.1f}%;background:{color}"></div></div>
      <div class="r-row"><span>Normal</span>
        <span>P(pneumonia) = {prob:.3f}</span><span>Pneumonia</span></div>
    </div>""")


def compare_bars(rows):
    out = '<div class="card">'
    for name, a, b in rows:
        out += (f'<div class="cmp"><div class="cmp-name">{name}</div>'
                f'<div class="cmp-row"><span class="cmp-m">Baseline CNN</span>'
                f'<div class="bar-wrap"><div class="bar-fill" '
                f'style="width:{a}%;background:#94a3b8"></div></div><b>{a:.1f}</b></div>'
                f'<div class="cmp-row"><span class="cmp-m">MobileNetV2</span>'
                f'<div class="bar-wrap"><div class="bar-fill" '
                f'style="width:{b}%;background:#0ea5e9"></div></div><b>{b:.1f}</b></div>'
                f'</div>')
    html(out + "</div>")


# ------------------------------------------------------------------ header
html("""
<div class="hero">
  <h1>🫁 PneumoScan AI</h1>
  <p>Deep-learning chest X-ray classification with explainable AI (Grad-CAM)</p>
  <span class="badge">Neural Networks &amp; Deep Learning</span>
  <span class="badge">TensorFlow / Keras</span>
  <span class="badge">MobileNetV2 · Transfer Learning</span>
  <span class="badge">Accuracy 91.0%</span>
</div>
""")

tab1, tab2, tab3 = st.tabs(["🔍 Analyze X-ray", "📊 Performance", "🧠 How it works"])

# ------------------------------------------------------------ Analyze tab
with tab1:
    left, right = st.columns([1, 1.7], gap="large")
    have_pred = False

    with left:
        with st.container(border=True):
            st.markdown("**1 · Choose model**")
            choice = st.radio("Model",
                              ["MobileNetV2 (transfer learning)", "Baseline CNN"],
                              label_visibility="collapsed")
            mname = "mobilenet" if choice.startswith("Mobile") else "baseline"

            st.markdown("**2 · Select an X-ray**")
            src = st.radio("Source", ["Upload image", "Test-set sample"],
                           horizontal=True, label_visibility="collapsed")
            file, true_label = None, None
            if src == "Upload image":
                file = st.file_uploader("X-ray", type=["jpg", "jpeg", "png"],
                                        label_visibility="collapsed")
            else:
                cls = st.selectbox("True class of the sample", CLASS_NAMES)
                folder = os.path.join(DATA_DIR, "test", cls)
                if os.path.isdir(folder):
                    names = sorted(os.listdir(folder))[:60]
                    pick = st.selectbox("Image", names)
                    file = os.path.join(folder, pick)
                    true_label = cls
                else:
                    st.warning(f"Folder not found: {folder}")

        if file is not None:
            if not os.path.exists(model_path(mname)):
                st.error(f"Model file not found: {model_path(mname)}")
            else:
                model = load_model(mname)
                img = Image.open(file).convert("RGB").resize(IMG_SIZE)
                arr = np.asarray(img, dtype="float32")[None, ...]
                prob = float(model.predict(arr, verbose=0)[0][0])
                label = CLASS_NAMES[int(prob > 0.5)]
                conf = prob if prob > 0.5 else 1 - prob
                have_pred = True
                result_card(label, conf, prob)
                if true_label:
                    st.caption(f"Ground-truth label of this sample: **{true_label}**")

    with right:
        if not have_pred:
            html("""
            <div class="card" style="text-align:center; padding:3.5rem 1rem;">
              <div style="font-size:3.2rem">🫁</div>
              <h4>No image selected yet</h4>
              <p>Upload a chest X-ray or pick a test-set sample to see the
              prediction and the Grad-CAM explanation.</p>
            </div>""")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Input X-ray**")
                st.image(img, width=330)
            with c2:
                if mname == "mobilenet":
                    st.markdown("**Grad-CAM explanation**")
                    st.image(overlay(img, gradcam(model, arr)), width=330)
                    html("""<div class="legend"></div>
                    <div class="r-row"><span>Low influence</span>
                    <span>High influence</span></div>""")
                else:
                    st.info("Grad-CAM is available for the MobileNetV2 model.")

# -------------------------------------------------------- Performance tab
with tab2:
    st.markdown("#### MobileNetV2 vs Baseline CNN · test set (624 images)")
    k = st.columns(4)
    k[0].markdown(kpi("Accuracy", "91.0%", "▲ +11.0 pts vs baseline"),
                  unsafe_allow_html=True)
    k[1].markdown(kpi("ROC-AUC", "0.967", "▲ +0.064 vs baseline"),
                  unsafe_allow_html=True)
    k[2].markdown(kpi("Macro F1", "0.904", "▲ +0.142 vs baseline"),
                  unsafe_allow_html=True)
    k[3].markdown(kpi("Normal recall", "87.2%", "▲ +33.8 pts vs baseline"),
                  unsafe_allow_html=True)
    st.write("")

    compare_bars([
        ("Accuracy (%)", 80.0, 91.0),
        ("ROC-AUC (x100)", 90.3, 96.7),
        ("Pneumonia recall (%)", 95.9, 93.3),
        ("Normal recall (%)", 53.4, 87.2),
        ("Macro F1 (x100)", 76.2, 90.4),
    ])

    st.markdown("#### Training curves, confusion matrices and ROC curves")
    sub = st.tabs(["MobileNetV2", "Baseline CNN"])
    for t, key in zip(sub, ["mobilenet", "baseline"]):
        with t:
            cols = st.columns(3)
            for col, suffix, cap in zip(
                    cols,
                    ["training_curves", "confusion_matrix", "roc"],
                    ["Training curves", "Confusion matrix", "ROC curve"]):
                p = f"{OUT_DIR}/{key}_{suffix}.png"
                if os.path.exists(p):
                    col.image(p, caption=cap)

# ----------------------------------------------------------- How it works
with tab3:
    d = st.columns(4)
    d[0].markdown(kpi("Total images", "5,863"), unsafe_allow_html=True)
    d[1].markdown(kpi("Training", "4,173"), unsafe_allow_html=True)
    d[2].markdown(kpi("Validation", "1,043"), unsafe_allow_html=True)
    d[3].markdown(kpi("Test", "624"), unsafe_allow_html=True)
    st.write("")

    steps = [
        ("1", "Data", "Kaggle Chest X-Ray Images: Normal vs Pneumonia"),
        ("2", "Preprocessing", "Resize to 160x160, augmentation: flip, rotation, zoom, contrast"),
        ("3", "Models", "Baseline CNN (94K parameters) vs MobileNetV2 (2.26M parameters)"),
        ("4", "Training", "Class weights, early stopping, LR scheduling, fine-tuning the last 30 layers"),
        ("5", "Evaluation", "Precision, recall, F1, ROC-AUC and confusion matrix on 624 test images"),
        ("6", "Explainability", "Grad-CAM heatmaps show which lung regions drive each prediction"),
    ]
    for row in range(2):
        cols = st.columns(3)
        for col, s in zip(cols, steps[row * 3: row * 3 + 3]):
            col.markdown(step(*s), unsafe_allow_html=True)

html("""
<div class="disclaimer">
  ⚠️ Educational project only. Not a medical device and not a substitute for
  professional diagnosis. The model was trained on pediatric chest X-rays from
  a single source and may not generalize to other images.
</div>
""")