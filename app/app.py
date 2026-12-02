"""
BI-RADS Assessment Assistant - research prototype (thesis demo).
Hybrid model: Pirsoltan et al.'s token-fusion framework on frozen MedSigLIP,
with our modifications and a DINOv2-guided fusion token, averaged with a
fine-tuned DINOv2 (seed 42). Runs locally on CPU.
"""
import io, os, time
import numpy as np, pandas as pd, streamlit as st, altair as alt
from PIL import Image

st.set_page_config(page_title="BI-RADS Assessment Assistant", page_icon="⚕", layout="wide")

# ------------------------------------------------------------------ style
CLASS_INFO = [
    ("BI-RADS 1", "Negative", "#16A34A", "No findings. Routine screening."),
    ("BI-RADS 2", "Benign", "#0D9488", "Definitely benign finding. Routine screening."),
    ("BI-RADS 3", "Probably benign", "#D97706", "Likelihood of malignancy at most 2%. Short-interval follow-up."),
    ("BI-RADS 4", "Suspicious", "#EA580C", "Likelihood of malignancy above 2% and below 95%. Tissue diagnosis considered."),
    ("BI-RADS 5", "Highly suggestive of malignancy", "#DC2626", "Likelihood of malignancy at least 95%. Tissue diagnosis."),
]
st.markdown("""
<style>
  .block-container {padding-top: 1.2rem; max-width: 1250px;}
  .hero {background: linear-gradient(120deg, #0F766E 0%, #0E7490 55%, #1E40AF 100%);
         border-radius: 16px; padding: 22px 28px; color: white; margin-bottom: 14px;}
  .hero h1 {font-size: 1.75rem; margin: 0 0 4px 0; color: white; font-weight: 700;}
  .hero p {margin: 0; opacity: .92; font-size: .98rem;}
  .disclaimer {background: #FEF3C7; border: 1px solid #FCD34D; color: #78350F; border-radius: 10px;
               padding: 9px 14px; font-size: .88rem; margin-bottom: 16px;}
  .card {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 18px 20px;
         box-shadow: 0 1px 3px rgba(15,23,42,.06); margin-bottom: 14px;}
  .card h4 {margin: 0 0 10px 0; color: #0F172A; font-size: 1.02rem;}
  .result {border-radius: 16px; padding: 22px 24px; color: white; margin-bottom: 14px;
           box-shadow: 0 4px 14px rgba(15,23,42,.12);}
  .result .label {font-size: .85rem; letter-spacing: .08em; text-transform: uppercase; opacity: .9;}
  .result .cat {font-size: 2.3rem; font-weight: 800; line-height: 1.1; margin-top: 4px;}
  .result .name {font-size: 1.15rem; font-weight: 600; margin-top: 2px;}
  .result .conf {margin-top: 10px; font-size: .95rem; opacity: .95;}
  .pill {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600;
         background: #E0F2F1; color: #0F766E; margin-right: 6px;}
  .muted {color: #64748B; font-size: .88rem;}
  .step {display:flex; gap:12px; align-items:flex-start; margin-bottom:10px;}
  .num {background:#0F766E; color:white; border-radius:999px; min-width:26px; height:26px;
        display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.85rem;}
  .sec {font-weight: 700; color: #0F172A; font-size: 1.02rem; margin-bottom: 4px;}
  .mini {background: #F8FAFC; border-radius: 10px; padding: 10px 14px;}
  .mini-cat {font-size: 1.5rem; font-weight: 800; margin: 2px 0;}
  div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px !important; box-shadow: 0 1px 3px rgba(15,23,42,.06);}
  [data-testid="stToolbar"], [data-testid="stAppDeployButton"], [data-testid="stHeaderActionElements"] {display: none !important;}
  .pill {margin-bottom: 6px;}
  div[data-testid="stFileUploader"] section {border: 2px dashed #94A3B8; background: #F8FAFC; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>BI-RADS Assessment Assistant</h1>
  <p>Dual-view mammography classification &nbsp;·&nbsp; hybrid MedSigLIP + DINOv2 vision transformer</p>
</div>
<div class="disclaimer"><b>Research prototype.</b> Not a medical device and not for clinical diagnosis.
Results are for demonstration of a thesis model only.</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ model
def _secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)

@st.cache_resource(show_spinner=False)
def load_model():
    import birads_model as bm
    wdir = _secret("WEIGHTS_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
    missing = [f for f in bm.WEIGHT_FILES if not os.path.exists(os.path.join(wdir, f))]
    if missing:
        raise FileNotFoundError(f"Missing weight files in '{wdir}': {', '.join(missing)}")
    t0 = time.time()
    m = bm.HybridBIRADS(weights_dir=wdir, hf_token=_secret("HF_TOKEN"), threads=os.cpu_count())
    return m, time.time() - t0

with st.sidebar:
    st.markdown("### Model status")
    try:
        with st.spinner("Loading model (first start can take a few minutes)..."):
            model, load_s = load_model()
        st.success(f"Hybrid model ready ({load_s:.0f} s load)")
    except Exception as e:
        model = None
        st.error(f"Model not loaded: {e}")
    st.markdown("### Display")
    show_branches = st.toggle("Show each branch's prediction", value=True)
    show_prep = st.toggle("Show preprocessed inputs", value=True)
    st.markdown("### About")
    st.markdown('<span class="pill">5-class BI-RADS</span><span class="pill">CC + MLO</span>'
                '<span class="pill">VinDr-Mammo</span>', unsafe_allow_html=True)
    st.caption("Images are processed in memory on this computer and are not stored.")

tab_an, tab_model, tab_how = st.tabs(["Analyze", "Model & results", "How it works"])

# ------------------------------------------------------------------ analyze
import birads_model as bm

def read_upload(f):
    return bm.decode_image(f.getvalue(), f.name)

def thumb(arr, h=260):
    im = Image.fromarray(bm.to_uint8(arr))
    w = int(im.width * h / im.height)
    return im.resize((max(w, 1), h))

with tab_an:
    c_in, c_out = st.columns([5, 7], gap="large")
    with c_in:
        with st.container(border=True):
            st.markdown('<div class="sec">① &nbsp;Upload both views of one breast</div>'
                        '<div class="muted">PNG, JPG or DICOM · craniocaudal (CC) and mediolateral oblique (MLO)</div>',
                        unsafe_allow_html=True)
            u1, u2 = st.columns(2)
            cc_file = u1.file_uploader("CC view", type=["png", "jpg", "jpeg", "dcm", "dicom"], key="cc")
            mlo_file = u2.file_uploader("MLO view", type=["png", "jpg", "jpeg", "dcm", "dicom"], key="mlo")
            cc_img = mlo_img = None
            try:
                if cc_file: cc_img = read_upload(cc_file); u1.image(thumb(cc_img, 220), caption="CC", width="stretch")
                if mlo_file: mlo_img = read_upload(mlo_file); u2.image(thumb(mlo_img, 220), caption="MLO", width="stretch")
            except Exception as e:
                st.error(f"Could not read an image: {e}")
        with st.container(border=True):
            st.markdown('<div class="sec">② &nbsp;Breast side</div>', unsafe_allow_html=True)
            side = st.radio("Breast side", ["Left", "Right"], horizontal=True, label_visibility="collapsed")
        ready = model is not None and cc_img is not None and mlo_img is not None
        if cc_file and mlo_file and cc_file.getvalue() == mlo_file.getvalue():
            st.warning("The CC and MLO files are identical. Please upload two different views.")
            ready = False
        run = st.button("Analyze", type="primary", width="stretch", disabled=not ready)
        if not ready and model is not None:
            st.caption("Upload both views to enable analysis.")
        if run:
            with st.spinner("Analyzing both views on CPU..."):
                st.session_state["result"] = model.predict(cc_img, mlo_img, "L" if side == "Left" else "R")
                st.session_state["meta"] = dict(cc=cc_file.name, mlo=mlo_file.name, side=side)

    with c_out:
        res = st.session_state.get("result")
        if res is None:
            with st.container(border=True):
                st.markdown('<div class="sec">Result</div><div class="muted">Upload a CC and an MLO image, choose the side '
                            'and press <b>Analyze</b>. The predicted BI-RADS category, the probability of each category '
                            'and the model details will appear here.</div>', unsafe_allow_html=True)
                st.markdown("".join(f'<span class="pill" style="background:{c[2]}1A;color:{c[2]}">{c[0]} · {c[1]}</span>'
                                    for c in CLASS_INFO), unsafe_allow_html=True)
        else:
            k = res["pred"]; code, name, color, _ = CLASS_INFO[k]
            st.markdown(f"""<div class="result" style="background: linear-gradient(135deg, {color} 0%, {color}DD 100%);">
                <div class="label">Model assessment</div><div class="cat">{code}</div><div class="name">{name}</div>
                <div class="conf">Probability {res['confidence']*100:.0f}% &nbsp;·&nbsp; {st.session_state['meta']['side']} breast
                &nbsp;·&nbsp; analysed in {res['seconds']:.1f} s</div></div>""", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown('<div class="sec">Probability of each category</div>', unsafe_allow_html=True)
                df = pd.DataFrame({"Category": [c[0] for c in CLASS_INFO], "Probability": res["probs"],
                                   "Color": [c[2] for c in CLASS_INFO]})
                chart = (alt.Chart(df).mark_bar(cornerRadiusEnd=6, height=24).encode(
                            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None, grid=False)),
                            y=alt.Y("Category:N", sort=None, title=None),
                            color=alt.Color("Color:N", scale=None),
                            opacity=alt.condition(alt.datum.Category == code, alt.value(1.0), alt.value(0.4)),
                            tooltip=[alt.Tooltip("Category"), alt.Tooltip("Probability", format=".1%")])
                         + alt.Chart(df).mark_text(align="left", dx=6, color="#0F172A").encode(
                            x="Probability:Q", y=alt.Y("Category:N", sort=None), text=alt.Text("Probability:Q", format=".0%"))
                         ).properties(height=190).configure_view(strokeWidth=0)
                st.altair_chart(chart, width="stretch")
            if show_branches:
                with st.container(border=True):
                    st.markdown('<div class="sec">How each branch voted</div>', unsafe_allow_html=True)
                    bc = st.columns(2)
                    for col, title, pr in ((bc[0], "MedSigLIP branch (their framework + our token)", res["probs_token_m1"]),
                                           (bc[1], "DINOv2 branch", res["probs_b0"])):
                        j = int(pr.argmax()); cc_ = CLASS_INFO[j][2]
                        col.markdown(f'<div class="mini" style="border-left:5px solid {cc_}"><div class="muted">{title}</div>'
                                     f'<div class="mini-cat" style="color:{cc_}">{CLASS_INFO[j][0]}</div>'
                                     f'<div class="muted">{CLASS_INFO[j][1]} · {pr.max()*100:.0f}%</div></div>',
                                     unsafe_allow_html=True)
                    if int(res["probs_token_m1"].argmax()) != int(res["probs_b0"].argmax()):
                        st.caption("The branches disagree; the final assessment averages their probabilities.")
            if show_prep:
                with st.container(border=True):
                    st.markdown('<div class="sec">Preprocessed model inputs</div><div class="muted">MedSigLIP: breast crop + '
                                'CLAHE, 588×364 · DINOv2: CLAHE, 742×448</div>', unsafe_allow_html=True)
                    p = res["previews"]; q = st.columns(4)
                    for col, key, cap in zip(q, ["cc_med", "mlo_med", "cc_dino", "mlo_dino"],
                                             ["CC · MedSigLIP", "MLO · MedSigLIP", "CC · DINOv2", "MLO · DINOv2"]):
                        col.image(thumb(p[key], 180), caption=cap, width="stretch")
            with st.expander("What the categories mean (ACR BI-RADS definitions)"):
                st.table(pd.DataFrame([(c, n, d) for c, n, _, d in CLASS_INFO],
                                      columns=["Category", "Name", "Standard definition"]).set_index("Category"))
            out = pd.DataFrame({"category": [c[0] for c in CLASS_INFO], "hybrid": res["probs"],
                                "medsiglip_branch": res["probs_token_m1"], "dinov2_branch": res["probs_b0"]})
            st.download_button("Download result (CSV)", out.to_csv(index=False).encode(), "birads_result.csv",
                               "text/csv", width="stretch")

# ------------------------------------------------------------------ model tab
with tab_model:
    st.markdown('<div class="card"><div class="sec">The hybrid model</div>'
                'Two vision transformers read the same CC and MLO pair. '
                '<b>Branch 1</b> is the published token-based dual-view fusion framework (Pirsoltan et al., 2026) on a frozen '
                'MedSigLIP encoder, with our modifications: aspect-preserving 588×364 input, augmentation and adjusted learning '
                'rates, plus a <b>DINOv2-guided fusion token</b> that lets DINOv2 steer where MedSigLIP attends. '
                '<b>Branch 2</b> is a fully fine-tuned DINOv2 ViT-S/14. The final prediction averages both branches.</div>',
                unsafe_allow_html=True)
    st.markdown("**Official VinDr-Mammo test set (2,000 breasts)**")
    st.table(pd.DataFrame([
        ["Pirsoltan et al. (published)", "0.504", "0.809"],
        ["Their model, our reproduction", "0.457", "0.760"],
        ["M1: their model + our modifications", "0.494", "0.803"],
        ["DINOv2 alone", "0.534", "0.823"],
        ["Hybrid (ours), mean of 3 seeds", "0.536", "0.833"],
        ["Hybrid, seed 42 (the model in this app)", "0.542", "0.830"],
    ], columns=["Model", "Macro-F1", "Macro AUC"]).set_index("Model"))
    st.caption("This app runs a single model (seed 42) on CPU. Test results were computed once, before this app was built.")

# ------------------------------------------------------------------ how it works
with tab_how:
    steps = [
        ("Upload", "A craniocaudal (CC) and a mediolateral oblique (MLO) image of the same breast, and its side."),
        ("Preprocess", "Contrast enhancement (CLAHE). For MedSigLIP: right breasts mirrored, breast region cropped, resized to 588×364. For DINOv2: resized to 742×448."),
        ("Two branches", "MedSigLIP with prompts and cross-view fusion tokens; a DINOv2-guided token links the two models. DINOv2 classifies the pair on its own."),
        ("Combine", "The two branches' probabilities for BI-RADS 1–5 are averaged; the highest is the assessment."),
    ]
    for i, (t, d) in enumerate(steps, 1):
        st.markdown(f'<div class="step"><div class="num">{i}</div><div><b>{t}</b><br><span class="muted">{d}</span></div></div>',
                    unsafe_allow_html=True)
