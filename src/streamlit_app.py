# src/streamlit_app.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import streamlit as st
from PIL import Image
from src.utils import predict_topk, find_pesticide_safe, load_model_and_mapping

st.set_page_config(page_title="PEARL - Pest Detection", layout="centered")

# Load model mapping
try:
    _, idx_to_class = load_model_and_mapping()
except Exception as e:
    idx_to_class = {}
    st.error("Model or class mapping not found. Make sure models/ and processed_data/class_mapping.json exist.")
    st.stop()

# Modern grassy UI with beautiful contrast
PAGE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Inter:wght@400;500&display=swap');

:root {
  --grass-dark: #2d5016;
  --grass-med: #4a7c2d;
  --grass-light: #6b9d4a;
  --grass-pale: #a8c88b;
  --earth-brown: #8b6f47;
  --sky-blue: #87ceeb;
  --cream: #faf8f3;
  --white: #ffffff;
  --shadow: rgba(45, 80, 22, 0.15);
  --shadow-heavy: rgba(45, 80, 22, 0.25);
}

* {
  font-family: 'Inter', sans-serif;
}

/* Main background - grassy meadow gradient */
[data-testid="stAppViewContainer"] {
  background: linear-gradient(180deg, 
    #e8f5dc 0%, 
    #d4efc1 25%,
    #c1e8a8 50%, 
    #b5e096 75%,
    #a8d884 100%);
  background-attachment: fixed;
}

/* Hide Streamlit elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Grass blade decorations */
.grass-decoration {
  position: fixed;
  bottom: 0;
  left: 0;
  right: 0;
  height: 120px;
  background: linear-gradient(to top, 
    rgba(74, 124, 45, 0.4) 0%,
    rgba(74, 124, 45, 0.2) 50%,
    transparent 100%);
  pointer-events: none;
  z-index: 0;
}

/* Grass blades SVG */
.grass-blade {
  position: fixed;
  bottom: 0;
  opacity: 0.3;
  pointer-events: none;
}

/* Header with logo */
.header {
  background: linear-gradient(135deg, var(--grass-dark) 0%, var(--grass-med) 100%);
  color: var(--cream);
  padding: 32px 40px;
  border-radius: 0 0 40px 40px;
  margin: -80px -40px 40px -40px;
  box-shadow: 0 8px 32px var(--shadow-heavy);
  position: relative;
  overflow: hidden;
}

.header::before {
  content: '';
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="40" fill="none" stroke="rgba(255,255,255,0.05)" stroke-width="0.5"/></svg>');
  background-size: 60px;
  opacity: 0.4;
}

.header-content {
  position: relative;
  z-index: 2;
  text-align: center;
}

.logo-container {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 16px;
  margin-bottom: 12px;
}

.logo {
  font-size: 52px;
  font-family: 'Poppins', sans-serif;
  font-weight: 700;
  letter-spacing: 2px;
  color: var(--cream);
  text-shadow: 2px 2px 8px rgba(0,0,0,0.2);
}

.logo-accent {
  color: var(--grass-pale);
}

.tagline {
  font-size: 16px;
  font-weight: 500;
  color: var(--grass-pale);
  letter-spacing: 3px;
  margin: 0;
  text-transform: uppercase;
}

.subtitle {
  font-size: 15px;
  color: rgba(250, 248, 243, 0.85);
  margin: 12px auto 0 auto;
  max-width: 600px;
  line-height: 1.6;
}

/* Main content card */
.main-card {
  background: var(--white);
  border-radius: 28px;
  padding: 36px;
  margin: 24px 0;
  box-shadow: 0 12px 40px var(--shadow);
  border: 1px solid rgba(107, 157, 74, 0.2);
  position: relative;
  overflow: hidden;
}

.main-card::before {
  content: '';
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 4px;
  background: linear-gradient(90deg, var(--grass-med), var(--grass-light), var(--grass-pale));
}

/* Section titles */
.section-title {
  font-family: 'Poppins', sans-serif;
  font-size: 22px;
  font-weight: 600;
  color: var(--grass-dark);
  margin: 28px 0 16px 0;
  display: flex;
  align-items: center;
  gap: 10px;
}

.section-title::before {
  content: '';
  width: 4px;
  height: 24px;
  background: linear-gradient(180deg, var(--grass-med), var(--grass-light));
  border-radius: 2px;
}

/* Upload area */
.upload-zone {
  background: linear-gradient(135deg, #f8fdf5 0%, #f0f9ec 100%);
  border: 2px dashed var(--grass-light);
  border-radius: 20px;
  padding: 48px 24px;
  text-align: center;
  margin: 20px 0;
  transition: all 0.3s ease;
}

.upload-zone:hover {
  border-color: var(--grass-med);
  background: linear-gradient(135deg, #f5fcf0 0%, #ecf7e4 100%);
  transform: translateY(-2px);
  box-shadow: 0 8px 24px var(--shadow);
}

/* Prediction items */
.pred-item {
  background: linear-gradient(135deg, #f8fdf5 0%, #f3faf0 100%);
  border-radius: 16px;
  padding: 18px 20px;
  margin: 14px 0;
  border-left: 5px solid var(--grass-light);
  box-shadow: 0 4px 12px rgba(74, 124, 45, 0.08);
  transition: all 0.3s ease;
}

.pred-item:hover {
  transform: translateX(8px);
  box-shadow: 0 6px 20px rgba(74, 124, 45, 0.15);
  border-left-color: var(--grass-med);
}

.pred-rank {
  display: inline-block;
  background: var(--grass-med);
  color: white;
  font-weight: 600;
  font-size: 14px;
  padding: 4px 12px;
  border-radius: 12px;
  margin-right: 10px;
}

.pred-name {
  font-weight: 600;
  font-size: 17px;
  color: var(--grass-dark);
  margin: 8px 0 6px 0;
}

.pred-confidence {
  font-size: 14px;
  color: var(--earth-brown);
  font-weight: 500;
  margin-bottom: 10px;
}

/* Progress bar */
.progress-container {
  height: 8px;
  background: rgba(168, 200, 139, 0.3);
  border-radius: 10px;
  overflow: hidden;
  margin-top: 8px;
}

.progress-bar {
  height: 100%;
  background: linear-gradient(90deg, var(--grass-light) 0%, var(--grass-med) 100%);
  border-radius: 10px;
  transition: width 0.6s cubic-bezier(0.4, 0, 0.2, 1);
  box-shadow: 0 2px 8px rgba(74, 124, 45, 0.3);
}

/* Alert boxes */
.alert-success {
  background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
  border-left: 4px solid #4caf50;
  padding: 16px 20px;
  border-radius: 12px;
  margin: 16px 0;
  color: #2e7d32;
  font-weight: 500;
}

.alert-warning {
  background: linear-gradient(135deg, #fff8e1 0%, #ffecb3 100%);
  border-left: 4px solid #ffa726;
  padding: 16px 20px;
  border-radius: 12px;
  margin: 16px 0;
  color: #e65100;
  font-weight: 500;
}

.alert-info {
  background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
  border-left: 4px solid #42a5f5;
  padding: 16px 20px;
  border-radius: 12px;
  margin: 16px 0;
  color: #1565c0;
  font-weight: 500;
}

/* Pesticide recommendation */
.rec-card {
  background: linear-gradient(135deg, #fffef8 0%, #fdfcf5 100%);
  border-radius: 16px;
  padding: 20px;
  margin: 12px 0;
  border: 2px solid var(--grass-pale);
  box-shadow: 0 6px 20px rgba(139, 111, 71, 0.1);
}

.rec-item {
  padding: 12px 0;
  border-bottom: 1px solid rgba(168, 200, 139, 0.3);
  display: flex;
  align-items: baseline;
  gap: 12px;
}

.rec-item:last-child {
  border-bottom: none;
}

.rec-label {
  font-weight: 700;
  color: var(--grass-dark);
  min-width: 200px;
  font-size: 15px;
}

.rec-value {
  color: #2d5016;
  font-size: 15px;
  line-height: 1.6;
  flex: 1;
  font-weight: 500;
}

/* ============================================
   SIDEBAR STYLING - FIXED FOR VISIBILITY
   ============================================ */

/* Sidebar background */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, var(--grass-dark) 0%, var(--grass-med) 100%) !important;
}

/* Sidebar content wrapper */
[data-testid="stSidebar"] > div:first-child {
  background: linear-gradient(180deg, var(--grass-dark) 0%, var(--grass-med) 100%) !important;
}

/* ALL sidebar text - make it light colored */
[data-testid="stSidebar"] * {
  color: var(--cream) !important;
}

/* Sidebar labels */
[data-testid="stSidebar"] label {
  color: var(--cream) !important;
  font-weight: 600 !important;
  font-size: 15px !important;
}

/* Slider labels and values */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] div {
  color: var(--cream) !important;
}

/* Slider value display */
[data-testid="stSidebar"] [data-baseweb="slider"] > div > div > div {
  color: var(--cream) !important;
  font-weight: 600 !important;
}

/* Slider track (thumb/handle) */
[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
  background-color: #ff8c42 !important;
  box-shadow: 0 2px 8px rgba(255, 140, 66, 0.4) !important;
}

/* Slider rail (unfilled part) */
[data-testid="stSidebar"] [data-baseweb="slider"] > div > div {
  background-color: rgba(255, 140, 66, 0.2) !important;
}

/* Slider filled portion (before thumb) */
[data-testid="stSidebar"] [data-baseweb="slider"] > div > div > div:first-child {
  background-color: #ff8c42 !important;
  box-shadow: 0 2px 6px rgba(255, 140, 66, 0.3) !important;
}

/* Numeric input in sliders */
[data-testid="stSidebar"] input[type="number"] {
  color: var(--grass-dark) !important;
  background-color: var(--cream) !important;
  border: 2px solid var(--grass-pale) !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
}

/* Make sure widget labels are visible */
[data-testid="stSidebar"] .row-widget label {
  color: var(--cream) !important;
  font-weight: 600 !important;
}

/* Sidebar headers */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  color: var(--cream) !important;
}

/* Force sidebar toggle button to be visible and styled */
[data-testid="collapsedControl"] {
  display: flex !important;
  visibility: visible !important;
  opacity: 1 !important;
  background: linear-gradient(135deg, #ff8c42 0%, #ff6b35 100%) !important;
  padding: 12px 8px !important;
  border-radius: 0 16px 16px 0 !important;
  box-shadow: 3px 3px 12px rgba(255, 140, 66, 0.5) !important;
  position: fixed !important;
  left: 0 !important;
  top: 50% !important;
  transform: translateY(-50%) !important;
  z-index: 999999 !important;
  cursor: pointer !important;
}

[data-testid="collapsedControl"]:hover {
  background: linear-gradient(135deg, #ff6b35 0%, #ff5722 100%) !important;
  box-shadow: 3px 3px 16px rgba(255, 140, 66, 0.7) !important;
  transform: translateY(-50%) translateX(3px) !important;
}

[data-testid="collapsedControl"] svg {
  color: white !important;
  fill: white !important;
  width: 24px !important;
  height: 24px !important;
}

/* Sidebar close button when open */
[data-testid="stSidebar"] [data-testid="baseButton-header"] {
  color: var(--cream) !important;
  opacity: 1 !important;
  visibility: visible !important;
}

[data-testid="stSidebar"] [data-testid="baseButton-header"]:hover {
  background-color: rgba(255, 255, 255, 0.15) !important;
}

[data-testid="stSidebar"] [data-testid="baseButton-header"] svg {
  color: var(--cream) !important;
  fill: var(--cream) !important;
}

/* Remove extra spacing/boxes */
.block-container {
  padding-top: 2rem !important;
}

/* Leaf decorations */
.leaf-icon {
  display: inline-block;
  color: var(--grass-light);
  font-size: 24px;
  animation: sway 3s ease-in-out infinite;
}

@keyframes sway {
  0%, 100% { transform: rotate(-5deg); }
  50% { transform: rotate(5deg); }
}

/* Grass blades animation */
@keyframes grow {
  0% { transform: scaleY(0.8) translateY(10px); }
  50% { transform: scaleY(1.1) translateY(-5px); }
  100% { transform: scaleY(0.8) translateY(10px); }
}

.grass-blade-1 { animation: grow 4s ease-in-out infinite; }
.grass-blade-2 { animation: grow 5s ease-in-out infinite 1s; }
.grass-blade-3 { animation: grow 6s ease-in-out infinite 2s; }

/* Make uploaded image pretty */
[data-testid="stImage"] img {
  border-radius: 20px;
  box-shadow: 0 8px 28px var(--shadow);
  border: 3px solid var(--grass-pale);
}

/* Buttons */
.stButton button {
  background: linear-gradient(135deg, var(--grass-med) 0%, var(--grass-light) 100%);
  color: white;
  border: none;
  border-radius: 12px;
  padding: 12px 28px;
  font-weight: 600;
  font-size: 15px;
  box-shadow: 0 4px 16px var(--shadow);
  transition: all 0.3s ease;
}

.stButton button:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 24px var(--shadow-heavy);
  background: linear-gradient(135deg, var(--grass-dark) 0%, var(--grass-med) 100%);
}

/* Fix file uploader appearance */
[data-testid="stFileUploader"] section {
  background: linear-gradient(135deg, #f8fdf5 0%, #f0f9ec 100%) !important;
  border: 2px dashed var(--grass-light) !important;
  border-radius: 12px !important;
}

[data-testid="stFileUploader"] section:hover {
  border-color: var(--grass-med) !important;
  background: linear-gradient(135deg, #f5fcf0 0%, #ecf7e4 100%) !important;
}

[data-testid="stFileUploader"] div[data-testid="stMarkdownContainer"] p {
  color: #1a3a0d !important;
  font-weight: 600 !important;
}

[data-testid="stFileUploader"] button {
  background: var(--grass-med) !important;
  color: white !important;
  border: none !important;
  font-weight: 600 !important;
}

/* Browse files button text */
[data-testid="stFileUploader"] button span {
  color: white !important;
}

[data-testid="stFileUploader"] label {
  color: var(--grass-dark) !important;
  font-weight: 600 !important;
}

/* File uploader section text - but NOT button text */
[data-testid="stFileUploader"] section > div span:not(button span) {
  color: var(--grass-dark) !important;
  font-weight: 600 !important;
}

[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section [class*="small"] {
  color: var(--grass-med) !important;
  font-weight: 500 !important;
}

/* OVERRIDE: Force all button content to white with highest specificity */
[data-testid="stFileUploader"] section button,
[data-testid="stFileUploader"] section button *,
[data-testid="stFileUploader"] section button span,
[data-testid="stFileUploader"] button[kind="secondary"],
[data-testid="stFileUploader"] button[kind="secondary"] *,
[data-testid="stFileUploader"] button[kind="secondary"] span {
  color: white !important;
  background: var(--grass-med) !important;
}

/* File uploader - ALL text inside drop zone */
[data-testid="stFileUploader"] section * {
  color: var(--grass-dark) !important;
}

[data-testid="stFileUploader"] section span {
  color: var(--grass-dark) !important;
  font-weight: 600 !important;
}

[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section [class*="small"] {
  color: var(--grass-med) !important;
  font-weight: 500 !important;
}

/* Target all text nodes in the uploader - EXCEPT button text */
[data-testid="stFileUploader"] [role="button"] span {
  color: white !important;
  font-weight: 600 !important;
}

[data-testid="stFileUploader"] [data-baseweb="block"] span:not([data-testid="stFileUploader"] button span) {
  color: var(--grass-dark) !important;
  font-weight: 600 !important;
}

[data-testid="stFileUploader"] section div span:not(button span) {
  color: var(--grass-dark) !important;
  font-weight: 600 !important;
}

/* Force button text to be white */
[data-testid="stFileUploader"] button * {
  color: white !important;
}
</style>
"""

st.markdown(PAGE_CSS, unsafe_allow_html=True)

# Decorative grass blades
st.markdown("""
<div class="grass-decoration"></div>
<svg class="grass-blade grass-blade-1" width="40" height="100" style="left: 10%; bottom: 0;">
  <path d="M20,100 Q15,60 20,20 Q25,60 20,100" fill="rgba(74, 124, 45, 0.4)"/>
</svg>
<svg class="grass-blade grass-blade-2" width="35" height="90" style="left: 30%; bottom: 0;">
  <path d="M17,90 Q12,50 17,15 Q22,50 17,90" fill="rgba(107, 157, 74, 0.4)"/>
</svg>
<svg class="grass-blade grass-blade-3" width="45" height="110" style="left: 50%; bottom: 0;">
  <path d="M22,110 Q17,65 22,18 Q27,65 22,110" fill="rgba(74, 124, 45, 0.4)"/>
</svg>
<svg class="grass-blade grass-blade-1" width="38" height="95" style="left: 70%; bottom: 0;">
  <path d="M19,95 Q14,55 19,15 Q24,55 19,95" fill="rgba(168, 200, 139, 0.4)"/>
</svg>
<svg class="grass-blade grass-blade-2" width="42" height="105" style="left: 90%; bottom: 0;">
  <path d="M21,105 Q16,60 21,20 Q26,60 21,105" fill="rgba(107, 157, 74, 0.4)"/>
</svg>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="header">
  <div class="header-content">
    <div class="logo-container">
      <div class="logo">PEARL</div>
    </div>
    <p class="tagline">Pest Early Analysis & Recognition using Deep Learning</p>
  </div>
</div>
""", unsafe_allow_html=True)

# Start main content directly without extra box
st.markdown('<div class="main-card">', unsafe_allow_html=True)

# Sidebar controls
CONFIDENCE_THRESHOLD = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.50, 0.05)
TOP_K = st.sidebar.slider("Show top predictions", 1, 5, 3)

def clean_rec_dict(rec: dict):
    if not rec:
        return {}
    cleaned = {k: v for k, v in rec.items() if v is not None and str(v).strip() != "" and not str(k).lower().startswith("unnamed")}
    preferred_order = [
        "Pest/Disease Name", "pest", "Common Name", "Common_Name", "Most Commonly Used Pesticides",
        "Application Rate", "Application_Rate", "Effectiveness", "Crop Type", "Crop_Type", "Notes", "notes"
    ]
    ordered = {}
    for key in preferred_order:
        if key in cleaned and key not in ordered:
            ordered[key] = cleaned.pop(key)
    for k, v in cleaned.items():
        ordered[k] = v
    return ordered

# File uploader with helper text
st.markdown('<div style="margin: 20px 0;">', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Upload a Pest Image",
    type=["jpg","jpeg","png"],
    help="Supported formats: JPG, JPEG, PNG • Best results with close-up photos and good lighting"
)
st.markdown('</div>', unsafe_allow_html=True)

if not uploaded:
    # Show message when no file uploaded
    st.info("Please upload an image using the file uploader above")
else:
    try:
        img = Image.open(uploaded)
    except Exception as e:
        st.markdown('<div class="alert-warning">Could not open image. Please try another file.</div>', unsafe_allow_html=True)
        st.stop()

    st.image(img, caption="Uploaded Image", use_container_width=True)
    
    st.markdown('<div class="section-title">Analysis Results</div>', unsafe_allow_html=True)

    topk = predict_topk(img, k=TOP_K)
    
    for rank, (idx, prob, cname) in enumerate(topk, start=1):
        bar_width = int(prob * 100)
        st.markdown(f"""
        <div class="pred-item">
          <div>
            <span class="pred-rank">#{rank}</span>
            <span class="pred-name">{cname}</span>
          </div>
          <div class="pred-confidence">Confidence: {prob:.1%}</div>
          <div class="progress-container">
            <div class="progress-bar" style="width: {bar_width}%"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    best_idx, best_prob, best_name = topk[0]

    # Confidence alerts
    if best_prob < 0.20:
        st.markdown(f'<div class="alert-warning">Low model confidence ({best_prob:.1%}). Try uploading a close-up image with plain background.</div>', unsafe_allow_html=True)
    elif best_prob < CONFIDENCE_THRESHOLD:
        st.markdown(f'<div class="alert-info">Model is unsure (confidence {best_prob:.1%}). You may retry with another image or adjust the threshold.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert-success">Top prediction: <strong>{best_name}</strong> with {best_prob:.1%} confidence</div>', unsafe_allow_html=True)

    # Pesticide recommendation
    st.markdown('<div class="section-title">Pesticide Recommendation</div>', unsafe_allow_html=True)
    
    if best_prob >= CONFIDENCE_THRESHOLD:
        rec = find_pesticide_safe(best_name)
        if rec is None:
            st.markdown('<div class="alert-warning">No unique pesticide data found in database for this pest. Manual verification recommended.</div>', unsafe_allow_html=True)
        else:
            cleaned = clean_rec_dict(rec)
            if not cleaned:
                st.markdown('<div class="alert-warning">CSV row found but contains no usable data.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="rec-card">', unsafe_allow_html=True)
                st.markdown('<div class="rec-card-title">📋 Recommended Treatment</div>', unsafe_allow_html=True)
                for k, v in cleaned.items():
                    pretty_key = str(k).replace("_", " ").replace("/", " / ").strip()
                    st.markdown(f"""
                    <div class="rec-item">
                      <div class="rec-label">{pretty_key}</div>
                      <div class="rec-value">{v}</div>
                    </div>
                    """, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert-warning">Confidence below threshold — not recommending any pesticide. Manual verification required.</div>', unsafe_allow_html=True)

    # Debug section
    with st.expander("Debug Information"):
        st.write("**Class Mapping (sample):**")
        sample_map = dict(list(idx_to_class.items())[:20])
        st.json(sample_map)
        st.write("**Raw Top-K Predictions:**")
        st.write([{"idx": int(i), "prob": float(p), "name": n} for i, p, n in topk])

st.markdown('</div>', unsafe_allow_html=True)