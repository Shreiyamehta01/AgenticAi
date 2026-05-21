import streamlit as st
import numpy as np
import cv2
import final3
import os

# ─── PAGE CONFIG ───
st.set_page_config(page_title="StyleSense AI", page_icon="🎀", layout="centered")

# ─── CUSTOM CSS ───
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #fce4ec 0%, #f8bbd0 50%, #f48fb1 100%);
    }
    h1, h2 { text-align: center; }
    .face-result {
        background: linear-gradient(135deg, #fff3e0, #ffe0b2);
        border-radius: 12px; padding: 18px; margin: 10px 0;
        text-align: center; font-size: 1.1em;
    }
    .weather-box {
        background: linear-gradient(135deg, #e3f2fd, #bbdefb);
        border-radius: 12px; padding: 18px; margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

st.title("🎀 StyleSense AI 💗")
st.caption("Scan Face → Pick Vibe → Get Outfit + Hair + Weather-Based Shopping Links")

# ─── SESSION STATE ───
defaults = {
    "complexion": None, "face_shape": None,
    "weather_info": None, "styling_text": None,
    "hair_text": None, "amazon_results": None,
    "face_scanned": False, "generated": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─── MODEL PATHS ───
PROTO_PATH = os.path.join(os.path.dirname(__file__), "deploy.prototxt")
CAFFE_PATH = os.path.join(os.path.dirname(__file__), "res10_300x300_ssd_iter_140000.caffemodel")
HAAR_PATH = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")


# ─── FACE ANALYSIS (DNN + Haarcascade fallback) ───
def analyze_face(image_bytes):
    np_img = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
    if img is None:
        return None, None, None

    (h, w) = img.shape[:2]
    face_found = False
    x1 = y1 = x2 = y2 = 0

    # --- Try DNN detector first (more accurate) ---
    try:
        net = cv2.dnn.readNetFromCaffe(PROTO_PATH, CAFFE_PATH)
        blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)),
                                     1.0, (300, 300), (104, 177, 123))
        net.setInput(blob)
        detections = net.forward()

        best_conf = 0
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > best_conf and confidence > 0.4:
                best_conf = confidence
                x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * [w, h, w, h]).astype(int)
                face_found = True
    except Exception:
        pass

    # --- Fallback: Haarcascade ---
    if not face_found:
        try:
            haar = cv2.CascadeClassifier(HAAR_PATH)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = haar.detectMultiScale(gray, scaleFactor=1.1,
                                          minNeighbors=5, minSize=(60, 60))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                x1, y1, x2, y2 = fx, fy, fx + fw, fy + fh
                face_found = True
        except Exception:
            pass

    if not face_found:
        return None, None, None

    # --- Clamp coordinates ---
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    face_w = x2 - x1
    face_h = y2 - y1
    if face_w < 10 or face_h < 10:
        return None, None, None

    ratio = face_w / max(1, face_h)

    # --- Skin tone from cheek region ---
    last_tone = "neutral"
    cheek_y1 = y1 + int(face_h * 0.45)
    cheek_y2 = y1 + int(face_h * 0.75)
    cheek_x1 = x1 + int(face_w * 0.2)
    cheek_x2 = x1 + int(face_w * 0.8)
    cheek = img[cheek_y1:cheek_y2, cheek_x1:cheek_x2]

    if cheek.size > 0:
        ycb = cv2.cvtColor(cheek, cv2.COLOR_BGR2YCrCb)
        Cr = np.mean(ycb[:, :, 1])
        Cb = np.mean(ycb[:, :, 2])
        score = (Cr - Cb) / (Cr + Cb + 1e-6)
        if score < 0.05:
            last_tone = "cool"
        elif score < 0.18:
            last_tone = "neutral"
        else:
            last_tone = "warm"

    # --- Face shape ---
    if ratio < 0.75:
        shape = "long"
    elif ratio < 0.9:
        shape = "oval"
    elif ratio < 1.05:
        shape = "round"
    elif ratio < 1.20:
        shape = "square"
    else:
        shape = "heart"

    # --- Draw rectangle on face for display ---
    display_img = img.copy()
    cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(display_img, f"{last_tone} | {shape}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    display_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)

    return last_tone, shape, display_rgb


# ═══════════════════════════════════════════════════════
# STEP 1 — SCAN FACE (WEBCAM via cv2)
# ═══════════════════════════════════════════════════════
st.header("📸 Step 1 — Scan Your Face")

cam_photo = st.camera_input("Look at the camera and click to capture 📷")

if cam_photo is not None:
    with st.spinner("🔍 Analyzing your face with cv2 DNN + Haarcascade..."):
        image_bytes = cam_photo.getvalue()
        tone, shape, annotated_img = analyze_face(image_bytes)

    if tone and shape:
        st.session_state.complexion = tone
        st.session_state.face_shape = shape
        st.session_state.face_scanned = True

        # Show annotated face with green rectangle
        st.image(annotated_img, caption="✅ Face Detected!", width="stretch")
    else:
        st.error("❌ Could not detect a face. Make sure your face is clearly visible and try again.")

if st.session_state.face_scanned:
    st.markdown(
        f'<div class="face-result">'
        f'🌸 <b>Complexion:</b> {st.session_state.complexion} &nbsp;&nbsp;|&nbsp;&nbsp;'
        f'🧑 <b>Face Shape:</b> {st.session_state.face_shape}'
        f'</div>',
        unsafe_allow_html=True,
    )

st.divider()

# ═══════════════════════════════════════════════════════
# STEP 2 — PICK VIBE & OCCASION  (only after face scan)
# ═══════════════════════════════════════════════════════
if st.session_state.face_scanned:
    st.header("💞 Step 2 — Pick Your Vibe & Occasion")

    col1, col2 = st.columns(2)
    with col1:
        style = st.selectbox("Your Vibe 🎀",
                             ["", "cute", "chic", "classy", "minimal",
                              "streetwear", "elegant", "sporty"])
    with col2:
        occasion = st.selectbox("Occasion 🌸",
                                ["", "date", "office", "party", "casual",
                                 "wedding", "travel", "college"])

    city = st.text_input("📍 Your City (for weather)", placeholder="e.g. Mumbai, Seoul, Delhi")

    st.divider()

    # ═══════════════════════════════════════════════════
    # STEP 3 — GENERATE (outfit text + hair + weather)
    # ═══════════════════════════════════════════════════
    if style and occasion:
        st.header("✨ Step 3 — Generate Your Look")

        if st.button("💗 Generate My Look", type="primary"):
            # ── fetch weather ──
            weather = None
            if city.strip():
                with st.spinner(f"Checking weather in {city}..."):
                    weather = final3.get_weather(city.strip())
                    if "error" in weather:
                        st.warning(f"⚠️ {weather['error']} — generating without weather.")
                        weather = None
                    else:
                        st.session_state.weather_info = weather

            # ── generate outfit text ──
            with st.spinner("AI is styling your outfit... 👗"):
                if weather:
                    outfit_text = final3.weather_aware_fashion_agent(
                        complexion=st.session_state.complexion,
                        style=style,
                        occasion=occasion,
                        weather_info=weather,
                    )
                else:
                    outfit_text = final3.fashion_agent(
                        complexion=st.session_state.complexion,
                        style=style,
                        occasion=occasion,
                    )
                st.session_state.styling_text = outfit_text

            # ── generate hair text ──
            with st.spinner("AI is picking your hairstyle... 💇"):
                if weather:
                    hair_text = final3.weather_hairstyle_agent(
                        complexion=st.session_state.complexion,
                        face_shape=st.session_state.face_shape,
                        weather_info=weather,
                    )
                else:
                    hair_text = final3.hairstyle_agent(
                        complexion=st.session_state.complexion,
                        face_shape=st.session_state.face_shape,
                    )
                st.session_state.hair_text = hair_text

            # ── auto-fetch Amazon links ──
            with st.spinner("Finding real outfit links on Amazon... 🛍️"):
                dresses, heels = final3.get_real_clothes_and_heels(
                    st.session_state.styling_text
                )
                st.session_state.amazon_results = {
                    "dresses": dresses, "heels": heels
                }

            st.session_state.generated = True

# ═══════════════════════════════════════════════════════
# RESULTS — shown after generation
# ═══════════════════════════════════════════════════════
if st.session_state.generated:
    st.divider()

    # ── Weather Card ──
    if st.session_state.weather_info:
        w = st.session_state.weather_info
        st.subheader(f"🌤️ Weather in {w['city']}")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("🌡️ Temp", f"{w['temp']}°C", f"Feels {w['feels_like']}°C")
        with c2:
            st.metric("💧 Humidity", f"{w['humidity']}%")
        with c3:
            st.metric("💨 Wind", f"{w['wind_speed']} m/s")
        st.markdown(f"**Condition:** {w['description'].title()}")
        st.divider()

    # ── Outfit Advice ──
    st.subheader("👗 Your Outfit Recommendation")
    st.markdown(st.session_state.styling_text)
    st.divider()

    # ── Hair Advice ──
    st.subheader("💇 Your Hairstyle Recommendation")
    st.markdown(st.session_state.hair_text)
    st.divider()

    # ── Amazon Links ──
    st.subheader("🛍️ Shop These Outfits")

    if st.session_state.amazon_results:
        results = st.session_state.amazon_results

        st.markdown("#### 👗 Dresses")
        for d in results["dresses"]:
            if d["link"] != "N/A":
                st.markdown(f"🌸 **{d['name']}** — ₹{d['price']}  \n"
                            f"[🔗 Buy on Amazon]({d['link']})")
            else:
                st.markdown(f"**{d['name']}** — ₹{d['price']}")
            st.markdown("---")

        st.markdown("#### 👠 Heels")
        for h in results["heels"]:
            if h["link"] != "N/A":
                st.markdown(f"💖 **{h['name']}** — ₹{h['price']}  \n"
                            f"[🔗 Buy on Amazon]({h['link']})")
            else:
                st.markdown(f"**{h['name']}** — ₹{h['price']}")
            st.markdown("---")

    # ── Regenerate ──
    if st.button("🔄 Generate Again"):
        st.session_state.generated = False
        st.session_state.styling_text = None
        st.session_state.hair_text = None
        st.session_state.amazon_results = None
        st.rerun()
