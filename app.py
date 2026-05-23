import streamlit as st
import pickle
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK data
nltk.download("stopwords", quiet=True)

# Page configuration
st.set_page_config(page_title="Spam Detector", layout="wide")

# BACKGROUND + STYLING
st.markdown(
    """
    
<style>
/* Entire app background */
.stApp {
    background: radial-gradient(circle at center, #081120 0%, #050816 60%);
    overflow: hidden;
}
[data-testid="stAppViewContainer"] {
    background: transparent;
}
/* Hide Streamlit default UI */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Main golden glow */
.stApp::before {
    content: "";
    position: fixed;
    width: 700px;
    height: 700px;
    background: radial-gradient(circle, rgba(255,170,0,0.18), transparent 70%);
    top: 20%;
    left: 20%;
    transform: translate(-50%, -50%);
    filter: blur(120px);
    animation: pulse 8s infinite alternate;
    z-index: 0;
}
/* Secondary glow */
.stApp::after {
    content: "";
    position: fixed;
    width: 500px;
    height: 500px;
    background: radial-gradient(circle, rgba(255,200,0,0.08), transparent 70%);
    bottom: 10%;
    right: 10%;
    filter: blur(100px);
    animation: pulse2 10s infinite alternate;
    z-index: 0;
}
/* Floating stars */
.star-field {
    position: fixed;
    width: 100%;
    height: 100%;
    top: 0; left: 0;
    z-index: 0;
    overflow: hidden;
}
.star {
    position: absolute;
    width: 2px;
    height: 2px;
    background: #facc15;
    border-radius: 50%;
    animation: floatStars linear infinite;
    opacity: 0.8;
}
@keyframes floatStars {
    from { transform: translateY(0px); }
    to   { transform: translateY(-1000px); }
}
@keyframes pulse {
    from { transform: scale(1) translate(-50%, -50%); }
    to   { transform: scale(1.2) translate(-50%, -50%); }
}
@keyframes pulse2 {
    from { transform: scale(1); }
    to   { transform: scale(1.3); }
}

/* Keep content above background */
.main { position: relative; z-index: 2; }

/* Text colors */
h1, h2, h3, p, label { color: white !important; }

/* Text area */
textarea {
    background: rgba(255,255,255,0.05) !important;
    backdrop-filter: blur(10px);
    color: white !important;
    border-radius: 16px !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    padding: 15px !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(90deg, #facc15, #f59e0b);
    color: black;
    border: none;
    border-radius: 14px;
    padding: 12px 28px;
    font-size: 18px;
    font-weight: bold;
    box-shadow: 0 0 25px rgba(250,204,21,0.4);
    transition: all 0.3s ease;
    width: 100%;
}
.stButton > button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 40px rgba(250,204,21,0.8);
}

/* Result box */
.stAlert { border-radius: 16px !important; }

/* Result card */
.result-card {
    border-radius: 16px;
    padding: 20px 24px;
    margin-top: 20px;
    text-align: center;
}
.result-spam {
    background: rgba(255, 50, 50, 0.15);
    border: 1px solid rgba(255, 80, 80, 0.5);
}
.result-ham {
    background: rgba(50, 255, 100, 0.1);
    border: 1px solid rgba(50, 255, 100, 0.4);
}
.result-title {
    font-size: 1.6rem;
    font-weight: bold;
    margin-bottom: 6px;
}
/* Typewriter heading — stays centered */
.typewriter-wrap {
    display: flex;
    justify-content: center;
    margin: 0.5rem 0 1rem 0;
}

.typewriter-title {
    display: flex;
    align-items: center;
    margin: 0;
    color: white !important;
    font-size: 2.25rem;
    font-weight: 700;
}

.typewriter-inner {
    display: inline-grid;
}

/* Hidden copy reserves exact width for centering */
.typewriter-ghost,
.typewriter-live {
    grid-area: 1 / 1;
    white-space: nowrap;
    font-size: inherit;
    font-weight: inherit;
}

.typewriter-ghost {
    visibility: hidden;
    user-select: none;
}

/* Visible typing layer */
.typewriter-live {
    overflow: hidden;
    width: 0;
    border-right: 3px solid #facc15;
    animation:
        typing 2.5s steps(22, end) 0.3s forwards,
        caret-blink 0.55s step-end 2.8s 5,
        hide-caret 0.01s 5.5s forwards;
}

@keyframes typing {
    from { width: 0; }
    to   { width: 100%; }   /* 100% of ghost = exact text width */
}

@keyframes caret-blink {
    50% { border-right-color: transparent; }
}

@keyframes hide-caret {
    to {
        border-right: none;
    }
}
/* Pull main content up — works on most Streamlit versions */
.block-container {
    padding-top: 0.5rem !important;
    padding-bottom: 1rem !important;
}

[data-testid="stMainBlockContainer"] {
    padding-top: 5rem !important;
    padding-bottom: 1rem !important;
}

section.main > div {
    padding-top: 0 !important;
}

.typewriter-title,
.typewriter-title .typewriter-live,
.typewriter-title .typewriter-ghost,
.typewriter-emoji {
    font-family: 'OpenDyslexic', 'Comic Sans MS', Verdana, sans-serif !important;
    letter-spacing: 0.03em;
    line-height: 1.3;
}

.result-spam .result-title  { color: #ff5555 !important; }
.result-ham  .result-title  { color: #33ff77 !important; }
.result-conf { color: #ccc !important; font-size: 0.95rem; }
</style>
"""
    + '<div class="star-field">'
    + "".join(
        [
            f'<div class="star" style="left:{i*3 % 100}%; top:{i*7 % 100}%; animation-duration:{5 + (i % 10)}s;"></div>'
            for i in range(120)
        ]
    )
    + "</div>",
    unsafe_allow_html=True,
)


# LOAD MODEL & VECTORIZER
@st.cache_resource
def load_model():
    with open("model/spam_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


if not os.path.exists("model/spam_model.pkl"):
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

model, vectorizer = load_model()


# Text preprocessing (must match exactly what train_model.py does)
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))


def preprocess(text):
    text = text.lower()  # lowercase
    text = re.sub(r"[^a-z\s]", "", text)  # remove punctuation & numbers
    tokens = text.split()
    tokens = [
        stemmer.stem(w) for w in tokens if w not in stop_words
    ]  # stem + remove stopwords
    return " ".join(tokens)


# UI LAYOUT
st.markdown("""
<div class="typewriter-wrap">
    <h1 class="typewriter-title">
        <span class="typewriter-emoji">🛡️ </span>
        <span class="typewriter-inner">
            <span class="typewriter-ghost" aria-hidden="true">Email Spam Detector</span>
            <span class="typewriter-live">Email Spam Detector</span>
        </span>
    </h1>
</div>


""", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#aaa;'>Enter your message to check if it's spam.</p>",
    unsafe_allow_html=True,
)
st.markdown("---")


# Center column layout
col1, col2, col3 = st.columns([1, 2, 1])

with col2:

    # Sample message dropdown
    samples = {
        "— select a sample —": "",
        "Spam: Prize winner": "Congratulations! You've won a $1000 prize. Call now to claim. Limited time offer!!!",
        "Spam: Urgent bank": "URGENT: Your bank account is suspended. Click the link to verify your details immediately.",
        "Ham: Friend message": "Hey, are we still on for lunch tomorrow? Let me know!",
        "Ham: Work email": "Please find the quarterly report attached. Let me know if you have questions before Friday.",
    }
    choice = st.selectbox("Load a sample message", list(samples.keys()))

    # Text input — prefill with sample if selected
    user_input = st.text_area(
        "Your Message",
        value=samples[choice],
        height=180,
        placeholder="Paste your email or SMS here...",
    )

    # Predict button
    if st.button("🔍 Check Spam"):

        if not user_input.strip():
            st.warning("Please enter a message first.")

        else:
            # Preprocess → vectorize → predict
            cleaned = preprocess(user_input)
            vectorized = vectorizer.transform([cleaned])
            prediction = model.predict(vectorized)[0]

            # Confidence score
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(vectorized)[0]
                confidence = proba[1] if prediction == 1 else proba[0]
            else:
                confidence = 1.0  # fallback if model doesn't support probability

            # Display result
            if prediction == 1:
                st.markdown(
                    f"""
                <div class="result-card result-spam">
                    <div class="result-title">⚠️ SPAM</div>
                    <div class="result-conf">Confidence: {confidence*100:.1f}%</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                <div class="result-card result-ham">
                    <div class="result-title">✅ NOT SPAM</div>
                    <div class="result-conf">Confidence: {confidence*100:.1f}%</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
