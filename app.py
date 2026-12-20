"""Fake News Detector - Streamlit website.

Needs two things next to this file:
    fake_news_model.joblib   (made by the "save cell" at the bottom of your notebook)
    requirements.txt
"""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

MODEL_FILE = Path(__file__).parent / "fake_news_model.joblib"
MIN_WORDS = 5            # shorter texts are too thin to judge
UNCERTAIN_BELOW = 0.60   # below this confidence we say "Not sure"

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")


# ---- exactly the same cleaning as in the notebook ---------------------------------
def clean_and_tokenize(text):
    text = re.sub(r"[^\w\s]", "", str(text))
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(show_spinner="Loading the model...")
def load_bundle():
    return joblib.load(MODEL_FILE)


def build_features(bundle, cleaned):
    n_words = pd.DataFrame([[len(cleaned.split())]], columns=["text_length"])
    tfidf_row = bundle["tfidf"].transform([cleaned])
    return sp.hstack((tfidf_row, bundle["scaler"].transform(n_words)), format="csr"), tfidf_row


def predict(bundle, text):
    cleaned = clean_and_tokenize(text)
    X, tfidf_row = build_features(bundle, cleaned)
    # soft voting = average of the three models' probabilities (what VotingClassifier does)
    proba = np.mean([m.predict_proba(X)[0] for m in bundle["models"]], axis=0)
    classes = list(bundle["classes"])
    p_fake, p_real = float(proba[classes.index(0)]), float(proba[classes.index(1)])
    return p_fake, p_real, tfidf_row


def influential_words(bundle, tfidf_row, top_k=8):
    """Words that pushed the Logistic Regression toward Real or Fake."""
    lr = bundle["models"][0]
    names = bundle["tfidf"].get_feature_names_out()
    contrib = tfidf_row.multiply(lr.coef_[0][: len(names)]).tocoo()
    items = sorted(((names[j], float(v)) for j, v in zip(contrib.col, contrib.data)), key=lambda t: t[1])
    fake = [w for w, v in items[:top_k] if v < 0]
    real = [w for w, v in items[::-1][:top_k] if v > 0]
    return real, fake


# ---- sidebar ---------------------------------------------------------------------
with st.sidebar:
    st.header("About")
    st.write("A computer program that reads a news text and guesses whether it **looks like** "
             "real or fake news. It uses TF-IDF word features and three models voting together: "
             "Logistic Regression, a Neural Network and a Passive-Aggressive classifier.")

if not MODEL_FILE.exists():
    st.error("The file `fake_news_model.joblib` is missing. Upload it to the same place as `app.py`.")
    st.stop()

bundle = load_bundle()

with st.sidebar:
    if "accuracy" in bundle:
        st.metric("Accuracy on test data", f"{bundle['accuracy'] * 100:.1f}%")
        if "n_test" in bundle:
            st.caption(f"Measured on {bundle['n_test']:,} texts the model never trained on.")
    st.info("It judges **writing patterns**, not facts. It only knows the news it was trained on, "
            "so treat the answer as a hint and check important news with trusted sources.")

# ---- main page -------------------------------------------------------------------
st.title("📰 Fake News Detector")
st.write("Paste a headline or an article, then press **Check this news**.")

EXAMPLES = {
    "— pick an example (optional) —": "",
    "Business news": ("Microsoft reports quarterly earnings. The company announced revenue growth "
                      "driven by cloud services, and results exceeded analyst expectations."),
    "Government news": ("India to account for each seafarer irrespective of vessel flag: "
                        "Govt's big announcement after sailor killed in Hormuz"),
}
choice = st.selectbox("Examples", list(EXAMPLES))
text = st.text_area("News text", value=EXAMPLES[choice], height=200,
                    placeholder="Paste the news headline or article here...")

if st.button("Check this news", type="primary", use_container_width=True):
    cleaned = clean_and_tokenize(text)
    if len(cleaned.split()) < MIN_WORDS:
        st.warning(f"Please write at least {MIN_WORDS} words so there is something to read.")
    else:
        p_fake, p_real, tfidf_row = predict(bundle, text)
        confidence = max(p_fake, p_real)
        leaning = "Real" if p_real >= p_fake else "Fake"
        if confidence < UNCERTAIN_BELOW:
            st.warning(f"❓ **Not sure.** It leans {leaning.lower()}, but only {confidence * 100:.1f}% sure. "
                       "That is not a clear answer.")
        elif leaning == "Real":
            st.success(f"✅ **Looks REAL**  ({confidence * 100:.1f}% sure)")
        else:
            st.error(f"🚨 **Looks FAKE**  ({confidence * 100:.1f}% sure)")

        c1, c2 = st.columns(2)
        c1.metric("Looks real", f"{p_real * 100:.1f}%")
        c2.metric("Looks fake", f"{p_fake * 100:.1f}%")
        st.progress(p_real, text="Fake  ←——→  Real")

        try:
            real_words, fake_words = influential_words(bundle, tfidf_row)
            with st.expander("Which words changed the answer?"):
                a, b = st.columns(2)
                a.markdown("**Pushed toward Real**")
                a.write(", ".join(real_words) or "—")
                b.markdown("**Pushed toward Fake**")
                b.write(", ".join(fake_words) or "—")
        except Exception:
            pass
        st.caption("This is a computer's guess from word patterns, not a fact-check.")