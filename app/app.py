"""
app.py  –  Spam Email Classifier | Streamlit Application
=========================================================
Author : Aditya Raj  |  MCA (AI & ML), Parul University
Project: Spam Email Classifier – Industry-Level ML Project
Run    : streamlit run app/app.py
"""

import os, sys, json, time
import streamlit as st

# ── Path fix so imports work from any cwd ────────────────────────────────────
_APP_DIR  = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_APP_DIR)
sys.path.insert(0, _APP_DIR)

from predict import predict

# ── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Fonts ───────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Root theme ─────────────────────────────────────────────────── */
:root {
    --blue-600:  #2563EB;
    --blue-500:  #3B82F6;
    --blue-100:  #DBEAFE;
    --blue-50:   #EFF6FF;
    --red-600:   #DC2626;
    --red-100:   #FEE2E2;
    --red-50:    #FEF2F2;
    --green-600: #16A34A;
    --green-100: #DCFCE7;
    --green-50:  #F0FDF4;
    --gray-900:  #111827;
    --gray-700:  #374151;
    --gray-500:  #6B7280;
    --gray-200:  #E5E7EB;
    --gray-50:   #F9FAFB;
    --white:     #FFFFFF;
    --shadow-sm: 0 1px 2px rgba(0,0,0,.05);
    --shadow:    0 4px 6px -1px rgba(0,0,0,.1), 0 2px 4px -2px rgba(0,0,0,.1);
    --shadow-lg: 0 10px 15px -3px rgba(0,0,0,.1), 0 4px 6px -4px rgba(0,0,0,.1);
    --radius:    12px;
    --radius-lg: 16px;
}

html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif;
    background: var(--gray-50);
    color: var(--gray-900);
}

/* ── Sidebar ─────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--white);
    border-right: 1px solid var(--gray-200);
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }

/* ── Hide default header/footer ─────────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Page header band ────────────────────────────────────────────── */
.page-header {
    background: linear-gradient(135deg, var(--blue-600) 0%, #1D4ED8 100%);
    border-radius: var(--radius-lg);
    padding: 2rem 2.5rem;
    color: var(--white);
    margin-bottom: 1.5rem;
}
.page-header h1 { font-size: 2rem; font-weight: 800; margin: 0 0 .4rem; }
.page-header p  { font-size: 1rem; opacity: .85; margin: 0; }

/* ── Metric cards ────────────────────────────────────────────────── */
.metric-card {
    background: var(--white);
    border: 1px solid var(--gray-200);
    border-radius: var(--radius);
    padding: 1.25rem 1.5rem;
    text-align: center;
    box-shadow: var(--shadow-sm);
}
.metric-value { font-size: 2rem; font-weight: 800; color: var(--blue-600); }
.metric-label { font-size: .8rem; color: var(--gray-500); text-transform: uppercase; letter-spacing: .05em; margin-top: .25rem; }

/* ── Result cards ────────────────────────────────────────────────── */
.result-spam {
    background: var(--red-50);
    border: 2px solid var(--red-600);
    border-radius: var(--radius);
    padding: 1.5rem;
    text-align: center;
}
.result-ham {
    background: var(--green-50);
    border: 2px solid var(--green-600);
    border-radius: var(--radius);
    padding: 1.5rem;
    text-align: center;
}
.result-label {
    font-size: 2rem;
    font-weight: 800;
    margin-bottom: .5rem;
}
.result-label.spam { color: var(--red-600); }
.result-label.ham  { color: var(--green-600); }

/* ── Badge ───────────────────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: .2rem .75rem;
    border-radius: 9999px;
    font-size: .75rem;
    font-weight: 600;
    margin: .2rem;
}
.badge-blue  { background: var(--blue-100);  color: var(--blue-600);  }
.badge-gray  { background: var(--gray-200);  color: var(--gray-700);  }
.badge-green { background: var(--green-100); color: var(--green-600); }

/* ── Section title ───────────────────────────────────────────────── */
.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--gray-900);
    margin: 1.5rem 0 .75rem;
    padding-bottom: .4rem;
    border-bottom: 2px solid var(--blue-100);
}

/* ── Example message chip ────────────────────────────────────────── */
.chip-row { display: flex; flex-wrap: wrap; gap: .5rem; margin: .5rem 0; }
.chip {
    background: var(--blue-50);
    border: 1px solid var(--blue-100);
    border-radius: 8px;
    padding: .35rem .75rem;
    font-size: .8rem;
    color: var(--blue-600);
    cursor: pointer;
}

/* ── Info box ────────────────────────────────────────────────────── */
.info-box {
    background: var(--blue-50);
    border-left: 4px solid var(--blue-600);
    border-radius: 0 var(--radius) var(--radius) 0;
    padding: 1rem 1.25rem;
    margin: 1rem 0;
    font-size: .9rem;
}

/* ── Footer ──────────────────────────────────────────────────────── */
.footer {
    text-align: center;
    color: var(--gray-500);
    font-size: .8rem;
    padding: 2rem 0 1rem;
    border-top: 1px solid var(--gray-200);
    margin-top: 3rem;
}

/* ── Textarea override ───────────────────────────────────────────── */
textarea { font-family: 'Inter', sans-serif !important; }

/* ── Streamlit button override ───────────────────────────────────── */
.stButton > button {
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    border-radius: 8px;
    border: none;
}
.stButton > button:first-child {
    background: var(--blue-600);
    color: white;
}
.stButton > button:first-child:hover {
    background: #1D4ED8;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_metrics() -> dict:
    """Load precomputed training metrics from JSON."""
    path = os.path.join(_BASE_DIR, "model", "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


SPAM_EXAMPLES = [
    "WINNER!! You have been selected to receive a £900 prize! Call 09061701461 now to claim!",
    "FREE entry in 2 a wkly comp to win FA Cup final tkts! Text FA to 87121 now!",
    "URGENT: You have won a £1000 Jackpot! To claim call 09063750005 before midnight!",
    "Congratulations! You qualify for a FREE upgrade. Call 08001234567 to claim today!",
    "CASH REWARD of £500 waiting for you! Reply CLAIM to collect your prize immediately!",
]

HAM_EXAMPLES = [
    "Hey, are you free this weekend? Want to catch a movie?",
    "Can we reschedule our meeting to Monday afternoon?",
    "Great work on the presentation today! Everyone was very impressed.",
    "I will be there in 10 minutes. Just parking the car now.",
    "Can you help me with the Java assignment? I am stuck on chapter 3.",
]


def char_counter_html(text: str, limit: int = 1000) -> str:
    n = len(text)
    color = "#DC2626" if n > limit else "#6B7280"
    return f'<p style="text-align:right;font-size:.8rem;color:{color};margin-top:.25rem;">{n} / {limit} characters</p>'


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 .5rem;'>
        <div style='font-size:2.5rem;'>🛡️</div>
        <div style='font-size:1.1rem;font-weight:700;color:#111827;'>Spam Classifier</div>
        <div style='font-size:.75rem;color:#6B7280;'>ML-Powered Detection</div>
    </div>
    <hr style='border:1px solid #E5E7EB;margin:.75rem 0;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠 Home", "🔍 Predict", "📊 Model Info", "📖 About", "📬 Contact"],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border:1px solid #E5E7EB;margin:1rem 0;'>", unsafe_allow_html=True)

    metrics = load_metrics()
    if metrics:
        st.markdown('<p style="font-size:.75rem;font-weight:600;color:#6B7280;text-transform:uppercase;letter-spacing:.05em;">Model Stats</p>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style='font-size:.85rem;'>
            <div style='display:flex;justify-content:space-between;padding:.3rem 0;border-bottom:1px solid #F3F4F6;'>
                <span style='color:#6B7280;'>Accuracy</span>
                <span style='font-weight:700;color:#2563EB;'>{metrics.get('test_accuracy',0):.1f}%</span>
            </div>
            <div style='display:flex;justify-content:space-between;padding:.3rem 0;border-bottom:1px solid #F3F4F6;'>
                <span style='color:#6B7280;'>F1-Score</span>
                <span style='font-weight:700;color:#2563EB;'>{metrics.get('f1_score',0):.1f}%</span>
            </div>
            <div style='display:flex;justify-content:space-between;padding:.3rem 0;'>
                <span style='color:#6B7280;'>Dataset</span>
                <span style='font-weight:700;color:#2563EB;'>{metrics.get('dataset_size',0):,}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style='font-size:.75rem;color:#9CA3AF;text-align:center;margin-top:2rem;'>
        Built by <strong>Aditya Raj</strong><br>MCA (AI & ML) · Parul University
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE : HOME
# ══════════════════════════════════════════════════════════════════════════════

if page == "🏠 Home":
    st.markdown("""
    <div class='page-header'>
        <h1>🛡️ Spam Email Classifier</h1>
        <p>Industry-level Machine Learning project · Instantly detect spam messages with confidence scores</p>
    </div>
    """, unsafe_allow_html=True)

    metrics = load_metrics()

    # Metric row
    c1, c2, c3, c4 = st.columns(4)
    for col, val, label in [
        (c1, f"{metrics.get('test_accuracy',0):.1f}%", "Test Accuracy"),
        (c2, f"{metrics.get('f1_score',0):.1f}%",      "F1-Score"),
        (c3, f"{metrics.get('dataset_size',0):,}",      "Total Samples"),
        (c4, f"{metrics.get('vocab_size',0):,}",        "Vocabulary Size"),
    ]:
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value'>{val}</div>
                <div class='metric-label'>{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([3, 2])

    with left:
        st.markdown('<div class="section-title">📋 Project Overview</div>', unsafe_allow_html=True)
        st.markdown("""
        This project demonstrates the **complete Machine Learning lifecycle** for a Natural Language Processing (NLP) classification task:

        - 📦 **Data Collection & Cleaning** — SMS Spam Collection dataset with 2,200+ messages
        - 🔧 **Text Preprocessing** — Lowercase, URL/HTML removal, tokenization, stemming
        - 📊 **Exploratory Data Analysis** — Visual insights into spam vs ham patterns
        - 🤖 **Model Training** — TF-IDF vectorization + Multinomial Naïve Bayes
        - 📈 **Evaluation** — Accuracy, Precision, Recall, F1, Confusion Matrix
        - 🚀 **Deployment** — Interactive Streamlit web application

        > This project is **resume-worthy** and suitable for **MCA AI/ML internship** portfolios.
        """)

        st.markdown('<div class="section-title">🛠️ Tech Stack</div>', unsafe_allow_html=True)
        st.markdown("""
        <div>
            <span class='badge badge-blue'>Python 3.12</span>
            <span class='badge badge-blue'>Scikit-learn</span>
            <span class='badge badge-blue'>NLTK</span>
            <span class='badge badge-blue'>Pandas</span>
            <span class='badge badge-blue'>NumPy</span>
            <span class='badge badge-blue'>Matplotlib</span>
            <span class='badge badge-blue'>Streamlit</span>
            <span class='badge badge-blue'>Joblib</span>
            <span class='badge badge-gray'>TF-IDF</span>
            <span class='badge badge-gray'>Naïve Bayes</span>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-title">⚡ Quick Actions</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class='info-box'>
            <strong>Try the classifier!</strong><br>
            Navigate to <em>Predict</em> in the sidebar to classify any message instantly.
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">🔄 ML Pipeline</div>', unsafe_allow_html=True)
        pipeline_steps = [
            "📥 Load Dataset",
            "🧹 Data Cleaning",
            "🔤 Text Preprocessing",
            "📐 TF-IDF Vectorization",
            "🤖 Train Naïve Bayes",
            "📈 Evaluate Model",
            "💾 Save Artifacts",
            "🌐 Streamlit Deploy",
        ]
        for i, step in enumerate(pipeline_steps):
            connector = " ↓" if i < len(pipeline_steps) - 1 else ""
            st.markdown(f"""
            <div style='background:{"#EFF6FF" if i%2==0 else "white"};border:1px solid #DBEAFE;
                        border-radius:8px;padding:.5rem .75rem;margin:.25rem 0;
                        font-size:.85rem;font-weight:500;color:#1E40AF;'>
                {step}
            </div>
            """, unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div class='footer'>
        🛡️ Spam Email Classifier &nbsp;|&nbsp; Built with Python & Streamlit &nbsp;|&nbsp;
        MCA AI/ML Project · Aditya Raj · Parul University
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE : PREDICT
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🔍 Predict":
    st.markdown("""
    <div class='page-header'>
        <h1>🔍 Classify a Message</h1>
        <p>Enter any email or SMS text below to detect whether it is Spam or Ham (legitimate).</p>
    </div>
    """, unsafe_allow_html=True)

    left_col, right_col = st.columns([3, 2])

    with left_col:
        # Input area
        if "input_text" not in st.session_state:
            st.session_state["input_text"] = ""

        user_input = st.text_area(
            "Enter message text",
            value=st.session_state["input_text"],
            height=180,
            max_chars=2000,
            placeholder="Paste or type your email / SMS message here …",
            label_visibility="collapsed",
        )

        # Character counter
        st.markdown(char_counter_html(user_input), unsafe_allow_html=True)

        # Action buttons
        btn_col1, btn_col2, _ = st.columns([2, 1.5, 3])
        with btn_col1:
            classify_clicked = st.button("🔍 Classify Message", use_container_width=True)
        with btn_col2:
            if st.button("🔄 Reset", use_container_width=True):
                st.session_state["input_text"] = ""
                st.rerun()

        # ── Result ──────────────────────────────────────────────────────────
        if classify_clicked:
            if not user_input.strip():
                st.warning("⚠️ Please enter a message before classifying.")
            else:
                with st.spinner("Analysing message …"):
                    time.sleep(0.3)   # slight delay for UX
                    result = predict(user_input)

                if not result["success"]:
                    st.error(f"❌ {result['error']}")
                else:
                    is_spam = result["is_spam"]
                    label   = result["label"]
                    conf    = result["confidence"]
                    s_prob  = result["spam_prob"]
                    h_prob  = result["ham_prob"]
                    ms      = result["prediction_ms"]

                    # Main result card
                    if is_spam:
                        st.markdown(f"""
                        <div class='result-spam'>
                            <div class='result-label spam'>🚨 SPAM</div>
                            <div style='color:#DC2626;font-size:1rem;'>
                                This message appears to be spam!
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class='result-ham'>
                            <div class='result-label ham'>✅ HAM</div>
                            <div style='color:#16A34A;font-size:1rem;'>
                                This message looks legitimate!
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    # Confidence bar
                    st.markdown('<div class="section-title">📊 Confidence Scores</div>', unsafe_allow_html=True)
                    m1, m2 = st.columns(2)
                    with m1:
                        st.metric("🚨 Spam Probability", f"{s_prob*100:.1f}%")
                        st.progress(s_prob)
                    with m2:
                        st.metric("✅ Ham Probability", f"{h_prob*100:.1f}%")
                        st.progress(h_prob)

                    # Timing + summary
                    st.markdown(f"""
                    <div class='info-box' style='margin-top:1rem;'>
                        <strong>Prediction:</strong> {label} &nbsp;|&nbsp;
                        <strong>Confidence:</strong> {conf*100:.1f}% &nbsp;|&nbsp;
                        <strong>Inference time:</strong> {ms} ms
                    </div>
                    """, unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-title">🚨 Spam Examples</div>', unsafe_allow_html=True)
        st.markdown('<p style="font-size:.8rem;color:#6B7280;">Click a message to load it</p>', unsafe_allow_html=True)
        for i, ex in enumerate(SPAM_EXAMPLES):
            if st.button(f"📩 {ex[:65]}…", key=f"spam_{i}", use_container_width=True):
                st.session_state["input_text"] = ex
                st.rerun()

        st.markdown('<div class="section-title">✅ Ham Examples</div>', unsafe_allow_html=True)
        st.markdown('<p style="font-size:.8rem;color:#6B7280;">Click a message to load it</p>', unsafe_allow_html=True)
        for i, ex in enumerate(HAM_EXAMPLES):
            if st.button(f"💬 {ex[:65]}", key=f"ham_{i}", use_container_width=True):
                st.session_state["input_text"] = ex
                st.rerun()

        st.markdown("""
        <div class='info-box' style='margin-top:1rem;'>
            <strong>How it works:</strong><br>
            Text is preprocessed → TF-IDF vectorized → scored by Multinomial Naïve Bayes → probabilities returned.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""<div class='footer'>🛡️ Spam Email Classifier · Aditya Raj · Parul University</div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE : MODEL INFO
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Model Info":
    st.markdown("""
    <div class='page-header'>
        <h1>📊 Model Information</h1>
        <p>Detailed technical information about the trained classifier.</p>
    </div>
    """, unsafe_allow_html=True)

    metrics = load_metrics()

    # Metric cards
    cols = st.columns(5)
    kpis = [
        ("Train Acc",  f"{metrics.get('train_accuracy',0):.1f}%"),
        ("Test Acc",   f"{metrics.get('test_accuracy',0):.1f}%"),
        ("Precision",  f"{metrics.get('precision',0):.1f}%"),
        ("Recall",     f"{metrics.get('recall',0):.1f}%"),
        ("F1-Score",   f"{metrics.get('f1_score',0):.1f}%"),
    ]
    for col, (label, val) in zip(cols, kpis):
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value' style='font-size:1.6rem;'>{val}</div>
                <div class='metric-label'>{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns(2)

    with left:
        st.markdown('<div class="section-title">🤖 Algorithm Details</div>', unsafe_allow_html=True)
        info_rows = [
            ("Algorithm",       "Multinomial Naïve Bayes"),
            ("Vectorizer",      "TF-IDF (Term Frequency–Inverse Document Frequency)"),
            ("Max Features",    "5,000"),
            ("N-gram Range",    "(1, 2) — unigrams + bigrams"),
            ("Smoothing",       "Laplace α = 0.1"),
            ("Train Split",     "80%"),
            ("Test Split",      "20%"),
            ("Random State",    "42"),
        ]
        for k, v in info_rows:
            st.markdown(f"""
            <div style='display:flex;justify-content:space-between;padding:.5rem 0;
                        border-bottom:1px solid #F3F4F6;font-size:.875rem;'>
                <span style='color:#6B7280;font-weight:500;'>{k}</span>
                <span style='color:#111827;font-weight:600;text-align:right;max-width:60%;'>{v}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">📦 Dataset Statistics</div>', unsafe_allow_html=True)
        ds_rows = [
            ("Total Messages", f"{metrics.get('dataset_size',0):,}"),
            ("Spam Messages",  f"{metrics.get('spam_count',0):,}"),
            ("Ham Messages",   f"{metrics.get('ham_count',0):,}"),
            ("Training Set",   f"{metrics.get('train_size',0):,}"),
            ("Test Set",       f"{metrics.get('test_size',0):,}"),
            ("Vocabulary",     f"{metrics.get('vocab_size',0):,} terms"),
        ]
        for k, v in ds_rows:
            st.markdown(f"""
            <div style='display:flex;justify-content:space-between;padding:.5rem 0;
                        border-bottom:1px solid #F3F4F6;font-size:.875rem;'>
                <span style='color:#6B7280;font-weight:500;'>{k}</span>
                <span style='color:#111827;font-weight:600;'>{v}</span>
            </div>
            """, unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-title">📐 Confusion Matrix</div>', unsafe_allow_html=True)
        cm = metrics.get("confusion_matrix", [[0,0],[0,0]])
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

        st.markdown(f"""
        <table style='width:100%;border-collapse:collapse;font-size:.9rem;text-align:center;'>
            <tr>
                <th style='padding:.5rem;background:#F9FAFB;border:1px solid #E5E7EB;'></th>
                <th style='padding:.5rem;background:#F9FAFB;border:1px solid #E5E7EB;'>Predicted Ham</th>
                <th style='padding:.5rem;background:#F9FAFB;border:1px solid #E5E7EB;'>Predicted Spam</th>
            </tr>
            <tr>
                <td style='padding:.5rem;background:#F9FAFB;border:1px solid #E5E7EB;font-weight:600;'>Actual Ham</td>
                <td style='padding:.75rem;background:#DCFCE7;border:1px solid #E5E7EB;color:#16A34A;font-weight:700;font-size:1.1rem;'>{tn}<br><small>True Negative</small></td>
                <td style='padding:.75rem;background:#FEE2E2;border:1px solid #E5E7EB;color:#DC2626;font-weight:700;font-size:1.1rem;'>{fp}<br><small>False Positive</small></td>
            </tr>
            <tr>
                <td style='padding:.5rem;background:#F9FAFB;border:1px solid #E5E7EB;font-weight:600;'>Actual Spam</td>
                <td style='padding:.75rem;background:#FEE2E2;border:1px solid #E5E7EB;color:#DC2626;font-weight:700;font-size:1.1rem;'>{fn}<br><small>False Negative</small></td>
                <td style='padding:.75rem;background:#DCFCE7;border:1px solid #E5E7EB;color:#16A34A;font-weight:700;font-size:1.1rem;'>{tp}<br><small>True Positive</small></td>
            </tr>
        </table>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">📚 Libraries Used</div>', unsafe_allow_html=True)
        libs = [
            ("pandas",      "Data loading & manipulation"),
            ("numpy",       "Numerical operations"),
            ("scikit-learn","TF-IDF, Naïve Bayes, metrics"),
            ("nltk",        "Tokenization, stemming, stopwords"),
            ("matplotlib",  "EDA visualizations"),
            ("streamlit",   "Web application framework"),
            ("joblib",      "Model serialization (.pkl)"),
        ]
        for lib, desc in libs:
            st.markdown(f"""
            <div style='display:flex;align-items:center;gap:.75rem;padding:.4rem 0;
                        border-bottom:1px solid #F9FAFB;font-size:.85rem;'>
                <span class='badge badge-blue' style='min-width:90px;text-align:center;'>{lib}</span>
                <span style='color:#6B7280;'>{desc}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""<div class='footer'>🛡️ Spam Email Classifier · Aditya Raj · Parul University</div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE : ABOUT
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📖 About":
    st.markdown("""
    <div class='page-header'>
        <h1>📖 About This Project</h1>
        <p>Understanding spam detection through Machine Learning concepts.</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🚫 What is Spam?", "🤖 How ML Works", "📐 TF-IDF", "📊 Naïve Bayes", "🚀 Future Scope"])

    with tab1:
        st.markdown("""
        ## 🚫 What is Spam?

        **Spam** refers to unsolicited, irrelevant, or inappropriate messages sent over the internet — typically to a large number of users for advertising, phishing, spreading malware, or simply annoying recipients.

        ### Common Types of Spam
        | Type | Description | Example |
        |------|-------------|---------|
        | **Promotional** | Unsolicited advertising | "Buy cheap pills online!" |
        | **Phishing** | Stealing credentials | "Verify your bank account now!" |
        | **Prize Scam** | Fake lottery/winners | "You've won £10,000!" |
        | **Malware** | Links to harmful software | "Click here to claim your reward" |
        | **Chain Mail** | Forwarded viral content | "Forward this to 10 friends!" |

        ### Why Spam Detection Matters
        - 📧 Over **45% of all emails** sent globally are spam
        - 💸 Spam costs businesses **$20 billion+** annually in lost productivity
        - 🔒 Phishing spam causes **90%+ of data breaches**
        - 🤖 ML-based filters achieve **99%+ accuracy** vs. ~75% for rule-based systems
        """)

    with tab2:
        st.markdown("""
        ## 🤖 How Machine Learning Works Here

        This project follows the **supervised learning** paradigm:

        ### Step-by-Step ML Lifecycle

        **1. Data Collection**
        We use the SMS Spam Collection dataset — 2,200+ labeled messages (spam / ham).

        **2. Data Preprocessing**
        Raw text is messy. We clean it through:
        - Lowercase → removes case sensitivity
        - Remove URLs, numbers, punctuation → reduces noise
        - Tokenization → splits text into words
        - Stopword removal → drops common words (the, is, a…)
        - Stemming → reduces words to roots (winning → win)

        **3. Feature Extraction (TF-IDF)**
        Convert cleaned text into numerical vectors the model can process.

        **4. Model Training**
        Multinomial Naïve Bayes learns the probability of each word appearing in spam vs. ham.

        **5. Prediction**
        New messages are preprocessed, vectorized, and scored. The model outputs P(spam) and P(ham).

        **6. Evaluation**
        We measure Accuracy, Precision, Recall, and F1 on unseen test data.
        """)

    with tab3:
        st.markdown("""
        ## 📐 TF-IDF Vectorization

        **TF-IDF = Term Frequency × Inverse Document Frequency**

        It converts text into numbers while highlighting words that are *distinctive* to a document.

        ### TF — Term Frequency
        How often does a word appear in **this** document?
        ```
        TF(word) = count(word in doc) / total words in doc
        ```

        ### IDF — Inverse Document Frequency
        How rare is the word across **all** documents?
        ```
        IDF(word) = log(total docs / docs containing word)
        ```
        Common words like "the" → low IDF (appears everywhere)
        Rare words like "WINNER" → high IDF (distinctive signal)

        ### TF-IDF Score
        ```
        TF-IDF = TF × IDF
        ```
        A word scores high if it appears often in *this* message but rarely across the dataset — exactly the pattern spam keywords follow!

        ### Why TF-IDF for Spam?
        Words like **"FREE"**, **"WINNER"**, **"URGENT"**, **"CLAIM"** appear frequently in spam but rarely in legitimate messages — TF-IDF captures this perfectly.
        """)

    with tab4:
        st.markdown("""
        ## 📊 Multinomial Naïve Bayes

        ### Bayes' Theorem
        ```
        P(Spam | message) ∝ P(message | Spam) × P(Spam)
        ```

        The model asks: *Given this message, what is the probability it is spam?*

        ### Why "Naïve"?
        It assumes each word is **independent** of all others. This is "naïve" but works remarkably well for text classification.

        ### Why "Multinomial"?
        It works with word **counts / frequencies** (as produced by TF-IDF), making it ideal for NLP tasks.

        ### Strengths for Spam Detection
        | Feature | Benefit |
        |---------|---------|
        | **Fast training** | Trains in milliseconds even on large datasets |
        | **Low data needs** | Works well with small training sets |
        | **Probabilistic** | Returns confidence scores, not just labels |
        | **Handles high dimensions** | TF-IDF produces thousands of features |
        | **Proven baseline** | Industry standard for text classification |

        ### Laplace Smoothing (α = 0.1)
        Prevents zero-probability for unseen words:
        ```
        P(word | class) = (count + α) / (total_words + α × vocab_size)
        ```
        """)

    with tab5:
        st.markdown("""
        ## 🚀 Future Improvements

        ### Model Enhancements
        - 🧠 **Deep Learning** — LSTM or BERT-based classifier for context understanding
        - 🔗 **Ensemble Methods** — Combine Naïve Bayes + SVM + Random Forest
        - 📊 **Active Learning** — Continuously improve with user feedback
        - 🌍 **Multi-language** — Support Hindi, Spanish, and other languages

        ### Feature Engineering
        - 📎 **Attachment Analysis** — Scan email attachments for malicious content
        - 🔗 **URL Reputation** — Check URLs against threat intelligence databases
        - 👤 **Sender Reputation** — Factor in sender history and domain age
        - ⏰ **Temporal Patterns** — Detect spam campaigns by timing analysis

        ### Application Extensions
        - 📱 **Mobile App** — Android/iOS spam SMS filter
        - 🌐 **Browser Extension** — Real-time email scanning
        - 📡 **REST API** — Expose as a microservice for third-party integration
        - 🔔 **Real-time Pipeline** — Kafka + Spark Streaming for enterprise email
        - 📊 **Admin Dashboard** — Track spam trends and model drift over time
        """)

    st.markdown("""<div class='footer'>🛡️ Spam Email Classifier · Aditya Raj · Parul University</div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE : CONTACT
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📬 Contact":
    st.markdown("""
    <div class='page-header'>
        <h1>📬 Contact</h1>
        <p>Get in touch with the developer.</p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([2, 3])

    with left:
        st.markdown("""
        <div style='background:white;border:1px solid #E5E7EB;border-radius:16px;padding:2rem;'>
            <div style='font-size:4rem;text-align:center;margin-bottom:1rem;'>👨‍💻</div>
            <h2 style='text-align:center;margin:0 0 .25rem;font-size:1.3rem;'>Aditya Raj</h2>
            <p style='text-align:center;color:#6B7280;font-size:.9rem;margin:0 0 1.5rem;'>MCA Student · AI & ML Specialization</p>
            <hr style='border:1px solid #F3F4F6;'>
            <div style='font-size:.9rem;'>
                <div style='padding:.5rem 0;'>🏛️ <strong>University:</strong> Parul University, Gujarat</div>
                <div style='padding:.5rem 0;'>📚 <strong>Program:</strong> MCA (AI & ML)</div>
                <div style='padding:.5rem 0;'>📍 <strong>Location:</strong> India</div>
                <div style='padding:.5rem 0;'>💼 <strong>Open to:</strong> AI/ML Internships</div>
                <div style='padding:.5rem 0;'>📧 <strong>Email:</strong> aditya.raj@example.com</div>
                <div style='padding:.5rem 0;'>💻 <strong>GitHub:</strong> github.com/adityaraj-ai</div>
                <div style='padding:.5rem 0;'>🔗 <strong>LinkedIn:</strong> linkedin.com/in/aditya-raj</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-title">🚀 Other Projects</div>', unsafe_allow_html=True)
        projects = [
            ("🌶️ The Taste of Kashi",    "Cultural food discovery platform for Varanasi cuisine — FastAPI + Supabase + React"),
            ("💬 ChatSphere",              "Java 17 + JavaFX desktop chat app with TCP sockets, MySQL, BCrypt auth"),
            ("📋 PlacementOS Pro",         "Full-stack React + Supabase placement tracker with AI mentor feedback"),
            ("🎙️ EVA AI",                 "Python voice assistant with Gemini API, wake-word detection, Windows system control"),
            ("🗣️ SpeakUp AI",             "FastAPI English speaking practice system with XP/streak tracking"),
        ]
        for title, desc in projects:
            st.markdown(f"""
            <div style='background:white;border:1px solid #E5E7EB;border-radius:12px;
                        padding:1rem 1.25rem;margin-bottom:.75rem;'>
                <div style='font-weight:700;font-size:.95rem;margin-bottom:.25rem;'>{title}</div>
                <div style='color:#6B7280;font-size:.85rem;'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class='info-box' style='margin-top:1rem;'>
            <strong>Looking for:</strong> AI/ML or Full-Stack internship opportunities.<br>
            Feel free to reach out for collaborations or internship queries!
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""<div class='footer'>🛡️ Spam Email Classifier · Aditya Raj · Parul University</div>""", unsafe_allow_html=True)
