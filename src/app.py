from pathlib import Path
import json
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="DefenseQC Copilot",
    page_icon="🛡️",
    layout="wide",
)

# -----------------------------
# Style
# -----------------------------
st.markdown(
    """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.hero {
    padding: 1.4rem 1.6rem;
    border-radius: 18px;
    background: linear-gradient(135deg, #111827 0%, #1f2937 55%, #374151 100%);
    color: white;
    margin-bottom: 1rem;
}
.hero h1 {
    margin: 0;
    font-size: 2.1rem;
}
.hero p {
    margin-top: 0.6rem;
    margin-bottom: 0;
    color: #d1d5db;
    font-size: 1.02rem;
}
.card {
    padding: 1rem 1.1rem;
    border-radius: 16px;
    border: 1px solid #e5e7eb;
    background: #ffffff;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    margin-bottom: 0.9rem;
}
.card-title {
    font-weight: 700;
    font-size: 1.02rem;
    margin-bottom: 0.35rem;
}
.small-muted {
    color: #6b7280;
    font-size: 0.88rem;
}
.badge-red {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    background: #fee2e2;
    color: #991b1b;
    font-weight: 700;
    font-size: 0.78rem;
}
.badge-yellow {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    background: #fef3c7;
    color: #92400e;
    font-weight: 700;
    font-size: 0.78rem;
}
.badge-green {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    background: #dcfce7;
    color: #166534;
    font-weight: 700;
    font-size: 0.78rem;
}
.badge-gray {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    background: #e5e7eb;
    color: #374151;
    font-weight: 700;
    font-size: 0.78rem;
}
</style>
""",
    unsafe_allow_html=True,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "outputs" / "defenseq_plan_report.csv"
INDEX_PATH = ROOT / "data" / "processed" / "dapa_unified_index.csv"


# -----------------------------
# Helpers
# -----------------------------
def safe_read_csv(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def badge(decision: str):
    text = str(decision)
    if "Re-check" in text or "재검수" in text:
        return '<span class="badge-red">Re-check required</span>'
    if "Caution" in text or "주의" in text:
        return '<span class="badge-yellow">Caution review</span>'
    if "General" in text or "일반" in text:
        return '<span class="badge-green">General review</span>'
    return f'<span class="badge-gray">{text}</span>'


def short_text(x, n=120):
    x = "" if pd.isna(x) else str(x)
    return x if len(x) <= n else x[:n] + "..."


def normalize_report(df: pd.DataFrame):
    if df.empty:
        return df

    df = df.copy()

    for col in ["title_text", "search_text", "qc_decision", "qc_categories", "checklist_json"]:
        if col not in df.columns:
            df[col] = ""

    if "similarity" not in df.columns:
        df["similarity"] = 0.0

    if "qc_score" not in df.columns:
        df["qc_score"] = 0.0

    if "checklist_count" not in df.columns:
        df["checklist_count"] = 0

    return df


def parse_checklist(value):
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return value

    text = str(value).strip()
    if not text:
        return []

    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            return obj.get("items", [])
    except Exception:
        pass

    return [line.strip() for line in text.split("\n") if line.strip()]


def build_live_search(index_df: pd.DataFrame, query: str, topk: int):
    if index_df.empty:
        return pd.DataFrame()

    df = index_df.copy()

    for col in ["title_text", "search_text"]:
        if col not in df.columns:
            df[col] = ""

    corpus = (
        df["title_text"].fillna("").astype(str)
        + " "
        + df["search_text"].fillna("").astype(str)
    ).tolist()

    query = query.strip()
    if not query:
        return pd.DataFrame()

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=1,
        max_features=50000,
    )

    X = vectorizer.fit_transform(corpus + [query])
    sims = cosine_similarity(X[-1], X[:-1]).ravel()

    df["similarity"] = sims
    df = df.sort_values("similarity", ascending=False).head(topk)

    try:
        from defenseq_rules import enrich_report_rows
        df = enrich_report_rows(df)
    except Exception:
        pass

    return normalize_report(df)


def render_result_card(row, idx):
    title = short_text(row.get("title_text", ""), 180)
    decision = row.get("qc_decision", "")
    similarity = row.get("similarity", 0)
    qc_score = row.get("qc_score", 0)
    cats = row.get("qc_categories", "")
    checklist_count = row.get("checklist_count", 0)

    try:
        similarity = float(similarity)
    except Exception:
        similarity = 0.0

    try:
        qc_score = float(qc_score)
    except Exception:
        qc_score = 0.0

    st.markdown(
        f"""
<div class="card">
    <div class="card-title">{idx}. {title}</div>
    <div>{badge(decision)}</div>
    <div class="small-muted" style="margin-top:0.45rem;">
        Similarity: {similarity:.3f} · QC score: {qc_score:.3f} · Checklist items: {checklist_count}
    </div>
    <div class="small-muted" style="margin-top:0.25rem;">
        Categories: {short_text(cats, 140)}
    </div>
</div>
""",
        unsafe_allow_html=True,
    )


# -----------------------------
# Load data
# -----------------------------
report_df = normalize_report(safe_read_csv(REPORT_PATH))
index_df = safe_read_csv(INDEX_PATH)

# -----------------------------
# Header
# -----------------------------
st.markdown(
    """
<div class="hero">
    <h1>DefenseQC Copilot</h1>
    <p>AI-assisted pre-delivery quality checklist generator for UAV and defense components</p>
</div>
""",
    unsafe_allow_html=True,
)

st.caption(
    "DAPA public procurement data → similar case search → QC category inference → checklist generation → AI risk prediction"
)

# -----------------------------
# Sidebar search
# -----------------------------
st.sidebar.title("DefenseQC Search")

query = st.sidebar.text_input(
    "Procurement query",
    value="UAV sensor battery cable connector",
)

topk = st.sidebar.slider("Number of results", 5, 50, 15, 5)

run_search = st.sidebar.button("Search DAPA index", use_container_width=True)

st.sidebar.divider()
st.sidebar.caption("Tip: try queries such as battery module, cable assembly, UAV sensor, fire sensor, maintenance module.")

if run_search:
    live_df = build_live_search(index_df, query, topk)
    st.session_state["active_df"] = live_df
    st.session_state["active_query"] = query
else:
    if "active_df" not in st.session_state:
        st.session_state["active_df"] = report_df
        st.session_state["active_query"] = "Saved pipeline report"

active_df = normalize_report(st.session_state.get("active_df", report_df))
active_query = st.session_state.get("active_query", "Saved pipeline report")

# -----------------------------
# Metrics
# -----------------------------
total_cases = len(active_df)

decision_counts = active_df["qc_decision"].fillna("").astype(str).value_counts().to_dict()
recheck_count = sum(v for k, v in decision_counts.items() if "Re-check" in k or "재검수" in k)
caution_count = sum(v for k, v in decision_counts.items() if "Caution" in k or "주의" in k)
general_count = sum(v for k, v in decision_counts.items() if "General" in k or "일반" in k)

avg_qc = 0.0
if not active_df.empty and "qc_score" in active_df.columns:
    avg_qc = pd.to_numeric(active_df["qc_score"], errors="coerce").fillna(0).mean()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Cases", total_cases)
m2.metric("Re-check", recheck_count)
m3.metric("Caution", caution_count)
m4.metric("Avg QC score", f"{avg_qc:.3f}")

# -----------------------------
# Tabs
# -----------------------------
tab_search, tab_cards, tab_ai, tab_scope = st.tabs(
    ["Search Results", "Checklist Cards", "AI Risk Model", "MVP Scope"]
)

with tab_search:
    st.subheader("Search Results")
    st.write("Current query:", active_query)

    if active_df.empty:
        st.warning("No data found. Run src/run_pipeline.py first or search again.")
    else:
        show_cols = [
            c for c in [
                "title_text",
                "similarity",
                "qc_decision",
                "qc_score",
                "qc_categories",
                "checklist_count",
            ] if c in active_df.columns
        ]

        st.dataframe(
            active_df[show_cols],
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Risk Distribution")
        dist = active_df["qc_decision"].fillna("Unknown").astype(str).value_counts()
        st.bar_chart(dist)

with tab_cards:
    st.subheader("Pre-delivery QC Checklist Cards")

    if active_df.empty:
        st.warning("No checklist results available.")
    else:
        for i, (_, row) in enumerate(active_df.iterrows(), start=1):
            render_result_card(row, i)

            checklist = parse_checklist(row.get("checklist_json", ""))
            if checklist:
                with st.expander(f"Open checklist #{i}"):
                    for j, item in enumerate(checklist, start=1):
                        if isinstance(item, dict):
                            name = item.get("item") or item.get("title") or str(item)
                            desc = item.get("description") or item.get("detail") or ""
                            st.write(f"{j}. **{name}**")
                            if desc:
                                st.caption(desc)
                        else:
                            st.write(f"{j}. {item}")

with tab_ai:
    st.subheader("AI Risk Prediction Model")
    st.caption(
        "Pilot AI model: DefenseQC rule-based decisions are used as pseudo-labels. "
        "The model learns a TF-IDF + Logistic Regression classifier."
    )

    try:
        from ai_risk_model import predict_ai_risk, train_ai_risk_model

        col1, col2 = st.columns([3, 1])

        with col1:
            ai_input = st.text_area(
                "Input new procurement text",
                value=query,
                height=100,
            )

        with col2:
            retrain = st.button("Retrain model", use_container_width=True)

        if retrain:
            with st.spinner("Training AI model..."):
                model, info = train_ai_risk_model()
            st.success("Training completed.")
            st.json(info)

        if st.button("Predict risk", use_container_width=True):
            with st.spinner("Predicting..."):
                result = predict_ai_risk(ai_input)

            c1, c2 = st.columns(2)
            c1.metric("Predicted decision", result["ai_decision"])
            c2.metric("Confidence", "-" if result["confidence"] is None else result["confidence"])

            st.write("Prediction probabilities")
            st.json(result.get("probabilities", {}))

            st.info(
                "This is a pilot model. It does not replace final quality inspection. "
                "It supports pre-delivery prioritization."
            )

    except Exception as e:
        st.warning("AI model is not available.")
        st.code(str(e))

with tab_scope:
    st.subheader("MVP Scope")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown(
            """
### Current functions
- DAPA procurement data collection
- Similar procurement case search
- QC category inference
- Pre-delivery checklist generation
- Re-check risk recommendation
- Pilot AI risk classification
"""
        )

    with c2:
        st.markdown(
            """
### Next expansion
- Test certificate PDF OCR
- Product label OCR
- Exterior damage detection
- Final inspection decision support
- Human-in-the-loop checklist editing
"""
        )

    st.markdown(
        """
### Positioning
DefenseQC Copilot is not a final quality certification system.  
It is a pre-delivery inspection support tool that helps quality managers reduce missing documents, label mismatches, and overlooked checklist items.
"""
    )
