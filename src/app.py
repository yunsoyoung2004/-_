
from pathlib import Path
import json
import tempfile

import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="DefenseQC Copilot",
    page_icon="???",
    layout="centered",
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "outputs" / "defenseq_plan_report.csv"
INDEX_PATH = ROOT / "data" / "processed" / "dapa_unified_index.csv"


st.markdown(
    """
<style>
.block-container {
    max-width: 430px;
    padding-top: 1.2rem;
    padding-left: 1rem;
    padding-right: 1rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 2rem;
    font-weight: 800;
    line-height: 1.1;
    margin-top: 0.3rem;
    margin-bottom: 0.2rem;
}

.green {
    color: #2e7d32;
}

.subtitle {
    color: #6b7280;
    font-size: 1rem;
    margin-bottom: 1rem;
}

.top-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.logo-box {
    width: 42px;
    height: 42px;
    border-radius: 13px;
    background: #eaf6ea;
    border: 1px solid #cfe8cf;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    color: #2e7d32;
}

.profile-dot {
    width: 42px;
    height: 42px;
    border-radius: 50%;
    background: #f9fafb;
    border: 1px solid #e5e7eb;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #374151;
}

.card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 26px;
    padding: 1.1rem 0.8rem;
    min-height: 180px;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
    text-align: center;
    margin-bottom: 0.9rem;
}

.icon-circle {
    width: 74px;
    height: 74px;
    border-radius: 50%;
    background: #edf7ed;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 2rem;
    margin-bottom: 0.7rem;
}

.card-title {
    font-size: 1.17rem;
    font-weight: 800;
    margin-bottom: 0.35rem;
}

.card-desc {
    color: #6b7280;
    font-size: 0.88rem;
    line-height: 1.45;
    margin-bottom: 0.6rem;
}

.quick-box {
    border-radius: 999px;
    padding: 0.9rem 1rem;
    background: #f2fbf2;
    border: 1px solid #d8ead8;
    color: #374151;
    font-size: 0.92rem;
    text-align: center;
    margin-top: 0.8rem;
}

.metric-card {
    background: #ffffff;
    border-radius: 18px;
    border: 1px solid #e5e7eb;
    padding: 0.9rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
}

.result-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 0.95rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.8rem;
}

.result-title {
    font-weight: 750;
    font-size: 0.98rem;
    margin-bottom: 0.45rem;
}

.muted {
    color: #6b7280;
    font-size: 0.84rem;
}

.badge-red {
    display: inline-block;
    background: #fee2e2;
    color: #991b1b;
    border-radius: 999px;
    padding: 0.18rem 0.55rem;
    font-size: 0.78rem;
    font-weight: 800;
}

.badge-yellow {
    display: inline-block;
    background: #fef3c7;
    color: #92400e;
    border-radius: 999px;
    padding: 0.18rem 0.55rem;
    font-size: 0.78rem;
    font-weight: 800;
}

.badge-green {
    display: inline-block;
    background: #dcfce7;
    color: #166534;
    border-radius: 999px;
    padding: 0.18rem 0.55rem;
    font-size: 0.78rem;
    font-weight: 800;
}

.stButton > button {
    width: 100%;
    border-radius: 999px;
    border: 1px solid #d8ead8;
    background: #f2fbf2;
    color: #2e7d32;
    font-weight: 800;
}

[data-testid="stMetricValue"] {
    font-size: 1.35rem;
}

hr {
    margin-top: 1rem;
    margin-bottom: 1rem;
}
</style>
""",
    unsafe_allow_html=True,
)


def load_csv(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def ensure_cols(df: pd.DataFrame):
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


def decision_badge(decision):
    d = str(decision)
    if "Re-check" in d or "???" in d:
        return '<span class="badge-red">??? ??</span>'
    if "Caution" in d or "??" in d:
        return '<span class="badge-yellow">?? ??</span>'
    return '<span class="badge-green">?? ??</span>'


def short(x, n=75):
    x = "" if pd.isna(x) else str(x)
    return x if len(x) <= n else x[:n] + "..."


def parse_checklist(value):
    if pd.isna(value):
        return []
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
    return [line.strip() for line in text.split("\\n") if line.strip()]


def search_index(query, topk):
    index_df = load_csv(INDEX_PATH)
    if index_df.empty:
        return pd.DataFrame()

    index_df = ensure_cols(index_df)

    corpus = (
        index_df["title_text"].fillna("").astype(str)
        + " "
        + index_df["search_text"].fillna("").astype(str)
    ).tolist()

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=1,
        max_features=50000,
    )

    X = vectorizer.fit_transform(corpus + [query])
    sims = cosine_similarity(X[-1], X[:-1]).ravel()

    result = index_df.copy()
    result["similarity"] = sims
    result = result.sort_values("similarity", ascending=False).head(topk)

    try:
        from defenseq_rules import enrich_report_rows
        result = enrich_report_rows(result)
    except Exception:
        pass

    return ensure_cols(result)


def render_header():
    st.markdown(
        """
<div class="top-row">
    <div class="logo-box">QC</div>
    <div class="profile-dot">??</div>
</div>
<div class="main-title">DefenseQC <span class="green">Copilot</span></div>
<div class="subtitle">UAV ? ???? ?? ? ???? ??</div>
""",
        unsafe_allow_html=True,
    )


def go(page):
    st.session_state["page"] = page
    st.rerun()


def render_home():
    render_header()

    report_df = ensure_cols(load_csv(REPORT_PATH))

    if not report_df.empty:
        total = len(report_df)
        decisions = report_df["qc_decision"].fillna("").astype(str)
        recheck = decisions.str.contains("Re-check|???", regex=True).sum()
        caution = decisions.str.contains("Caution|??", regex=True).sum()
        avg_qc = pd.to_numeric(report_df["qc_score"], errors="coerce").fillna(0).mean()

        c1, c2, c3 = st.columns(3)
        c1.metric("??", f"{total}?")
        c2.metric("???", f"{recheck}?")
        c3.metric("QC", f"{avg_qc:.3f}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
<div class="card">
    <div class="icon-circle">??</div>
    <div class="card-title">?? ?? ??</div>
    <div class="card-desc">??? ?? ????? ?? ??? ?????.</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button("????", key="btn_search"):
            go("search")

    with col2:
        st.markdown(
            """
<div class="card">
    <div class="icon-circle">??</div>
    <div class="card-title">AI ??? ??</div>
    <div class="card-desc">?? ???? ?? ? ???? ?????.</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button("????", key="btn_ai"):
            go("ai")

    col3, col4 = st.columns(2)

    with col3:
        st.markdown(
            """
<div class="card">
    <div class="icon-circle">??</div>
    <div class="card-title">????? OCR</div>
    <div class="card-desc">?????? ?? ???? ?????.</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button("OCR ??", key="btn_ocr"):
            go("ocr")

    with col4:
        st.markdown(
            """
<div class="card">
    <div class="icon-circle">??</div>
    <div class="card-title">?? ?? ??</div>
    <div class="card-desc">?? ???? ?? ??? ?????.</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button("?? ??", key="btn_vision"):
            go("vision")

    st.markdown(
        """
<div class="quick-box">?? <b>?? ??:</b> ?? ?? ? ?? ?? ?? ? ?? ??</div>
""",
        unsafe_allow_html=True,
    )


def render_search():
    if st.button("? ???"):
        go("home")

    st.header("?? ?? ??")
    st.caption("????? ?? ????? ?? ??? ??? ??? ????.")

    query = st.text_input(
        "??? ??/?? ???",
        value="UAV ?? ?? ??? ???",
    )
    topk = st.slider("?? ??", 5, 30, 10, 5)

    if st.button("?? ??"):
        with st.spinner("?? ?? ?? ?..."):
            result = search_index(query, topk)
        st.session_state["search_result"] = result

    result = st.session_state.get("search_result", pd.DataFrame())

    if result.empty:
        st.info("???? ???? ?? ??? ?????.")
        return

    for i, (_, row) in enumerate(result.iterrows(), start=1):
        st.markdown(
            f"""
<div class="result-card">
    <div class="result-title">{i}. {short(row.get("title_text", ""), 90)}</div>
    {decision_badge(row.get("qc_decision", ""))}
    <div class="muted" style="margin-top:0.45rem;">
        ??? {float(row.get("similarity", 0)):.3f} ? QC ?? {float(row.get("qc_score", 0)):.3f} ? ???? {row.get("checklist_count", 0)}?
    </div>
    <div class="muted">??: {short(row.get("qc_categories", ""), 90)}</div>
</div>
""",
            unsafe_allow_html=True,
        )

        checklist = parse_checklist(row.get("checklist_json", ""))
        if checklist:
            with st.expander("??? ??"):
                for j, item in enumerate(checklist, start=1):
                    if isinstance(item, dict):
                        name = item.get("item") or item.get("title") or str(item)
                        desc = item.get("description") or item.get("detail") or ""
                        st.write(f"{j}. **{name}**")
                        if desc:
                            st.caption(desc)
                    else:
                        st.write(f"{j}. {item}")


def render_ai():
    if st.button("? ???"):
        go("home")

    st.header("AI ??? ??")
    st.caption("DefenseQC ?? ??? pseudo-label? ??? ??? AI ?????.")

    text = st.text_area(
        "???/???? ??",
        value="TICN battery module cable connector UAV sensor",
        height=120,
    )

    col1, col2 = st.columns(2)

    try:
        from ai_risk_model import predict_ai_risk, train_ai_risk_model

        with col1:
            if st.button("AI ?? ??"):
                with st.spinner("AI ?? ?..."):
                    result = predict_ai_risk(text)
                st.session_state["ai_result"] = result

        with col2:
            if st.button("?? ???"):
                with st.spinner("?? ??? ?..."):
                    _, info = train_ai_risk_model()
                st.success("??? ??")
                st.json(info)

        result = st.session_state.get("ai_result")
        if result:
            st.markdown("---")
            c1, c2 = st.columns(2)
            c1.metric("AI ??", result["ai_decision"])
            c2.metric("???", "-" if result["confidence"] is None else result["confidence"])

            st.write("??? ??")
            st.json(result.get("probabilities", {}))

            st.info("?? ??? ?? ??? ??? ??? DefenseQC ?? ?? ??? ??? ??? ?????.")

    except Exception as e:
        st.warning("AI ??? ???? ?????.")
        st.code(str(e))


def render_ocr():
    if st.button("? ???"):
        go("home")

    st.header("????? OCR")
    st.caption("????? PDF ?? ?? ?? ????? ???? ???? ?? ??? ?????.")

    uploaded = st.file_uploader(
        "PDF / PNG / JPG ???",
        type=["pdf", "png", "jpg", "jpeg"],
    )

    expected = st.text_input(
        "??? ??/???",
        value="",
        placeholder="?: TICN? 2??? ??",
    )

    if uploaded is None:
        st.info("????? PDF ?? ?? ???? ??????.")
        return

    try:
        from ocr_utils import ocr_image, ocr_pdf, check_required_fields, compare_with_expected

        suffix = Path(uploaded.name).suffix.lower()

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name

        with st.spinner("OCR ?? ?..."):
            if suffix == ".pdf":
                ocr_text, ocr_rows = ocr_pdf(tmp_path)
            else:
                ocr_text, ocr_rows = ocr_image(tmp_path)

            summary, table = check_required_fields(ocr_text)
            compare = compare_with_expected(ocr_text, expected)

        c1, c2 = st.columns(2)
        c1.metric("OCR ??", summary["OCR ?? ??"])
        c2.metric("?? ??", f'{summary["?? ?? ?? ?"]}?')

        if compare["???"] is not None:
            st.metric("?? ?? ???", compare["???"])
            st.caption(compare["??"])

        st.write("?? ?? ??")
        st.dataframe(table, use_container_width=True, hide_index=True)

        with st.expander("OCR ?? ???"):
            st.text_area("?? ??", value=ocr_text, height=220)

        with st.expander("OCR ?? ??"):
            st.dataframe(ocr_rows, use_container_width=True, hide_index=True)

    except Exception as e:
        st.warning("OCR ?? ??? ??????.")
        st.code(str(e))


def render_vision():
    if st.button("? ???"):
        go("home")

    st.header("?? ?? ??")
    st.caption("?? ???? ?? ?? ??? ???? ?? ?????.")

    uploaded = st.file_uploader(
        "?? ?? ??? ???",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded is None:
        st.info("?? ??? ????? ?? ?? ?? ??? ???? ??? ??? ? ????.")
        st.markdown(
            """
?? ??:
- MVTec AD / AD2 ??? ?? PatchCore ?? PaDiM ?? ??
- ?? ?? ?? ???? ???? ?? ?? ?? ??
"""
        )
        return

    st.image(uploaded, caption="???? ?? ???", use_container_width=True)
    st.warning("?? ????? ??? ??? ?????. AD2 ?? ??? ???? ?? ?? ??? ??? ? ????.")


if "page" not in st.session_state:
    st.session_state["page"] = "home"

page = st.session_state["page"]

if page == "home":
    render_home()
elif page == "search":
    render_search()
elif page == "ai":
    render_ai()
elif page == "ocr":
    render_ocr()
elif page == "vision":
    render_vision()
else:
    render_home()
