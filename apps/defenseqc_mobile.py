
from pathlib import Path
import json
import tempfile
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def K(x: str) -> str:
    return x.encode("ascii").decode("unicode_escape")


st.set_page_config(
    page_title="DefenseQC Copilot",
    page_icon="QC",
    layout="centered",
)

ROOT = Path(__file__).resolve().parents[1]

import sys
SRC_PATH = ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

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
.top-row {
    display:flex;
    justify-content:space-between;
    align-items:center;
    margin-bottom:0.8rem;
}
.logo {
    width:44px;
    height:44px;
    border-radius:14px;
    background:#eaf6ea;
    border:1px solid #cfe8cf;
    display:flex;
    align-items:center;
    justify-content:center;
    font-weight:900;
    color:#2e7d32;
}
.profile {
    width:42px;
    height:42px;
    border-radius:50%;
    background:#f9fafb;
    border:1px solid #e5e7eb;
    display:flex;
    align-items:center;
    justify-content:center;
}
.title {
    font-size:2rem;
    font-weight:900;
    line-height:1.1;
    margin-bottom:0.2rem;
}
.green { color:#2e7d32; }
.subtitle {
    color:#6b7280;
    font-size:1rem;
    margin-bottom:1.1rem;
}
.card {
    background:#ffffff;
    border:1px solid #e5e7eb;
    border-radius:26px;
    padding:1.15rem 0.75rem;
    min-height:178px;
    box-shadow:0 8px 22px rgba(15,23,42,0.06);
    text-align:center;
    margin-bottom:0.9rem;
}
.icon {
    width:72px;
    height:72px;
    border-radius:50%;
    background:#edf7ed;
    display:inline-flex;
    align-items:center;
    justify-content:center;
    font-size:2rem;
    margin-bottom:0.7rem;
}
.card-title {
    font-size:1.15rem;
    font-weight:900;
    margin-bottom:0.35rem;
}
.card-desc {
    color:#6b7280;
    font-size:0.86rem;
    line-height:1.45;
}
.quick {
    border-radius:999px;
    padding:0.9rem 0.9rem;
    background:#f2fbf2;
    border:1px solid #d8ead8;
    color:#374151;
    text-align:center;
    margin-top:0.8rem;
    font-size:0.9rem;
}
.result-card {
    background:#ffffff;
    border:1px solid #e5e7eb;
    border-radius:18px;
    padding:0.95rem;
    box-shadow:0 4px 14px rgba(15,23,42,0.04);
    margin-bottom:0.8rem;
}
.result-title {
    font-weight:800;
    font-size:0.98rem;
    margin-bottom:0.45rem;
}
.muted {
    color:#6b7280;
    font-size:0.84rem;
}
.badge-red {
    display:inline-block;
    background:#fee2e2;
    color:#991b1b;
    border-radius:999px;
    padding:0.18rem 0.55rem;
    font-size:0.78rem;
    font-weight:900;
}
.badge-yellow {
    display:inline-block;
    background:#fef3c7;
    color:#92400e;
    border-radius:999px;
    padding:0.18rem 0.55rem;
    font-size:0.78rem;
    font-weight:900;
}
.badge-green {
    display:inline-block;
    background:#dcfce7;
    color:#166534;
    border-radius:999px;
    padding:0.18rem 0.55rem;
    font-size:0.78rem;
    font-weight:900;
}
.stButton > button {
    width:100%;
    border-radius:999px;
    border:1px solid #d8ead8;
    background:#f2fbf2;
    color:#2e7d32;
    font-weight:900;
}
[data-testid="stMetricValue"] {
    font-size:1.25rem;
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


def short(x, n=80):
    x = "" if pd.isna(x) else str(x)
    return x if len(x) <= n else x[:n] + "..."


def has_recheck(x):
    x = str(x)
    return ("Re-check" in x) or (K("\\uc7ac\\uac80\\uc218") in x)


def has_caution(x):
    x = str(x)
    return ("Caution" in x) or (K("\\uc8fc\\uc758") in x)


def decision_badge(decision):
    if has_recheck(decision):
        return '<span class="badge-red">' + K("\\uc7ac\\uac80\\uc218 \\ud544\\uc694") + '</span>'
    if has_caution(decision):
        return '<span class="badge-yellow">' + K("\\uc8fc\\uc758 \\uac80\\ud1a0") + '</span>'
    return '<span class="badge-green">' + K("\\uc77c\\ubc18 \\uac80\\ud1a0") + '</span>'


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
    df = load_csv(INDEX_PATH)
    if df.empty:
        return pd.DataFrame()

    df = ensure_cols(df)
    corpus = (
        df["title_text"].fillna("").astype(str)
        + " "
        + df["search_text"].fillna("").astype(str)
    ).tolist()

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=1,
        max_features=50000,
    )

    X = vectorizer.fit_transform(corpus + [query])
    sims = cosine_similarity(X[-1], X[:-1]).ravel()

    result = df.copy()
    result["similarity"] = sims
    result = result.sort_values("similarity", ascending=False).head(topk)

    try:
        from defenseq_rules import enrich_report_rows
        result = enrich_report_rows(result)
    except Exception as e:
        st.warning("DefenseQC checklist enrichment failed.")
        st.code(str(e))

    return ensure_cols(result)


def go(page):
    st.session_state["page"] = page
    st.rerun()


def render_header():
    st.markdown(
        """
<div class="top-row">
    <div class="logo">QC</div>
    <div class="profile">AI</div>
</div>
<div class="title">DefenseQC <span class="green">Copilot</span></div>
<div class="subtitle">""" + K("\\U0001f6e1\\ufe0f UAV \\u00b7 \\uad70\\uc218\\ubd80\\ud488 \\ub0a9\\ud488 \\uc804 \\ud488\\uc9c8\\uc810\\uac80 \\uc9c0\\uc6d0") + """</div>
""",
        unsafe_allow_html=True,
    )


def render_home():
    render_header()

    report_df = ensure_cols(load_csv(REPORT_PATH))

    if not report_df.empty:
        total = len(report_df)
        decisions = report_df["qc_decision"].fillna("").astype(str)
        recheck = decisions.map(has_recheck).sum()
        caution = decisions.map(has_caution).sum()
        avg_qc = pd.to_numeric(report_df["qc_score"], errors="coerce").fillna(0).mean()

        c1, c2, c3 = st.columns(3)
        c1.metric(K("\\ubd84\\uc11d"), f"{total}" + K("\\uac74"))
        c2.metric(K("\\uc7ac\\uac80\\uc218"), f"{recheck}" + K("\\uac74"))
        c3.metric("QC", f"{avg_qc:.3f}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
<div class="card">
    <div class="icon">AI</div>
    <div class="card-title">""" + K("\\uc720\\uc0ac \\uc0ac\\ub840 \\uac80\\uc0c9") + """</div>
    <div class="card-desc">""" + K("\\ubc29\\uc704\\uc0ac\\uc5c5\\uccad \\uc870\\ub2ec \\uc0ac\\ub840 \\uac80\\uc0c9") + """</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button(K("\\uac80\\uc0c9\\ud558\\uae30"), key="btn_search"):
            go("search")

    with col2:
        st.markdown(
            """
<div class="card">
    <div class="icon">AI</div>
    <div class="card-title">""" + K("AI \\uc7ac\\uac80\\uc218 \\uc608\\uce21") + """</div>
    <div class="card-desc">""" + K("\\ub0a9\\ud488 \\uc804 \\uc704\\ud5d8\\ub3c4 \\uc608\\uce21") + """</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button(K("\\uc608\\uce21\\ud558\\uae30"), key="btn_ai"):
            go("ai")

    col3, col4 = st.columns(2)

    with col3:
        st.markdown(
            """
<div class="card">
    <div class="icon">AI</div>
    <div class="card-title">""" + K("\\ubb38\\uc11c\\u00b7\\ub77c\\ubca8 OCR") + """</div>
    <div class="card-desc">""" + K("\\uc2dc\\ud5d8\\uc131\\uc801\\uc11c\\u00b7\\ub77c\\ubca8 \\uac80\\ud1a0") + """</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button(K("OCR \\uac80\\ud1a0"), key="btn_ocr"):
            go("ocr")

    with col4:
        st.markdown(
            """
<div class="card">
    <div class="icon">AI</div>
    <div class="card-title">""" + K("\\uc678\\uad00 \\uc774\\uc0c1 \\ud0d0\\uc9c0") + """</div>
    <div class="card-desc">""" + K("\\uc81c\\ud488 \\uc0ac\\uc9c4 \\uc190\\uc0c1 \\uc810\\uac80") + """</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button(K("\\uc190\\uc0c1 \\ud0d0\\uc9c0"), key="btn_vision"):
            go("vision")

    st.markdown(
        """
<div class="quick">AI <b>""" + K("\\ube60\\ub978 \\uc2dc\\uc791") + """:</b> """ + K("\\ud488\\ubaa9 \\uc785\\ub825 \\u2192 \\uae30\\ub2a5 \\uc120\\ud0dd \\u2192 \\uacb0\\uacfc \\ud655\\uc778") + """</div>
""",
        unsafe_allow_html=True,
    )


def render_search():
    if st.button(K("\\u2190 \\ud648\\uc73c\\ub85c")):
        go("home")

    st.header(K("\\uc720\\uc0ac \\uc0ac\\ub840 \\uac80\\uc0c9"))
    st.caption(K("\\ubc29\\uc704\\uc0ac\\uc5c5\\uccad \\uc870\\ub2ec \\ub370\\uc774\\ud130\\uc5d0\\uc11c \\uc720\\uc0ac \\uc0ac\\ub840\\ub97c \\ucc3e\\uc2b5\\ub2c8\\ub2e4."))

    query = st.text_input(
        K("\\uac80\\uc0c9\\ud560 \\ud488\\ubaa9\\u002f\\uacc4\\uc57d \\ud0a4\\uc6cc\\ub4dc"),
        value=K("UAV \\uc13c\\uc11c \\ubaa8\\ub4c8 \\ucf00\\uc774\\ube14 \\ubc30\\ud130\\ub9ac"),
    )
    topk = st.slider(K("\\uacb0\\uacfc \\uac1c\\uc218"), 5, 30, 10, 5)

    if st.button(K("\\uac80\\uc0c9 \\uc2e4\\ud589")):
        with st.spinner(K("\\uc720\\uc0ac \\uc0ac\\ub840 \\uac80\\uc0c9 \\uc911...")):
            result = search_index(query, topk)
        st.session_state["search_result"] = result

    result = st.session_state.get("search_result", pd.DataFrame())

    if result.empty:
        st.info(K("\\uac80\\uc0c9\\uc5b4\\ub97c \\uc785\\ub825\\ud558\\uace0 \\uac80\\uc0c9 \\uc2e4\\ud589\\uc744 \\ub204\\ub974\\uc138\\uc694."))
        return

    for i, (_, row) in enumerate(result.iterrows(), start=1):
        sim = pd.to_numeric(pd.Series([row.get("similarity", 0)]), errors="coerce").fillna(0).iloc[0]
        qc = pd.to_numeric(pd.Series([row.get("qc_score", 0)]), errors="coerce").fillna(0).iloc[0]
        st.markdown(
            f"""
<div class="result-card">
    <div class="result-title">{i}. {short(row.get("title_text", ""), 90)}</div>
    {decision_badge(row.get("qc_decision", ""))}
    <div class="muted" style="margin-top:0.45rem;">
        {K("\\uc720\\uc0ac\\ub3c4")} {sim:.3f} ... QC {qc:.3f} ... {K("\\uc810\\uac80\\ud56d\\ubaa9")} {row.get("checklist_count", 0)}{K("\\uac1c")}
    </div>
    <div class="muted">{K("\\ubc94\\uc8fc")}: {short(row.get("qc_categories", ""), 90)}</div>
</div>
""",
            unsafe_allow_html=True,
        )

        checklist = parse_checklist(row.get("checklist_json", ""))
        if checklist:
            with st.expander(K("\\uc810\\uac80\\ud45c \\ubcf4\\uae30")):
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
    if st.button(K("\\u2190 \\ud648\\uc73c\\ub85c")):
        go("home")

    st.header(K("AI \\uc7ac\\uac80\\uc218 \\uc608\\uce21"))
    st.caption(K("DefenseQC \\ud310\\uc815 \\uacb0\\uacfc\\ub97c pseudo-label\\ub85c \\ud559\\uc2b5\\ud55c \\ud30c\\uc77c\\ub7ff AI \\ubaa8\\ub378\\uc785\\ub2c8\\ub2e4."))

    text = st.text_area(
        K("\\ud488\\ubaa9\\uba85\\u002f\\uacc4\\uc57d\\uc815\\ubcf4 \\uc785\\ub825"),
        value="TICN battery module cable connector UAV sensor",
        height=120,
    )

    try:
        from ai_risk_model import predict_ai_risk, train_ai_risk_model

        col1, col2 = st.columns(2)

        with col1:
            if st.button(K("AI \\uc608\\uce21 \\uc2e4\\ud589")):
                with st.spinner(K("AI \\uc608\\uce21 \\uc911...")):
                    result = predict_ai_risk(text)
                st.session_state["ai_result"] = result

        with col2:
            if st.button(K("\\ubaa8\\ub378 \\uc7ac\\ud559\\uc2b5")):
                with st.spinner(K("\\ubaa8\\ub378 \\uc7ac\\ud559\\uc2b5 \\uc911...")):
                    _, info = train_ai_risk_model()
                st.success(K("\\uc7ac\\ud559\\uc2b5 \\uc644\\ub8cc"))
                st.json(info)

        result = st.session_state.get("ai_result")
        if result:
            st.markdown("---")
            c1, c2 = st.columns(2)
            c1.metric(K("AI \\ud310\\uc815"), result["ai_decision"])
            c2.metric(K("\\uc2e0\\ub8b0\\ub3c4"), "-" if result["confidence"] is None else result["confidence"])

            st.write(K("\\ud310\\uc815\\ubcc4 \\ud655\\ub960"))
            st.json(result.get("probabilities", {}))
            st.info(K("\\ud604\\uc7ac \\ubaa8\\ub378\\uc740 \\uc2e4\\uc81c \\ubd80\\uc801\\ud569 \\uc774\\ub825\\uc774 \\uc544\\ub2c8\\ub77c DefenseQC \\uaddc\\uce59 \\uae30\\ubc18 \\ud310\\uc815\\uc744 \\ud559\\uc2b5\\ud55c \\ud30c\\uc77c\\ub7ff \\ubaa8\\ub378\\uc785\\ub2c8\\ub2e4."))

    except Exception as e:
        st.warning(K("AI \\ubaa8\\ub378\\uc744 \\ubd88\\ub7ec\\uc624\\uc9c0 \\ubabb\\ud588\\uc2b5\\ub2c8\\ub2e4."))
        st.code(str(e))


def render_ocr():
    if st.button(K("\\u2190 \\ud648\\uc73c\\ub85c")):
        go("home")

    st.header(K("\\ubb38\\uc11c\\u00b7\\ub77c\\ubca8 OCR"))
    st.caption(K("\\uc2dc\\ud5d8\\uc131\\uc801\\uc11c PDF \\ub610\\ub294 \\uc81c\\ud488 \\ub77c\\ubca8 \\uc774\\ubbf8\\uc9c0\\ub97c \\uac80\\ud1a0\\ud569\\ub2c8\\ub2e4."))

    uploaded = st.file_uploader("PDF / PNG / JPG", type=["pdf", "png", "jpg", "jpeg"])
    expected = st.text_input(K("\\ube44\\uad50\\ud560 \\ud488\\uba85\\u002f\\ubaa8\\ub378\\uba85"), value="")

    if uploaded is None:
        st.info(K("\\uc2dc\\ud5d8\\uc131\\uc801\\uc11c PDF \\ub610\\ub294 \\ub77c\\ubca8 \\uc774\\ubbf8\\uc9c0\\ub97c \\uc5c5\\ub85c\\ub4dc\\ud558\\uc138\\uc694."))
        return

    try:
        from ocr_utils import ocr_image, ocr_pdf, check_required_fields, compare_with_expected

        suffix = Path(uploaded.name).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name

        with st.spinner(K("OCR \\ubd84\\uc11d \\uc911...")):
            if suffix == ".pdf":
                ocr_text, ocr_rows = ocr_pdf(tmp_path)
            else:
                ocr_text, ocr_rows = ocr_image(tmp_path)

            summary, table = check_required_fields(ocr_text)
            compare = compare_with_expected(ocr_text, expected)

        c1, c2 = st.columns(2)
        c1.metric(K("OCR \\ud310\\uc815"), summary.get(K("OCR \\uae30\\ubc18 \\ud310\\uc815"), "-"))
        c2.metric(K("\\ub204\\ub77d \\uc758\\uc2ec"), str(summary.get(K("\\ub204\\ub77d \\uc758\\uc2ec \\ud56d\\ubaa9 \\uc218"), 0)) + K("\\uac1c"))

        st.dataframe(table, use_container_width=True, hide_index=True)

        with st.expander(K("OCR \\ucd94\\ucd9c \\ud14d\\uc2a4\\ud2b8")):
            st.text_area(K("\\ucd94\\ucd9c \\uacb0\\uacfc"), value=ocr_text, height=220)

    except Exception as e:
        st.warning(K("OCR \\ubaa8\\ub4c8 \\uc2e4\\ud589\\uc5d0 \\uc2e4\\ud328\\ud588\\uc2b5\\ub2c8\\ub2e4."))
        st.code(str(e))


def render_vision():
    if st.button(K("\\u2190 \\ud648\\uc73c\\ub85c")):
        go("home")

    st.header(K("\\uc678\\uad00 \\uc774\\uc0c1 \\ud0d0\\uc9c0"))
    st.caption(K("\\uc81c\\ud488 \\uc0ac\\uc9c4\\uc5d0\\uc11c \\uc190\\uc0c1 \\uc758\\uc2ec \\ubd80\\uc704\\ub97c \\uc810\\uac80\\ud558\\ub294 \\ud655\\uc7a5 \\uae30\\ub2a5\\uc785\\ub2c8\\ub2e4."))

    uploaded = st.file_uploader(K("\\uc81c\\ud488 \\uc678\\uad00 \\uc774\\ubbf8\\uc9c0 \\uc5c5\\ub85c\\ub4dc"), type=["png", "jpg", "jpeg"])

    if uploaded is None:
        st.info(K("\\uc81c\\ud488 \\uc0ac\\uc9c4\\uc744 \\uc5c5\\ub85c\\ub4dc\\ud558\\uba74 \\uc774\\uc0c1 \\ud0d0\\uc9c0 \\uacb0\\uacfc\\ub97c \\ud45c\\uc2dc\\ud558\\ub294 \\ud615\\ud0dc\\ub85c \\ud655\\uc7a5\\ud560 \\uc218 \\uc788\\uc2b5\\ub2c8\\ub2e4."))
        st.markdown("- MVTec AD / AD2 PatchCore\n- PaDiM / anomaly detection\n- Product damage localization")
        return

    st.image(uploaded, caption=K("\\uc5c5\\ub85c\\ub4dc\\ub41c \\uc81c\\ud488 \\uc774\\ubbf8\\uc9c0"), use_container_width=True)
    st.warning(K("\\ud604\\uc7ac \\ub370\\ubaa8\\uc5d0\\uc11c\\ub294 \\uc774\\ubbf8\\uc9c0 \\ud45c\\uc2dc\\ub9cc \\uc9c0\\uc6d0\\ud569\\ub2c8\\ub2e4. \\uc774\\ud6c4 AD2 \\ud559\\uc2b5 \\ubaa8\\ub378\\uc744 \\uc5f0\\uacb0\\ud558\\uba74 \\uc190\\uc0c1 \\uc758\\uc2ec \\uc704\\uce58\\ub97c \\ud45c\\uc2dc\\ud560 \\uc218 \\uc788\\uc2b5\\ub2c8\\ub2e4."))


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
