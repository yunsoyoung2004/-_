from __future__ import annotations
import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from config import SERVICES, OUTPUTS
from dapa_client import fetch_service
from build_index import load_raw_items
from defenseq_rules import enrich_report_rows

def search_similar(df, query, topk=10):
    if df.empty:
        return df
    texts = df["search_text"].fillna("").astype(str).tolist()
    vect = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, max_features=50000)
    X = vect.fit_transform(texts + [query])
    sim = cosine_similarity(X[-1], X[:-1]).ravel()
    out = df.copy()
    out["similarity"] = sim
    return out.sort_values("similarity", ascending=False).head(topk).reset_index(drop=True)

def write_md(report, query):
    lines = ["# DefenseQ-Plan MVP Report", "", "## Query", f"- {query}", "", "## Top Cases"]
    for i, r in report.iterrows():
        lines += [
            "", f"### {i+1}. {str(r.get('title_text',''))[:120]}",
            f"- source: {r.get('kind')} / {r.get('service')}",
            f"- date: {r.get('date','')}",
            f"- similarity: {r.get('similarity',0):.4f}",
            f"- risk: {r.get('risk_level')} ({r.get('quality_risk_score',0):.3f})",
            f"- tags: {r.get('risk_tags')}",
            f"- CQE: {r.get('cqe_candidates')}",
            f"- QCG: {r.get('qcg_recommended')}",
        ]
    path = OUTPUTS / "defenseq_plan_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("saved:", path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="무인기 통신장비 RF 센서")
    ap.add_argument("--rows", type=int, default=100)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--skip-fetch", action="store_true")
    args = ap.parse_args()

    if not args.skip_fetch:
        print("[1] Fetch DAPA APIs")
        for service in SERVICES:
            try:
                res = fetch_service(service, rows=args.rows)
                print(service, "status:", res["status"], "items:", res["n_items"], "op:", res["operation"])
            except Exception as e:
                print(service, "failed:", e)

    print("[2] Build index")
    df = load_raw_items()

    print("[3] Search and enrich")
    top = search_similar(df, args.query, args.topk * 4)

    # ????? ???? ?? ???/??? ?? ? ??
    bad_terms = ["TF", "???", "???", "????", "????"]
    title_series = top["title_text"].fillna("").astype(str)

    # regex? ?? ?? ??? ?? ??? ?????.
    # Windows/?? ??? ?? ???? ??? ???? ??? ?? ??.
    mask_bad = False
    for term in bad_terms:
        mask_bad = mask_bad | title_series.str.contains(term, regex=False, na=False)

    top = top[~mask_bad]
    top = top.drop_duplicates(subset=["title_text"]).head(args.topk).reset_index(drop=True)

    print("[4] DefenseQC checklist generation")
    report = enrich_report_rows(top)
    out = OUTPUTS / "defenseq_plan_report.csv"
    report.to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out, report.shape)
    write_md(report, args.query)

    if len(report):
        print(report[["kind","title_text","similarity","risk_level","risk_tags","cqe_candidates"]].to_string(index=False))

if __name__ == "__main__":
    main()
