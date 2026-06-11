from pathlib import Path
import pandas as pd
import ast
import sys

ROOT = Path(".")
SRC = ROOT / "src"
OUT = ROOT / "outputs"
DATA = ROOT / "data" / "processed"

REPORT = OUT / "defenseq_plan_report.csv"
INDEX = DATA / "dapa_unified_index.csv"
RULES = SRC / "defenseq_rules.py"
APP = SRC / "app.py"
PIPE = SRC / "run_pipeline.py"

print("=" * 80)
print("DefenseQC MVP DIAGNOSIS")
print("=" * 80)

def check_file(path):
    print(f"\n[FILE] {path}")
    if not path.exists():
        print("  MISSING")
        return None

    b = path.read_bytes()
    print(f"  size: {len(b):,} bytes")

    for enc in ["utf-8", "utf-8-sig", "cp949"]:
        try:
            txt = b.decode(enc)
            q_count = txt.count("????")
            repl_count = txt.count("\ufffd")
            print(f"  decode {enc}: OK | question-mark-block count={q_count} | replacement-char count={repl_count}")
            return txt
        except Exception as e:
            print(f"  decode {enc}: FAIL | {e}")

    print("  cannot decode")
    return None

rules_txt = check_file(RULES)
app_txt = check_file(APP)
pipe_txt = check_file(PIPE)

print("\n" + "=" * 80)
print("1) SOURCE CODE RED FLAGS")
print("=" * 80)

if rules_txt:
    red_flags = [
        "row_dict = r.to_dict()",
        "for v in row_dict.values()",
        "CATEGORY_KEYWORDS",
        "detect_categories",
        "????",
    ]
    for rf in red_flags:
        print(f"rules contains {rf!r}: {rf in rules_txt}")

    print("\n[Snippet around enrich_report_rows]")
    idx = rules_txt.find("def enrich_report_rows")
    if idx >= 0:
        print(rules_txt[idx:idx+1800])
    else:
        print("enrich_report_rows not found")

if pipe_txt:
    print("\n[Snippet around search/enrich in run_pipeline.py]")
    idx = pipe_txt.find("search_similar")
    print(pipe_txt[idx:idx+1600] if idx >= 0 else "search_similar not found")

print("\n" + "=" * 80)
print("2) DATA FILE CHECK")
print("=" * 80)

if INDEX.exists():
    idx_df = pd.read_csv(INDEX)
    print("INDEX shape:", idx_df.shape)
    print("INDEX columns:", idx_df.columns.tolist())
    cols = [c for c in ["kind", "title_text", "search_text", "raw_json"] if c in idx_df.columns]
    print("\nINDEX sample:")
    print(idx_df[cols].head(5).to_string(index=False))
else:
    print("INDEX missing:", INDEX)

if not REPORT.exists():
    print("\nREPORT missing:", REPORT)
    sys.exit(0)

df = pd.read_csv(REPORT)
print("\nREPORT shape:", df.shape)
print("REPORT columns:", df.columns.tolist())

print("\n" + "=" * 80)
print("3) REPORT DISTRIBUTION CHECK")
print("=" * 80)

if "qc_decision" in df.columns:
    print("\nqc_decision counts:")
    print(df["qc_decision"].fillna("NA").astype(str).str.strip().value_counts(dropna=False).to_string())

if "qc_score" in df.columns:
    print("\nqc_score summary:")
    print(df["qc_score"].describe().to_string())
    print("all score == 1.0:", bool((df["qc_score"] == 1.0).all()))
    print("score unique count:", df["qc_score"].nunique())

if "qc_categories" in df.columns:
    print("\nqc_categories counts:")
    print(df["qc_categories"].fillna("NA").value_counts().head(20).to_string())
    print("categories unique count:", df["qc_categories"].nunique())

if "checklist_count" in df.columns:
    print("\nchecklist_count counts:")
    print(df["checklist_count"].value_counts().sort_index().to_string())

print("\n" + "=" * 80)
print("4) ROW-LEVEL DEBUG")
print("=" * 80)

show_cols = [c for c in ["title_text", "similarity", "qc_categories", "qc_score", "qc_decision", "checklist_count"] if c in df.columns]
print(df[show_cols].head(15).to_string(index=False))

print("\n" + "=" * 80)
print("5) KEYWORD HIT DEBUG")
print("=" * 80)

keyword_groups = {
    "UAV / unmanned system": ["UAV", "uav", "drone", "unmanned", "무인", "무인기", "드론", "표적체", "비행"],
    "sensor / surveillance": ["sensor", "camera", "radar", "thermal", "surveillance", "센서", "열상", "감시", "정찰", "카메라", "레이더", "탐지", "측지", "화재용", "광학", "광학기구", "사진측량"],
    "communication / electronics": ["RF", "radio", "wireless", "cable", "connector", "module", "battery", "통신", "무선", "주파수", "케이블", "커넥터", "모듈", "전장품", "전자", "인터페이스", "2차전지", "전송기", "모사전송기", "셀 모듈", "리드 케이블", "케이블 조립체"],
    "maintenance / spare parts": ["maintenance", "repair", "spare", "overhaul", "정비", "수리", "수리부속", "유지보수", "부속", "예비품", "창정비", "성능개량", "기관/모듈", "보수"],
    "mechanical / structural component": ["assembly", "frame", "cover", "case", "track", "mechanical", "조립체", "프레임", "커버", "케이스", "궤도", "견인", "기중기", "장비"],
    "safety / hazardous item": ["ammunition", "explosive", "pressure", "가스", "압축가스", "탄약", "폭발", "위험"],
    "packaging / label / delivery": ["label", "package", "delivery", "contract", "procurement", "라벨", "포장", "납품", "계약", "구매", "조달", "품명"],
}

def hit_groups(text):
    t = "" if pd.isna(text) else str(text)
    tl = t.lower()
    result = {}
    for group, kws in keyword_groups.items():
        hits = []
        for kw in kws:
            if kw.lower() in tl:
                hits.append(kw)
        if hits:
            result[group] = hits
    return result

for i, r in df.head(15).iterrows():
    title = str(r.get("title_text", ""))
    search_text = str(r.get("search_text", ""))
    raw_json = str(r.get("raw_json", ""))

    print("\n" + "-" * 80)
    print(f"ROW {i+1}")
    print("TITLE:", title[:180])
    print("reported categories:", r.get("qc_categories", ""))
    print("score/decision:", r.get("qc_score", ""), r.get("qc_decision", ""))
    print("TITLE hits:", hit_groups(title))
    print("SEARCH_TEXT hits:", hit_groups(search_text))
    print("RAW_JSON hits:", hit_groups(raw_json))

print("\n" + "=" * 80)
print("6) CHECKLIST JSON SAMPLE")
print("=" * 80)

if "checklist_json" in df.columns:
    for i in range(min(3, len(df))):
        print(f"\nROW {i+1} checklist sample")
        raw = df.loc[i, "checklist_json"]
        try:
            checklist = ast.literal_eval(raw)
            print("items:", len(checklist))
            for item in checklist[:5]:
                print("-", item.get("category"), "|", item.get("check_item"))
        except Exception as e:
            print("cannot parse checklist_json:", e)
            print(str(raw)[:1000])

print("\n" + "=" * 80)
print("DIAGNOSIS SUMMARY")
print("=" * 80)

problems = []

if rules_txt and "????" in rules_txt:
    problems.append("rules file contains broken Korean strings '????'")

if app_txt and "????" in app_txt:
    problems.append("app file contains broken Korean strings '????'")

if "qc_categories" in df.columns and df["qc_categories"].nunique() == 1:
    problems.append("all rows have identical qc_categories: category detector is over-triggering")

if "qc_score" in df.columns and (df["qc_score"] == 1.0).all():
    problems.append("all qc_score values are 1.0: scoring is saturated")

if "checklist_count" in df.columns and df["checklist_count"].nunique() == 1 and int(df["checklist_count"].iloc[0]) >= 20:
    problems.append("all checklist_count values are high and identical: checklist generator adds every category")

if not problems:
    print("No obvious structural problem detected.")
else:
    print("Problems detected:")
    for p in problems:
        print(" -", p)

print("\nRecommended next step:")
print("Copy only DIAGNOSIS SUMMARY and 2 rows from KEYWORD HIT DEBUG.")
