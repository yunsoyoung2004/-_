
from __future__ import annotations

import pandas as pd


def u(x: str) -> str:
    return x.encode("ascii").decode("unicode_escape")


CATEGORY_KEYWORDS = {
    "UAV / unmanned system": [
        "uav", "drone", "unmanned",
        u("\\ubb34\\uc778"), u("\\ubb34\\uc778\\uae30"), u("\\ub4dc\\ub860"),
        u("\\ud45c\\uc801\\uccb4"), u("\\ubb34\\uc778\\ud56d\\uacf5\\uae30")
    ],
    "sensor / surveillance": [
        "sensor", "camera", "radar", "thermal", "surveillance", "monitor",
        u("\\uc13c\\uc11c"), u("\\uc5f4\\uc0c1"), u("\\uac10\\uc2dc"), u("\\uc815\\ucc30"),
        u("\\uce74\\uba54\\ub77c"), u("\\ub808\\uc774\\ub354"), u("\\ud0d0\\uc9c0"),
        u("\\uce21\\uc9c0"), u("\\ud654\\uc7ac\\uc6a9"), u("\\uad11\\ud559"),
        u("\\uad11\\ud559\\uae30\\uad6c"), u("\\uc0ac\\uc9c4\\uce21\\ub7c9"),
        u("\\ubaa8\\ub2c8\\ud130")
    ],
    "communication / electronics": [
        "rf", "radio", "wireless", "cable", "connector",
        u("\\ud1b5\\uc2e0"), u("\\ubb34\\uc120"), u("\\uc8fc\\ud30c\\uc218"),
        u("\\ucf00\\uc774\\ube14"), u("\\ucee4\\ub125\\ud130"), u("\\uc804\\uc7a5\\ud488"),
        u("\\uc804\\uc790"), u("2\\ucc28\\uc804\\uc9c0"), u("\\uc804\\uc1a1\\uae30"),
        u("\\ubaa8\\uc0ac\\uc804\\uc1a1\\uae30")
    ],
    "module / battery component": [
        "module", "battery", "cell",
        u("\\ubaa8\\ub4c8"), u("\\ubc30\\ud130\\ub9ac"), u("\\uc804\\uc9c0"),
        u("\\uc140 \\ubaa8\\ub4c8"), u("\\uc140\\ubaa8\\ub4c8"), u("2\\ucc28\\uc804\\uc9c0")
    ],
    "maintenance / spare parts": [
        "maintenance", "repair", "spare", "overhaul",
        u("\\uc815\\ube44"), u("\\uc218\\ub9ac"), u("\\uc218\\ub9ac\\ubd80\\uc18d"),
        u("\\uc720\\uc9c0\\ubcf4\\uc218"), u("\\ubd80\\uc18d"), u("\\uc608\\ube44\\ud488"),
        u("\\ucc3d\\uc815\\ube44"), u("\\uc131\\ub2a5\\uac1c\\ub7c9"), u("\\ubcf4\\uc218")
    ],
    "mechanical / structural component": [
        "assembly", "frame", "cover", "case",
        u("\\uc870\\ub9bd\\uccb4"), u("\\ud504\\ub808\\uc784"), u("\\ucee4\\ubc84"),
        u("\\ucf00\\uc774\\uc2a4"), u("\\uada4\\ub3c4"), u("\\uacac\\uc778"),
        u("\\uae30\\uc911\\uae30")
    ],
    "safety / hazardous item": [
        "ammunition", "explosive", "pressure", "firing",
        u("\\uac00\\uc2a4"), u("\\uc555\\ucd95\\uac00\\uc2a4"), u("\\ud0c4\\uc57d"),
        u("\\ud3ed\\ubc1c"), u("\\uc704\\ud5d8"), u("\\ubc1c\\ud654")
    ],
}


BASE_CHECKLIST = [
    {
        "category": "common",
        "section": "contract identity",
        "check_item": u("\\uacc4\\uc57d\\uc11c/\\ubc1c\\uc8fc\\uc11c\\uc758 \\ud488\\uba85, \\uc218\\ub7c9, \\ub0a9\\ud488\\uae30\\ud55c, \\ub0a9\\ud488 \\uc7a5\\uc18c\\uac00 \\ub0a9\\ud488 \\ubb38\\uc11c\\uc640 \\uc77c\\uce58\\ud558\\ub294\\uc9c0 \\ud655\\uc778"),
        "evidence": u("\\uacc4\\uc57d\\uc11c, \\ubc1c\\uc8fc\\uc11c, \\ub0a9\\ud488\\uba85\\uc138\\uc11c"),
        "method": u("\\ubb38\\uc11c \\ub300\\uc870"),
        "severity": "high",
    },
    {
        "category": "common",
        "section": "specification",
        "check_item": u("\\ubaa8\\ub378\\uba85, \\uaddc\\uaca9, \\uad6c\\uc131\\ud488 \\ubaa9\\ub85d\\uc774 \\uc694\\uad6c \\uaddc\\uaca9\\uacfc \\uc77c\\uce58\\ud558\\ub294\\uc9c0 \\ud655\\uc778"),
        "evidence": u("\\uaddc\\uaca9\\uc11c, \\ub3c4\\uba74, BOM, \\ud488\\ubaa9\\uba85\\uc138\\uc11c"),
        "method": u("\\ubb38\\uc11c \\uac80\\ud1a0"),
        "severity": "high",
    },
    {
        "category": "common",
        "section": "test certificate",
        "check_item": u("\\uc2dc\\ud5d8\\uc131\\uc801\\uc11c\\uc758 \\uc2dc\\ud5d8 \\ud56d\\ubaa9, \\uc2dc\\ud5d8\\uc77c\\uc790, \\ud310\\uc815 \\uacb0\\uacfc, \\uc2dc\\ub8cc \\uc2dd\\ubcc4\\ubc88\\ud638 \\ub204\\ub77d \\uc5ec\\ubd80 \\ud655\\uc778"),
        "evidence": u("\\uc2dc\\ud5d8\\uc131\\uc801\\uc11c, \\uac80\\uc0ac\\uc131\\uc801\\uc11c"),
        "method": u("\\ubb38\\uc11c/OCR \\uac80\\ud1a0"),
        "severity": "high",
    },
    {
        "category": "common",
        "section": "label",
        "check_item": u("\\ub77c\\ubca8\\uc758 \\ud488\\uba85, \\uc81c\\uc870\\ubc88\\ud638, \\ub85c\\ud2b8\\ubc88\\ud638, \\uc81c\\uc870\\uc77c\\uc790, \\uc5c5\\uccb4\\uba85\\uc774 \\ub0a9\\ud488 \\ubb38\\uc11c\\uc640 \\uc77c\\uce58\\ud558\\ub294\\uc9c0 \\ud655\\uc778"),
        "evidence": u("\\uc81c\\ud488 \\ub77c\\ubca8, \\ub0a9\\ud488\\uba85\\uc138\\uc11c"),
        "method": u("\\ub77c\\ubca8 OCR/\\ubb38\\uc11c \\ub300\\uc870"),
        "severity": "medium",
    },
    {
        "category": "common",
        "section": "visual inspection",
        "check_item": u("\\ud30c\\uc190, \\uade0\\uc5f4, \\ubcc0\\ud615, \\uc624\\uc5fc, \\ubd80\\uc2dd, \\ud3ec\\uc7a5 \\uc190\\uc0c1 \\ub4f1 \\uc678\\uad00 \\uc774\\uc0c1 \\uc5ec\\ubd80 \\ud655\\uc778"),
        "evidence": u("\\uc81c\\ud488 \\uc678\\uad00 \\uc774\\ubbf8\\uc9c0, \\ud3ec\\uc7a5 \\uc774\\ubbf8\\uc9c0"),
        "method": u("\\uc678\\uad00\\uac80\\uc218"),
        "severity": "medium",
    },
]


CATEGORY_CHECKLIST = {
    "UAV / unmanned system": [
        (u("\\ud504\\ub808\\uc784, \\ud504\\ub85c\\ud3a0\\ub7ec, \\ubc30\\ud130\\ub9ac \\ud329, \\uc13c\\uc11c \\ubaa8\\ub4c8, \\uc81c\\uc5b4\\uae30 \\ub4f1 \\uc8fc\\uc694 \\uad6c\\uc131\\ud488 \\ub204\\ub77d \\uc5ec\\ubd80 \\ud655\\uc778"), u("\\uad6c\\uc131\\ud488 \\ubaa9\\ub85d, \\uc678\\uad00 \\uc774\\ubbf8\\uc9c0"), u("\\uad6c\\uc131\\ud488 \\ub300\\uc870"), "high"),
        (u("\\ube44\\ud589\\uccb4 \\ud504\\ub808\\uc784, \\uc554, \\ud558\\uc6b0\\uc9d5\\uc758 \\uade0\\uc5f4, \\ubcc0\\ud615, \\uccb4\\uacb0 \\ubd88\\ub7c9 \\uc5ec\\ubd80 \\ud655\\uc778"), u("\\uc678\\uad00 \\uc774\\ubbf8\\uc9c0"), u("\\uc678\\uad00\\uac80\\uc218"), "high"),
    ],
    "sensor / surveillance": [
        (u("\\ud574\\uc0c1\\ub3c4, \\ud0d0\\uc9c0\\uac70\\ub9ac, \\uc2dc\\uc57c\\uac01, \\uad50\\uc815 \\uc5ec\\ubd80 \\ub4f1 \\ud575\\uc2ec \\uc131\\ub2a5 \\ud56d\\ubaa9\\uc774 \\uc2dc\\ud5d8\\uc131\\uc801\\uc11c\\uc5d0 \\ud3ec\\ud568\\ub418\\uc5b4 \\uc788\\ub294\\uc9c0 \\ud655\\uc778"), u("\\uc2dc\\ud5d8\\uc131\\uc801\\uc11c, \\uad50\\uc815\\uc131\\uc801\\uc11c"), u("\\ubb38\\uc11c \\uac80\\ud1a0"), "high"),
        (u("\\ub80c\\uc988, \\uc13c\\uc11c\\ubd80, \\ucf00\\uc774\\uc2f1, \\ucee4\\ub125\\ud130\\uc758 \\ud760\\uc9d1, \\uc624\\uc5fc, \\ud30c\\uc190 \\uc5ec\\ubd80 \\ud655\\uc778"), u("\\uc678\\uad00 \\uc774\\ubbf8\\uc9c0"), u("\\uc678\\uad00\\uac80\\uc218"), "medium"),
    ],
    "communication / electronics": [
        (u("\\uc8fc\\ud30c\\uc218, \\ucd9c\\ub825, \\uc778\\ud130\\ud398\\uc774\\uc2a4, \\ucf00\\uc774\\ube14/\\ucee4\\ub125\\ud130 \\uaddc\\uaca9\\uc774 \\uc694\\uad6c\\uc0ac\\ud56d\\uacfc \\uc77c\\uce58\\ud558\\ub294\\uc9c0 \\ud655\\uc778"), u("\\uaddc\\uaca9\\uc11c, \\uc2dc\\ud5d8\\uc131\\uc801\\uc11c"), u("\\ubb38\\uc11c \\uac80\\ud1a0"), "high"),
        (u("\\ucf00\\uc774\\ube14, \\ucee4\\ub125\\ud130, \\ub2e8\\uc790\\ubd80\\uc758 \\ud30c\\uc190, \\ud540 \\ud6dc, \\uccb4\\uacb0 \\ubd88\\ub7c9 \\uc5ec\\ubd80 \\ud655\\uc778"), u("\\uc678\\uad00 \\uc774\\ubbf8\\uc9c0"), u("\\uc678\\uad00\\uac80\\uc218"), "medium"),
    ],
    "module / battery component": [
        (u("\\ubaa8\\ub4c8\\uba85, \\uc140 \\uad6c\\uc131, \\uc815\\uaca9\\uc804\\uc555, \\uc6a9\\ub7c9, \\uc81c\\uc870\\uc77c\\uc790, \\uc548\\uc804\\ud45c\\uae30 \\ud655\\uc778"), u("\\ub77c\\ubca8, \\uc2dc\\ud5d8\\uc131\\uc801\\uc11c"), u("\\ub77c\\ubca8/OCR \\uac80\\ud1a0"), "high"),
        (u("\\ubc30\\ud130\\ub9ac \\ub610\\ub294 \\ubaa8\\ub4c8 \\uc678\\uad00\\uc758 \\ud33d\\ucc3d, \\uc190\\uc0c1, \\ub204\\uc561, \\ub2e8\\uc790 \\uc190\\uc0c1 \\uc5ec\\ubd80 \\ud655\\uc778"), u("\\uc678\\uad00 \\uc774\\ubbf8\\uc9c0"), u("\\uc678\\uad00\\uac80\\uc218"), "high"),
    ],
    "maintenance / spare parts": [
        (u("\\uc218\\ub9ac\\ubd80\\uc18d \\ud488\\ubc88\\uacfc \\uc801\\uc6a9 \\uc7a5\\ube44\\uac00 \\ud488\\ubaa9\\uba85\\uc138\\uc11c \\ubc0f \\ub0a9\\ud488 \\ubb38\\uc11c\\uc640 \\uc77c\\uce58\\ud558\\ub294\\uc9c0 \\ud655\\uc778"), u("\\ud488\\ubaa9\\uba85\\uc138\\uc11c, \\ub0a9\\ud488\\uba85\\uc138\\uc11c"), u("\\ubb38\\uc11c \\ub300\\uc870"), "high"),
        (u("\\uc815\\ube44/\\ucc3d\\uc815\\ube44 \\ubc94\\uc704, \\uad50\\uccb4 \\ub300\\uc0c1, \\uac80\\uc0ac \\uacb0\\uacfc \\uae30\\ub85d\\uc774 \\ucca8\\ubd80\\ub418\\uc5b4 \\uc788\\ub294\\uc9c0 \\ud655\\uc778"), u("\\uc815\\ube44\\uae30\\ub85d, \\uac80\\uc0ac\\uc131\\uc801\\uc11c"), u("\\ubb38\\uc11c \\uac80\\ud1a0"), "medium"),
    ],
    "mechanical / structural component": [
        (u("\\uce58\\uc218, \\uc7ac\\uc9c8, \\ud45c\\uba74\\ucc98\\ub9ac, \\uccb4\\uacb0\\ubd80 \\uaddc\\uaca9\\uc774 \\ub3c4\\uba74 \\ub610\\ub294 \\uaddc\\uaca9\\uc11c\\uc640 \\uc77c\\uce58\\ud558\\ub294\\uc9c0 \\ud655\\uc778"), u("\\ub3c4\\uba74, \\uac80\\uc0ac\\uc131\\uc801\\uc11c"), u("\\ubb38\\uc11c \\uac80\\ud1a0"), "high"),
        (u("\\uade0\\uc5f4, \\ubcc0\\ud615, \\ub9c8\\ubaa8, \\ubd80\\uc2dd \\ub4f1 \\uae30\\uacc4\\uc801 \\uc190\\uc0c1 \\uc758\\uc2ec \\uc5ec\\ubd80 \\ud655\\uc778"), u("\\uc678\\uad00 \\uc774\\ubbf8\\uc9c0"), u("\\uc678\\uad00\\uac80\\uc218"), "high"),
    ],
    "safety / hazardous item": [
        (u("\\uc704\\ud5d8\\ubb3c \\ucde8\\uae09, \\ubcf4\\uad00, \\uc6b4\\uc1a1 \\uad00\\ub828 \\uc548\\uc804\\ud45c\\uc9c0\\uc640 \\ubb38\\uc11c \\uad6c\\ube44 \\uc5ec\\ubd80 \\ud655\\uc778"), u("\\uc548\\uc804\\uc790\\ub8cc, \\ub77c\\ubca8, \\ud3ec\\uc7a5 \\uc774\\ubbf8\\uc9c0"), u("\\ubb38\\uc11c/\\ub77c\\ubca8 \\uac80\\ud1a0"), "high"),
    ],
}


def normalize_text(x) -> str:
    return "" if x is None else str(x)


def get_match_text(row) -> str:
    title = normalize_text(row.get("title_text", ""))
    search = normalize_text(row.get("search_text", ""))
    return f"{title} {search}"


def detect_categories(text: str):
    t = normalize_text(text).lower()
    cats = []

    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(kw.lower() in t for kw in keywords):
            cats.append(category)

    if not cats:
        cats = ["general defense item"]

    return cats[:3]


def generate_checklist(text: str):
    categories = detect_categories(text)
    rows = list(BASE_CHECKLIST)

    for cat in categories:
        for check_item, evidence, method, severity in CATEGORY_CHECKLIST.get(cat, []):
            rows.append({
                "category": cat,
                "section": cat,
                "check_item": check_item,
                "evidence": evidence,
                "method": method,
                "severity": severity,
            })

    seen = set()
    uniq = []
    for r in rows:
        key = r["check_item"]
        if key not in seen:
            seen.add(key)
            uniq.append(r)

    return uniq


def qc_score(text: str, similarity: float = 0.0, amount=None):
    categories = detect_categories(text)
    t = normalize_text(text).lower()

    score = 0.26 + 0.09 * len(categories) + 0.70 * float(similarity or 0)

    strong_terms = [
        "uav", u("\\ubb34\\uc778\\uae30"), u("\\ud45c\\uc801\\uccb4"),
        u("\\uc13c\\uc11c"), u("\\ucf00\\uc774\\ube14"), u("\\ucee4\\ub125\\ud130"),
        u("\\ubaa8\\ub4c8"), "module", u("\\ubc30\\ud130\\ub9ac"), u("\\uc804\\uc9c0"),
        u("\\ucc3d\\uc815\\ube44"), u("\\ud654\\uc7ac\\uc6a9"), u("\\uad11\\ud559"), u("\\ubc1c\\ud654")
    ]
    hit = sum(1 for kw in strong_terms if kw.lower() in t)
    score += min(0.20, 0.04 * hit)

    try:
        a = float(amount)
        if a >= 100_000_000:
            score += 0.03
        if a >= 1_000_000_000:
            score += 0.05
    except Exception:
        pass

    return max(0.0, min(1.0, score))


def qc_level(score: float):
    if score >= 0.62:
        return "Re-check required"
    if score >= 0.42:
        return "Caution review"
    return "General review"


def make_cqe_from_checklist(checklist):
    return [r["check_item"] for r in checklist if r.get("severity") == "high"][:6]


def enrich_report_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, r in df.iterrows():
        text = get_match_text(r)
        categories = detect_categories(text)
        checklist = generate_checklist(text)
        score = qc_score(text, r.get("similarity", 0), r.get("amount"))
        cqe = make_cqe_from_checklist(checklist)
        decision = qc_level(score)

        rows.append({
            **r.to_dict(),
            "qc_categories": ", ".join(categories),
            "qc_score": score,
            "qc_decision": decision,
            "checklist_count": len(checklist),
            "cqe_candidates": " | ".join(cqe),
            "qcg_recommended": u("\\uc694\\uad6c\\uc0ac\\ud56d \\uac80\\ud1a0 -> \\uc810\\uac80\\ud45c \\uc0dd\\uc131 -> \\ubb38\\uc11c/OCR \\uac80\\ud1a0 -> \\uc678\\uad00\\uac80\\uc218 -> \\uc7ac\\uac80\\uc218 \\ud310\\uc815 -> \\ub0a9\\ud488 \\uc2b9\\uc778"),
            "checklist_json": checklist,
            "risk_tags": ", ".join(categories),
            "quality_risk_score": score,
            "risk_level": "high" if score >= 0.62 else "medium" if score >= 0.42 else "low",
        })

    return pd.DataFrame(rows)
