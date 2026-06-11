from __future__ import annotations
import json, re
from typing import Any, Dict
import pandas as pd
from config import RAW, PROCESSED

TEXT_HINTS = ["Nm", "nm", "Name", "name", "title", "Title", "prdct", "item", "bsns", "cntrct", "bid"]

def flatten(d: Dict[str, Any], prefix="") -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        nk = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, nk))
        else:
            out[nk] = v
    return out

def pick_text(flat):
    vals = []
    for k, v in flat.items():
        if any(h in k for h in TEXT_HINTS):
            s = "" if v is None else str(v).strip()
            if s and s.lower() != "none":
                vals.append(s)
    return " ".join(vals)

def pick_amount(flat):
    for k, v in flat.items():
        kl = k.lower()
        if "amt" in kl or "prce" in kl or "bdgt" in kl:
            s = re.sub(r"[^0-9.]", "", str(v))
            if s:
                try: return float(s)
                except Exception: pass
    return None

def pick_date(flat):
    for k, v in flat.items():
        kl = k.lower()
        if "date" in kl or kl.endswith("dt"):
            s = "" if v is None else str(v).strip()
            if s: return s
    return ""

def load_raw_items() -> pd.DataFrame:
    rows = []
    for p in sorted(RAW.glob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        for i, it in enumerate(obj.get("items", [])):
            if not isinstance(it, dict):
                continue
            flat = flatten(it)
            text = pick_text(flat)
            rows.append({
                "source_file": p.name,
                "service": obj.get("service", p.stem),
                "kind": obj.get("kind", p.stem),
                "operation": obj.get("operation", ""),
                "row_id": i,
                "title_text": text[:500],
                "search_text": text,
                "amount": pick_amount(flat),
                "date": pick_date(flat),
                "raw_json": json.dumps(it, ensure_ascii=False, default=str),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["source_file","service","kind","operation","row_id","title_text","search_text","amount","date","raw_json"])
    out = PROCESSED / "dapa_unified_index.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out, df.shape)
    return df

if __name__ == "__main__":
    load_raw_items()
