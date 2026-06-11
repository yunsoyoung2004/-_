from __future__ import annotations
import json
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Tuple
import requests
from config import DAPA_SERVICE_KEY, RAW, SERVICES

def _try_json(text: str):
    try:
        return json.loads(text)
    except Exception:
        return None

def _xml_to_dict(elem: ET.Element):
    children = list(elem)
    if not children:
        return elem.text
    out = {}
    for child in children:
        val = _xml_to_dict(child)
        if child.tag in out:
            if not isinstance(out[child.tag], list):
                out[child.tag] = [out[child.tag]]
            out[child.tag].append(val)
        else:
            out[child.tag] = val
    return out

def parse_response(text: str):
    js = _try_json(text)
    if js is not None:
        return js
    try:
        root = ET.fromstring(text)
        return {root.tag: _xml_to_dict(root)}
    except Exception:
        return {"raw_text": text[:2000]}

def find_items(obj: Any) -> List[dict]:
    found = []
    def walk(x):
        if isinstance(x, dict):
            for key in ["item", "items", "Item", "list", "data"]:
                if key in x:
                    v = x[key]
                    if isinstance(v, list):
                        found.extend([e for e in v if isinstance(e, dict)])
                    elif isinstance(v, dict):
                        scalar = any(not isinstance(vv, (dict, list)) for vv in v.values())
                        if scalar:
                            found.append(v)
                        walk(v)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for e in x:
                walk(e)
    walk(obj)
    uniq, seen = [], set()
    for it in found:
        s = json.dumps(it, ensure_ascii=False, sort_keys=True, default=str)
        if s not in seen:
            seen.add(s); uniq.append(it)
    return uniq

def call_url(url: str, params: Dict[str, Any], timeout: int = 25) -> Tuple[int, Any, str]:
    r = requests.get(url, params=params, timeout=timeout)
    return r.status_code, parse_response(r.text), r.url

def test_service(service_name: str, rows: int = 5) -> dict:
    spec = SERVICES[service_name]
    params = {
        "serviceKey": DAPA_SERVICE_KEY,
        "pageNo": 1,
        "numOfRows": rows,
        "type": "json",
        "_type": "json",
    }
    attempts = []
    for op in spec["candidate_ops"]:
        url = f"{spec['base'].rstrip('/')}/{op}"
        try:
            status, parsed, final_url = call_url(url, params)
            items = find_items(parsed)
            row = {
                "service": service_name, "operation": op, "status": status,
                "n_items": len(items), "url": final_url,
                "ok": status == 200 and len(items) > 0, "sample": items[:1]
            }
            attempts.append(row)
            if row["ok"]:
                row["attempts"] = attempts
                return row
        except Exception as e:
            attempts.append({
                "service": service_name, "operation": op, "status": "ERROR",
                "n_items": 0, "ok": False, "error": str(e)
            })
    return {"service": service_name, "ok": False, "attempts": attempts}

def fetch_service(service_name: str, rows: int = 100, keyword: str | None = None) -> dict:
    test = test_service(service_name, rows=min(rows, 10))
    op = test["operation"] if test.get("ok") else SERVICES[service_name]["candidate_ops"][0]
    spec = SERVICES[service_name]
    url = f"{spec['base'].rstrip('/')}/{op}"
    params = {
        "serviceKey": DAPA_SERVICE_KEY,
        "pageNo": 1,
        "numOfRows": rows,
        "type": "json",
        "_type": "json",
    }
    if keyword:
        params.update({
            "bidNtceNm": keyword, "bsnsNm": keyword, "itemNm": keyword,
            "prdctNm": keyword, "cntrctNm": keyword,
        })
    status, parsed, final_url = call_url(url, params)
    items = find_items(parsed)
    out = {
        "service": service_name, "kind": spec["kind"], "operation": op,
        "status": status, "url": final_url, "n_items": len(items),
        "items": items, "raw": parsed
    }
    (RAW / f"{service_name}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8"
    )
    return out
