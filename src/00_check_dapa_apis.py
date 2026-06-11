from __future__ import annotations
import json
from config import DAPA_SERVICE_KEY, SERVICES
from dapa_client import test_service

if not DAPA_SERVICE_KEY:
    raise SystemExit("DAPA_SERVICE_KEY가 비어 있습니다. .env에 키를 입력하세요.")

print("[DAPA API CHECK]")
for name in SERVICES:
    print(f"\n--- {name} ---")
    res = test_service(name, rows=5)
    if res.get("ok"):
        print("OK:", res["operation"], "items:", res["n_items"])
        print(json.dumps(res.get("sample", []), ensure_ascii=False, indent=2)[:1500])
    else:
        print("FAIL")
        for a in res.get("attempts", []):
            print(a.get("operation"), a.get("status"), a.get("n_items"), a.get("error", ""))
