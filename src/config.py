from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw_dapa"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"
for p in [RAW, PROCESSED, OUTPUTS]:
    p.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT / ".env")
DAPA_SERVICE_KEY = os.getenv("DAPA_SERVICE_KEY", "").strip()

SERVICES = {
    "bid_notice": {
        "base": "https://apis.data.go.kr/1690000/BidPblancInfoService",
        "candidate_ops": [
            "getDmstcCmpetBidPblancList",
            "getOutnatnCmpetBidPblancList",
            "getFcltyCmpetBidPblancList",
            "getDmstcOthbcVltrnNtatPlanList",
            "getFcltyOthbcVltrnNtatPlanList",
        ],
        "kind": "????",
    },
    "bid_result": {
        "base": "https://apis.data.go.kr/1690000/BidResultInfoService",
        "candidate_ops": [
            "getDmstcCmpetBidResultList",
            "getOutnatnCmpetBidResultList",
            "getFcltyCmpetBidResultList",
            "getDmstcOthbcVltrnNtatResultList",
            "getFcltyOthbcVltrnNtatResultList",
            "getOutnatnNtatResultList",
        ],
        "kind": "????",
    },
    "contract": {
        "base": "https://apis.data.go.kr/1690000/CntrctInfoService",
        "candidate_ops": [
            "getDmstcCntrctInfoList",
            "getOutnatnCntrctInfoList",
            "getFcltyCntrctInfoList",
        ],
        "kind": "????",
    },
    "procure_plan": {
        "base": "https://apis.data.go.kr/1690000/PrcurePlanInfoService",
        "candidate_ops": [
            "getDmstcPrcurePlanList",
            "getOutnatnPrcurePlanList",
            "getFcltyPrcurePlanList",
            "getOutnatnPrcurePlanDcsDtls",
        ],
        "kind": "????",
    },
    "overseas_bid": {
        "base": "https://apis.data.go.kr/1690000/DCAIBidInfoService",
        "candidate_ops": [
            "getDCAIBidInfoList",
        ],
        "kind": "????",
    },
    "code_inquiry": {
        "base": "https://apis.data.go.kr/1690000/CodeInqireService",
        "candidate_ops": [
            "getOrntCodeList",
        ],
        "kind": "????",
    },
}

