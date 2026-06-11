from pathlib import Path
import tempfile
import fitz
import easyocr
import pandas as pd
from rapidfuzz import fuzz


REQUIRED_FIELDS = {
    "품명": ["품명", "품목명", "item", "product", "part name"],
    "모델명": ["모델명", "모델", "model", "model no", "model number"],
    "시리얼번호": ["시리얼", "serial", "s/n", "sn"],
    "로트번호": ["로트", "lot", "batch"],
    "시험일자": ["시험일자", "검사일자", "date", "test date"],
    "판정결과": ["합격", "불합격", "pass", "fail", "result", "판정"],
    "시험기관": ["시험기관", "검사기관", "laboratory", "institute"],
}


def get_reader():
    return easyocr.Reader(["ko", "en"], gpu=False)


def ocr_image(image_path: str):
    reader = get_reader()
    results = reader.readtext(str(image_path))

    rows = []
    texts = []

    for bbox, text, conf in results:
        rows.append({
            "text": text,
            "confidence": float(conf),
            "bbox": str(bbox),
        })
        texts.append(text)

    return "\n".join(texts), pd.DataFrame(rows)


def pdf_to_images(pdf_path: str, out_dir: str, dpi: int = 180):
    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    image_paths = []

    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=dpi)
        img_path = out_dir / f"{pdf_path.stem}_page_{i+1}.png"
        pix.save(str(img_path))
        image_paths.append(img_path)

    return image_paths


def ocr_pdf(pdf_path: str):
    with tempfile.TemporaryDirectory() as tmp:
        image_paths = pdf_to_images(pdf_path, tmp)

        all_rows = []
        all_texts = []

        reader = get_reader()

        for page_idx, img_path in enumerate(image_paths, start=1):
            results = reader.readtext(str(img_path))

            for bbox, text, conf in results:
                all_rows.append({
                    "page": page_idx,
                    "text": text,
                    "confidence": float(conf),
                    "bbox": str(bbox),
                })
                all_texts.append(text)

    return "\n".join(all_texts), pd.DataFrame(all_rows)


def _has_keyword(text: str, keywords, threshold: int = 72):
    text_low = text.lower()

    for kw in keywords:
        kw_low = kw.lower()

        if kw_low in text_low:
            return True, kw

        score = fuzz.partial_ratio(kw_low, text_low)
        if score >= threshold:
            return True, kw

    return False, None


def check_required_fields(ocr_text: str):
    rows = []
    missing = []

    for field, keywords in REQUIRED_FIELDS.items():
        ok, matched = _has_keyword(ocr_text, keywords)

        rows.append({
            "점검항목": field,
            "상태": "확인" if ok else "누락 의심",
            "매칭 키워드": matched if matched else "",
        })

        if not ok:
            missing.append(field)

    if len(missing) >= 4:
        decision = "재검수 필요"
        risk_score = 0.85
    elif len(missing) >= 1:
        decision = "주의 검토"
        risk_score = 0.55
    else:
        decision = "일반 검토"
        risk_score = 0.20

    summary = {
        "확인 항목 수": len(REQUIRED_FIELDS) - len(missing),
        "누락 의심 항목 수": len(missing),
        "누락 의심 항목": ", ".join(missing) if missing else "없음",
        "OCR 기반 판정": decision,
        "OCR 위험 점수": risk_score,
    }

    return summary, pd.DataFrame(rows)


def compare_with_expected(ocr_text: str, expected_text: str):
    expected_text = (expected_text or "").strip()

    if not expected_text:
        return {
            "입력 기준 텍스트": "",
            "일치도": None,
            "판정": "기준 텍스트 없음",
        }

    score = fuzz.partial_ratio(expected_text.lower(), ocr_text.lower())

    if score >= 80:
        decision = "일치 가능성 높음"
    elif score >= 55:
        decision = "부분 일치"
    else:
        decision = "불일치 의심"

    return {
        "입력 기준 텍스트": expected_text,
        "일치도": round(float(score), 2),
        "판정": decision,
    }
