from pathlib import Path
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "outputs" / "defenseqc_ai_risk_model.joblib"


def train_ai_risk_model():
    from defenseq_rules import enrich_report_rows

    index_path = ROOT / "data" / "processed" / "dapa_unified_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing index file: {index_path}")

    df = pd.read_csv(index_path)
    labeled = enrich_report_rows(df)

    labeled["model_text"] = (
        labeled["title_text"].fillna("").astype(str)
        + " "
        + labeled["search_text"].fillna("").astype(str)
    )

    labeled = labeled[labeled["model_text"].str.strip() != ""].copy()
    labeled = labeled[labeled["qc_decision"].notna()].copy()

    X = labeled["model_text"]
    y = labeled["qc_decision"]

    if y.nunique() < 2:
        raise RuntimeError("Need at least 2 classes to train AI risk model.")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=1,
            max_features=30000
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    model.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    info = {
        "train_rows": int(len(labeled)),
        "label_counts": {str(k): int(v) for k, v in y.value_counts().to_dict().items()},
        "model_path": str(MODEL_PATH),
        "status": "trained"
    }

    return model, info


def load_or_train_ai_risk_model():
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
        return model, {
            "model_path": str(MODEL_PATH),
            "status": "loaded"
        }

    return train_ai_risk_model()


def predict_ai_risk(text: str):
    model, info = load_or_train_ai_risk_model()

    text = (text or "").strip()
    if not text:
        return {
            "ai_decision": "No input",
            "confidence": None,
            "probabilities": {},
            "info": info,
        }

    pred = model.predict([text])[0]

    probs = {}
    confidence = None

    if hasattr(model.named_steps["clf"], "predict_proba"):
        classes = model.named_steps["clf"].classes_
        p = model.predict_proba([text])[0]
        probs = {str(c): round(float(v), 4) for c, v in zip(classes, p)}
        confidence = round(float(max(p)), 4)

    return {
        "ai_decision": str(pred),
        "confidence": confidence,
        "probabilities": probs,
        "info": info,
    }
