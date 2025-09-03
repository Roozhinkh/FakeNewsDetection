import sys
import re
from pathlib import Path
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parents[1]
ART  = ROOT / "artifacts"

def clean_text(s: str) -> str:
    s = re.sub(r'https?://\S+|www\.\S+', ' ', str(s))
    s = re.sub(r'\d+', ' ', s)
    s = re.sub(r"[^A-Za-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def load_artifacts():
    tfidf_path = ART / "tfidf.joblib"
    logreg_path = ART / "logreg.joblib"
    svm_path = ART / "linear_svc.joblib"

    for p in [tfidf_path, logreg_path, svm_path]:
        if not p.exists():
            raise FileNotFoundError(
                f"Saknar {p.name}. Har du kört baseline (python src/baseline.py) så att artefakterna skapas?"
            )

    tfidf  = joblib.load(tfidf_path)
    logreg = joblib.load(logreg_path)
    svm    = joblib.load(svm_path)
    return tfidf, logreg, svm

def logreg_predict(text, tfidf, model):
    X = tfidf.transform([clean_text(text)])
    proba = model.predict_proba(X)[0, 1]   
    pred  = int(proba >= 0.5)
    return proba, pred

def svm_predict(text, tfidf, model):
    X = tfidf.transform([clean_text(text)])
    pred = int(model.predict(X)[0])
    return pred

def main():
    if len(sys.argv) < 2:
        print('Användning: python src/predict.py "Din nyhetstext här..."')
        sys.exit(1)

    text = sys.argv[1]
    tfidf, logreg, svm = load_artifacts()

    proba_real, pred_lr = logreg_predict(text, tfidf, logreg)
    pred_svm = svm_predict(text, tfidf, svm)

    label_map = {0: "FAKE", 1: "REAL"}

    print("\n=== Prediction ===")
    print(f"Input: {text[:120]}{'...' if len(text) > 120 else ''}")
    print(f"LogReg → proba REAL: {proba_real:.4f}  | pred: {label_map[pred_lr]}")
    print(f"SVM    → pred: {label_map[pred_svm]}")
    print("==================\n")

if __name__ == "__main__":
    main()
