import os, re, json
import numpy as np 
import pandas as pd 
from pathlib import Path 
from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (confusion_matrix, classification_report, 
                             roc_curve, roc_auc_score, 
                             precision_recall_curve, average_precision_score)

import joblib 
from nltk.corpus import stopwords

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
ART = ROOT / "artifacts"
for p in [PROC, ART]:
    p.mkdir(parents=True, exist_ok=True)

def clean_text(s: str) -> str:
    s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
    s = re.sub(r'\d+', ' ', s)
    s = re.sub(r"[^A-Za-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s 

def load_and_prepare() :
    true_path = RAW / "True.csv"
    fake_path = RAW / "Fake.csv"
    if not true_path.exists() or not fake_path.exists():
        raise FileNotFoundError("Lägg True.csv och Fake.csv i data/raw/")
    
    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    def unify(df):
        cols = [c.lower() for c in df.columns]
        df.columns = cols
        if "text" in df.columns and "title" in df.columns:
            df["text"] = df["title"].astype(str) + ". " + df["text"].astype(str)
        elif "text" not in df.columns and "title" in df.columns:
            df["text"] = df["title"].astype(str)
        return df 
    
    true_df = unify(true_df)
    fake_df = unify(fake_df)

    true_df["label"] = 1
    fake_df["label"] = 0

    df = pd.concat([true_df[["text","label"]], fake_df[["text","label"]]], ignore_index=True)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[~df["text"].str.strip().eq("")]
    df["text_clean"] = df["text"].apply(clean_text)
    df.to_csv(PROC / "fake_news_clean.csv", index=False)
    return df

def split(df):
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"])
    train_df, val_df  = train_test_split(train_df, test_size=0.2, random_state=RANDOM_STATE, stratify=train_df["label"])
    return train_df, val_df, test_df

def plot_cm(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.show()

def plot_roc_pr(y_true, y_score, name):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    plt.plot(fpr, tpr); plt.plot([0,1],[0,1],'--')
    plt.title(f"ROC - {name} (AUC={auc:.3f})"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.show()

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    plt.plot(rec, prec)
    plt.title(f"Precision-Recall - {name} (AP={ap:.3f})"); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.show()

def main():
    print("1) Laddar och förbereder data...")
    df = load_and_prepare()
    print(df.head())

    print("2) Train/Val/Test split...")
    train_df, val_df, test_df = split(df)
    print(train_df.shape, val_df.shape, test_df.shape)
    
    print("3) Vektoriserar text...")
    tfidf = TfidfVectorizer(max_features=50_000, ngram_range=(1,2), min_df=2, stop_words="english")
    X_train = tfidf.fit_transform(train_df["text_clean"])
    X_val   = tfidf.transform(val_df["text_clean"])
    X_test  = tfidf.transform(test_df["text_clean"])

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    print("4) Tränar Logistic Regression...")
    logreg = LogisticRegression(max_iter=2000, n_jobs=-1)
    logreg.fit(X_train, y_train)
    print("Valresultat: (LogReg)")
    y_pred_val = logreg.predict(X_val)
    print(classification_report(y_val, y_pred_val, digits=4))
    plot_cm(y_val, y_pred_val, "Confusion Matrix - LogReg (val)")
    y_score_val = logreg.predict_proba(X_val)[:,1]
    plot_roc_pr(y_val, y_score_val, "LogReg (val)")

    print("Testresultat (LogReg):")
    y_pred = logreg.predict(X_test)
    print(classification_report(y_test, y_pred, digits=4))
    plot_cm(y_test, y_pred, "Confusion Matrix - LogReg (test)")
    y_score = logreg.predict_proba(X_test)[:,1]
    plot_roc_pr(y_test, y_score, "LogReg (test)")

    print("4b) Tränar Linear SVM...")
    svm = LinearSVC()
    svm.fit(X_train, y_train)
    print("Valresultat: (SVM): ")
    print(classification_report(y_val, svm.predict(X_val), digits=4))
    print("Testresultat (SVM):")
    print(classification_report(y_test, svm.predict(X_test), digits=4))


    joblib.dump(tfidf, ART / "tfidf.joblib")
    joblib.dump(logreg, ART / "logreg.joblib")
    joblib.dump(svm, ART / "linear_svc.joblib")
    print(f"Artefakter sparade i {ART}")

    feature_names = np.array(tfidf.get_feature_names_out())
    coefs = logreg.coef_[0]
    top_pos_idx = np.argsort(coefs)[-20:]
    top_neg_idx = np.argsort(coefs)[:20]
    print("\nTop ord → REAL (positiva):")
    for idx in reversed(top_pos_idx): print(f"{feature_names[idx]:<25} {coefs[idx]:.3f}")
    print("\nTop ord → FAKE (negativa):")
    for idx in top_neg_idx: print(f"{feature_names[idx]:<25} {coefs[idx]:.3f}")

if __name__ == "__main__":
    main()

    