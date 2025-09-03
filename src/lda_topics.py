from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW  = ROOT / "data" / "raw"
ART  = ROOT / "artifacts"
PLOTS = ART / "plots"
for p in (PROC, ART, PLOTS):
    p.mkdir(parents=True, exist_ok=True)

def clean_text(s: str) -> str:
    """Enkel textstädning för fallback-läsning från RAW."""
    s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
    s = re.sub(r'\d+', ' ', s)
    s = re.sub(r"[^A-Za-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def show_topics(model, feature_names, n_top_words=12):
    """Skriv ut de mest representativa orden per topic."""
    for idx, topic in enumerate(model.components_):
        top_idx = topic.argsort()[-n_top_words:][::-1]
        terms = [feature_names[i] for i in top_idx]
        print(f"Topic {idx:02d}: {' | '.join(terms)}")

def load_dataframe() -> pd.DataFrame:
    """Läs processed CSV om den finns, annars bygg snabbt från RAW."""
    path_proc = PROC / "fake_news_clean.csv"
    if path_proc.exists():
        df = pd.read_csv(path_proc)
        if "text_clean" not in df.columns:
            if "text" not in df.columns:
                raise KeyError("Varken 'text_clean' eller 'text' finns i processed CSV.")
            df["text_clean"] = df["text"].astype(str).fillna("").map(clean_text)
        return df

    true_path, fake_path = RAW / "True.csv", RAW / "Fake.csv"
    if not true_path.exists() or not fake_path.exists():
        raise FileNotFoundError("Kör baseline först eller lägg True.csv/Fake.csv i data/raw/")
    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    for d in (true_df, fake_df):
        d.columns = [c.lower() for c in d.columns]
        if "text" in d.columns and "title" in d.columns:
            d["text"] = d["title"].astype(str) + ". " + d["text"].astype(str)
        elif "text" not in d.columns and "title" in d.columns:
            d["text"] = d["title"].astype(str)

    true_df["label"] = 1
    fake_df["label"] = 0
    df = pd.concat([true_df[["text", "label"]], fake_df[["text", "label"]]], ignore_index=True)
    df["text"] = df["text"].fillna("").astype(str)
    df["text_clean"] = df["text"].map(clean_text)
    return df

def main():
    df = load_dataframe()

    text_col = "text_clean" if "text_clean" in df.columns else "text"
    df[text_col] = df[text_col].fillna("")
    df[text_col] = df[text_col].astype(str)
    df = df[~df[text_col].str.strip().eq("")]
    df = df[~df[text_col].str.strip().str.lower().eq("nan")]
    df = df.reset_index(drop=True)

    cv = CountVectorizer(stop_words="english", max_features=20000, min_df=5)
    X = cv.fit_transform(df[text_col])

    n_topics = 10
    lda = LatentDirichletAllocation(
        n_components=n_topics, random_state=42, learning_method="batch"
    )
    lda.fit(X)

    show_topics(lda, cv.get_feature_names_out(), n_top_words=12)

    topics_words = []
    feat_names = cv.get_feature_names_out()
    for k in range(n_topics):
        comp = lda.components_[k]
        top = comp.argsort()[-12:][::-1]
        topics_words.append(", ".join(feat_names[i] for i in top))
    pd.DataFrame({"topic": list(range(n_topics)), "top_words": topics_words}).to_csv(
        PROC / "lda_topics_words.csv", index=False
    )

    doc_topic = lda.transform(X)               
    df_out = df.copy()
    df_out["topic"] = doc_topic.argmax(axis=1)
    df_out.to_csv(PROC / "fake_news_with_topics.csv", index=False)

    plt.figure()
    sns.countplot(x=df_out["topic"])
    plt.title("Dokument per LDA-topic")
    plt.xlabel("Topic")
    plt.ylabel("Antal dokument")
    out_plot = PLOTS / "lda_docs_per_topic.png"
    plt.savefig(out_plot, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"Sparat:\n - {PROC/'lda_topics_words.csv'}\n - {PROC/'fake_news_with_topics.csv'}\n - {out_plot}")

if __name__ == "__main__":
    main()
