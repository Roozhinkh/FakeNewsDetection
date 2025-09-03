from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score
)
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, TrainingArguments, Trainer
)
import evaluate

ROOT  = Path(__file__).resolve().parents[1]
PROC  = ROOT / "data" / "processed"
ART   = ROOT / "artifacts"
PLOTS = ART  / "plots"
for p in (ART, PLOTS):
    p.mkdir(parents=True, exist_ok=True)

MODEL_NAME   = "distilbert-base-uncased"
RANDOM_STATE = 42

def ensure_text_column(df: pd.DataFrame) -> pd.DataFrame:
    """Se till att 'text' finns och är sträng utan NaN/tomma."""
    if "text" not in df.columns:
        if "text_clean" in df.columns:
            df = df.copy()
            df["text"] = df["text_clean"].astype(str)
        else:
            raise KeyError("Varken 'text' eller 'text_clean' finns i datan.")
    df["text"] = df["text"].fillna("").astype(str)
    df = df[~df["text"].str.strip().eq("")]
    df = df.reset_index(drop=True)
    return df

def stable_softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)

def save_plots(y_true, y_score, base_name: str):
    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    plt.figure(); plt.plot(fpr, tpr); plt.plot([0,1],[0,1],'--')
    plt.title(f"ROC - {base_name} (AUC={auc:.3f})"); plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.savefig(PLOTS / f"{base_name}_roc.png", bbox_inches="tight", dpi=150); plt.close()
    # PR
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    plt.figure(); plt.plot(rec, prec)
    plt.title(f"PR - {base_name} (AP={ap:.3f})"); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.savefig(PLOTS / f"{base_name}_pr.png", bbox_inches="tight", dpi=150); plt.close()
    # CM
    cm = confusion_matrix(y_true, (y_score >= 0.5).astype(int))
    plt.figure(); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {base_name}"); plt.xlabel("Predicted"); plt.ylabel("True")
    plt.savefig(PLOTS / f"{base_name}_cm.png", bbox_inches="tight", dpi=150); plt.close()

def main():
    df = pd.read_csv(PROC / "fake_news_clean.csv")
    df = ensure_text_column(df)
    if "label" not in df.columns:
        raise KeyError("Kolumnen 'label' saknas i datan.")
    df["labels"] = df["label"].astype(int)

    tr, te = train_test_split(df[["text","labels"]], test_size=0.2, random_state=RANDOM_STATE, stratify=df["labels"])
    tr, va = train_test_split(tr, test_size=0.2, random_state=RANDOM_STATE, stratify=tr["labels"])

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=256)

    tr_ds = Dataset.from_pandas(tr.reset_index(drop=True), preserve_index=False)
    va_ds = Dataset.from_pandas(va.reset_index(drop=True), preserve_index=False)
    te_ds = Dataset.from_pandas(te.reset_index(drop=True), preserve_index=False)

    tr_ds = tr_ds.map(tokenize, batched=True, remove_columns=["text"])
    va_ds = va_ds.map(tokenize, batched=True, remove_columns=["text"])
    te_ds = te_ds.map(tokenize, batched=True, remove_columns=["text"])

    collator = DataCollatorWithPadding(tokenizer=tok)

    # 4) Metrics
    acc = evaluate.load("accuracy")
    f1  = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = stable_softmax(np.array(logits))
        p1 = probs[:, 1]
        preds = (p1 >= 0.5).astype(int)
        out = {
            "accuracy": acc.compute(predictions=preds, references=labels)["accuracy"],
            "f1":       f1.compute(predictions=preds, references=labels, average="binary")["f1"],
        }
        try:
            out["auc"] = roc_auc_score(labels, p1)
        except ValueError:
            out["auc"] = float("nan")
        return out

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    args = TrainingArguments(
    output_dir=str(ART / "bert"),
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_steps=50,
    report_to="none",
    seed=RANDOM_STATE,
)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=va_ds,
        tokenizer=tok,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    val_metrics = trainer.evaluate(eval_dataset=va_ds)
    print("Val-metrics:", val_metrics)

    trainer.save_model(ART / "bert_model")
    tok.save_pretrained(ART / "bert_model")

    preds = trainer.predict(te_ds)
    p1 = stable_softmax(np.array(preds.predictions))[:, 1]
    y_true = np.array(te_ds["labels"])
    y_pred = (p1 >= 0.5).astype(int)

    print(classification_report(y_true, y_pred, digits=4))
    save_plots(y_true, p1, "bert")

if __name__ == "__main__":
    main()
