import re, random
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score
)
import matplotlib.pyplot as plt
import seaborn as sns


RANDOM_STATE = 42
random.seed(RANDOM_STATE); np.random.seed(RANDOM_STATE); torch.manual_seed(RANDOM_STATE)

ROOT  = Path(__file__).resolve().parents[1]
PROC  = ROOT / "data" / "processed"
ART   = ROOT / "artifacts"
PLOTS = ART  / "plots"
for p in (ART, PLOTS):
    p.mkdir(parents=True, exist_ok=True)


def clean_text(s: str) -> str:
    s = re.sub(r'https?://\S+|www\.\S+', ' ', str(s))
    s = re.sub(r'\d+', ' ', s)
    s = re.sub(r'[^A-Za-z\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip().lower()
    return s

def tokenize(s):
    return str(s).strip().split()

def build_vocab(texts, max_vocab=60000, min_freq=2):
    from collections import Counter
    cnt = Counter()
    for t in texts:
        toks = tokenize(t)
        if not toks:
            continue
        cnt.update(toks)
    vocab = {"<PAD>":0, "<UNK>":1}
    for w, f in cnt.most_common(max_vocab):
        if f < min_freq:
            break
        if w not in vocab:
            vocab[w] = len(vocab)
    return vocab

def numericalize(s, vocab):
    return [vocab.get(tok, vocab["<UNK>"]) for tok in tokenize(s)]


class NewsDS(Dataset):
    def __init__(self, texts, labels, vocab, max_len=400):
        self.labels = labels.astype(np.int64)
        self.vocab = vocab
        self.max_len = max_len
        self.seqs = [self._pad(numericalize(t, vocab)) for t in texts]

    def _pad(self, ids):
        ids = ids[:self.max_len]
        return np.array(ids + [0] * (self.max_len - len(ids)), dtype=np.int64)

    def __len__(self): 
        return len(self.labels)

    def __getitem__(self, i):
        return self.seqs[i], self.labels[i]


class LSTMModel(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden=128):
        super().__init__()
        self.emb  = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc1  = nn.Linear(hidden * 2, 128)
        self.drop = nn.Dropout(0.3)
        self.out  = nn.Linear(128, 1)

    def forward(self, x):
        x = self.emb(x)                  
        x, _ = self.lstm(x)              
        x = x.transpose(1, 2)            
        x = self.pool(x).squeeze(-1)     
        x = torch.relu(self.fc1(x))
        x = self.drop(x)
        return self.out(x).squeeze(-1)   


def save_roc_pr(y_true, y_score, name_base):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    plt.figure()
    plt.plot(fpr, tpr); plt.plot([0,1],[0,1],'--')
    plt.title(f"ROC - {name_base} (AUC={auc:.3f})"); plt.xlabel("FPR"); plt.ylabel("TPR")
    out = PLOTS / f"{name_base}_roc.png"; plt.savefig(out, bbox_inches="tight", dpi=150); plt.close()

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    plt.figure()
    plt.plot(rec, prec); plt.title(f"PR - {name_base} (AP={ap:.3f})"); plt.xlabel("Recall"); plt.ylabel("Precision")
    out = PLOTS / f"{name_base}_pr.png"; plt.savefig(out, bbox_inches="tight", dpi=150); plt.close()

def save_cm(y_true, y_pred, title, fname):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title); plt.xlabel("Predicted"); plt.ylabel("True")
    out = PLOTS / fname; plt.savefig(out, bbox_inches="tight", dpi=150); plt.close()


def main():
    df = pd.read_csv(PROC / "fake_news_clean.csv")

    tr, te = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"])
    tr, va = train_test_split(tr, test_size=0.2, random_state=RANDOM_STATE, stratify=tr["label"])

    for name, d in (("train", tr), ("val", va), ("test", te)):
        if "text_clean" not in d.columns:
            if "text" not in d.columns:
                raise KeyError("Saknar både 'text_clean' och 'text' i dataframe.")
            d["text_clean"] = d["text"].map(clean_text)
        d["text_clean"] = d["text_clean"].fillna("").astype(str)
        d = d[~d["text_clean"].str.strip().eq("")]
        d = d[~d["text_clean"].str.strip().str.lower().eq("nan")]
        d.reset_index(drop=True, inplace=True)
        if name == "train": tr = d
        elif name == "val": va = d
        else: te = d

    vocab = build_vocab(tr["text_clean"].tolist(), max_vocab=60000, min_freq=2)

    train_ds = NewsDS(tr["text_clean"].tolist(), tr["label"].values, vocab)
    val_ds   = NewsDS(va["text_clean"].tolist(), va["label"].values, vocab)
    test_ds  = NewsDS(te["text_clean"].tolist(), te["label"].values, vocab)

    def make_loader(ds, bs, shuffle=False):
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=0)

    tr_loader = make_loader(train_ds, 128, shuffle=True)
    va_loader = make_loader(val_ds,   256)
    te_loader = make_loader(test_ds,  256)

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Device:", device)

    model = LSTMModel(vocab_size=len(vocab)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    best_va_acc = 0.0

    for epoch in range(8):
        model.train()
        for xb, yb in tqdm(tr_loader, desc=f"Epoch {epoch+1}"):
            xb = xb.to(device)
            yb = yb.float().to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

        model.eval()
        all_p, all_y = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb = xb.to(device); yb = yb.float().to(device)
                p = torch.sigmoid(model(xb))
                all_p.append(p.cpu().numpy()); all_y.append(yb.cpu().numpy())
        probs = np.concatenate(all_p); y = np.concatenate(all_y)
        acc = ((probs >= 0.5).astype(int) == y).mean()
        print(f"[Epoch {epoch+1}] Val-acc: {acc:.4f}")

        if acc > best_va_acc:
            best_va_acc = acc
            torch.save({"model": model.state_dict(), "vocab": vocab}, ART / "lstm.pt")
            print(f"  ✓ Sparade bästamodell till {ART/'lstm.pt'}")

    ckpt = torch.load(ART / "lstm.pt", map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    all_p, all_y = [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            xb = xb.to(device); yb = yb.float().to(device)
            p = torch.sigmoid(model(xb))
            all_p.append(p.cpu().numpy()); all_y.append(yb.cpu().numpy())
    probs = np.concatenate(all_p); y = np.concatenate(all_y)
    y_pred = (probs >= 0.5).astype(int)

    print(classification_report(y, y_pred, digits=4))
    save_cm(y, y_pred, "Confusion Matrix - LSTM", "lstm_cm.png")
    save_roc_pr(y, probs, "lstm")

if __name__ == "__main__":
    main()

