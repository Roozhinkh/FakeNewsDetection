FAKE NEWS DETECTION (KAGGLE) - TDM SLUTPROJEKT End-to-end projekt för detektering av fake news med flera modellfamiljer: klassisk ML (TF-IDF & LogReg/SVM), topic modeling (LDA), sekventiellt deep learning (BiLSTM i PyTorch) och transformer (DistilBERT via HuggingFace Transformers). Projektet inkluderar dataförberedelse, träning, utvärdering, artefaktlagring och ett CLI-script för snabba prediktioner.

FUNKTIONALITET: 
* Dataförberedelse: Slår ihop titel + text, enkel textstädning (tar bort länkar, siffror, specialtecken) skapar data/processed/fake_news_clean.csv.
* Baseline-modeller: TF-IDF (1-2 gram) + Logistic Regression (sannolikheter, ROC/PR/CM) och Linear SVM. 
* Topic Modeling (EDA): LDA med CountVectorizer (10 topics), sparar top-ord och per-dokument-topic.
* Deep Learning: BiLSTM i PyTorch med egen vokabulär/tokenisering.
* Transformer: DistilBERT finjusteras för binär klassificering. 
* Prediktion: CLI-script (src/predict.py) för snabb klassificering av en godtycklig text.

DATASTRUKTUR:
* Lägg Kaggle-datasetet i: 
data/
    raw/
        True.csv
        Fake.csv
Koden förväntar sig engelskspråkliga texter. True.csv labelas som 1 (REAL) och Fake.csv som 0 (FAKE).

INSTALLATION:
1. Klona repo och skapa miljö:
* python -m venv .venv
* source .venv/bin/activate   ELLER venv\Scripts\activate för Windows
* pip install --upgrade pip
* pip install -r requirements.txt

2. (Valfritt) NLTK-resurser-stopwords importeras i koden men används inte. Om man inte vill använda dem senare: 
* import nltk; nltk.download('stopwords')

KÖRORDNING:
1. Baseline & dataförberedelse (skapar processed-data + artefakter):
* python src/baseline.py

2. Topic modeling (LDA):
* python src/lda_topics.py

3. BiLSTM (PyTorch):
* python src/lstm_torch.py

4. DistilBERT finjustering:
* python src/bert_finetune.py

5. Snabbprediktion (baseline-modeller):
* python src/predict.py "Your news text goes here..."

SCRIPT & ANVÄNDNING:
1. src/baseline.py
* Laddar True.csv/Fake.csv, städar text, sparar data/processed/fake_news_clean.csv.
* Train/Val/Test-split (stratifierad).
* TF-IDF (max 50k features, ngram 1–2, engelska stop-ord).
* Tränar LogReg och LinearSVC; skriver ut classification_report, visar ROC/PR/CM-plots (via plt.show()).
* Sparar artefakter:
    artifacts/tfidf.joblib
    artifacts/logreg.joblib
    artifacts/linear_svc.joblib
* Skriver ut topp-features som drar mot REAL respektive FAKE.

2. src/lda_topics.py
* Läser data/processed/fake_news_clean.csv (fallback: bygger från raw).
* CountVectorizer(stop_words="english", max_features=20000, min_df=5).
* LDA med 10 topics; skriver top-ord i terminal och till CSV.
* Output:
    data/processed/lda_topics_words.csv
    data/processed/fake_news_with_topics.csv (dominerande topic/dokument)
    artifacts/plots/lda_docs_per_topic.png

3. src/lstm_torch.py
* Bygger egen vokabulär (max 60k, min_freq=2), whitespace-tokenisering, längd 400 (pad/trunk).
* Arkitektur: Embedding → BiLSTM → MaxPool → Dense → Dropout → Sigmoid-logit.
* Tränar med AdamW + BCEWithLogitsLoss under 8 epoker; väljer bästa val-accuracy.
* Output:
    Modell: artifacts/lstm.pt (inkl. vocab i checkpoint)
    Plots: artifacts/plots/lstm_roc.png, artifacts/plots/lstm_pr.png, artifacts/plots/lstm_cm.png

4. src/bert_finetune.py
* Finjusterar distilbert-base-uncased (2 etiketter) via HuggingFace Transformers Trainer.
* Tokenisering: truncation till 256 tokens + dynamisk padding.
* Träning: epochs=2, lr=2e-5, weight_decay=0.01, seed=42.
* Metrics: accuracy, F1, AUC; sparar plots (ROC/PR/CM).
* Output:
    Modell + tokenizer: artifacts/bert_model/
    Plots: artifacts/plots/bert_roc.png, artifacts/plots/bert_pr.png, artifacts/plots/bert_cm.png

5. src/predict.py
* Laddar baseline-artefakter (tfidf.joblib, logreg.joblib, linear_svc.joblib).
* Input via CLI-argument (en textsträng).
* Skriver ut LogReg-sannolikhet för REAL + prediktioner för LogReg och SVM.

UTDATAMAPPAR & ARTEFAKTER:
data/
  processed/
    fake_news_clean.csv
    lda_topics_words.csv
    fake_news_with_topics.csv
artifacts/
  tfidf.joblib
  logreg.joblib
  linear_svc.joblib
  lstm.pt
  bert_model/
  plots/
    lda_docs_per_topic.png
    lstm_roc.png, lstm_pr.png, lstm_cm.png
    bert_roc.png, bert_pr.png, bert_cm.png

UTVÄRDERING & VISUALISERINGAR:
* Klassiska mått: classification_report (precision/recall/F1 per klass + macro/weighted).
* ROC/AUC: Tröskeloberoende prestanda, sparas för LSTM/BERT (baseline visar med plt.show()).
* Precision–Recall/AP: Viktigt vid eventuell klassobalans.
* Confusion Matrix: Visar feltyper; sparas för LSTM/BERT.
    - Tips: I baseline.py visas figurer men sparas inte. Lägg gärna till plt.savefig(...) om du vill ha dem i artifacts/plots/.

REPRODUCERBARHET:
* Seeds sätts till 42 i NumPy/PyTorch/Random där tillämpligt.
* Stratifierad train/val/test-split.
* Artefaktfiler versionerar vektoriserare och modeller för konsekvent inferens.

KÄNDA BEGRÄNSNINGAR & FÖRBÄTTRINGAR:
* Textstädning tar bort siffror och all interpunktion → potentiell informationsförlust.
* Språkantagande: Engelska stop-ord; blandade språk kan försämra resultat.
* SVM utan sannolikheter: Ingen AUC/PR (lös med CalibratedClassifierCV).
* Hyperparameter-sök saknas (TF-IDF-storlek/ngram, C, LSTM-dimensioner, BERT-epochs/lr).
* Klassobalans: Ingen explicit hantering (class weights/oversampling).
* Early stopping/loggning: LSTM/BERT kör fasta epoker; inga träningsloggar/MLflow/W&B.
* Tokenisering (LSTM): Enkel whitespace-tokenisering; överväg subword-metoder/BPE.