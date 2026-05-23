import pandas as pd
import numpy as np
import pickle
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# ── Config ──────────────────────────────────────────────────────────────────
DATASET_PATH = "dataset/spam.csv"
MODEL_DIR    = "model"
MODEL_PATH   = os.path.join(MODEL_DIR, "spam_model.pkl")
VEC_PATH     = os.path.join(MODEL_DIR, "vectorizer.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

# ── Load ─────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATASET_PATH, encoding='latin-1')

# Handle both common column formats
if 'v1' in df.columns and 'v2' in df.columns:
    df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})
elif 'label' in df.columns and 'text' in df.columns:
    df = df[['label', 'text']]
else:
    raise ValueError("Unrecognised column names. Expected (v1,v2) or (label,text).")

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

print(f"Dataset shape : {df.shape}")
print(f"Spam count    : {df['label_num'].sum()}")
print(f"Ham  count    : {len(df) - df['label_num'].sum()}\n")

# ── Preprocessing ─────────────────────────────────────────────────────────────
stemmer   = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [stemmer.stem(t) for t in tokens if t not in stop_words]
    return ' '.join(tokens)

df['clean_text'] = df['text'].apply(preprocess)

# ── Vectorize ─────────────────────────────────────────────────────────────────
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['clean_text'])
y = df['label_num'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Train & Evaluate ──────────────────────────────────────────────────────────
def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    acc  = accuracy_score(y_te, preds)
    prec = precision_score(y_te, preds)
    rec  = recall_score(y_te, preds)
    cm   = confusion_matrix(y_te, preds)
    print(f"── {name} ──")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  Confusion Matrix:\n{cm}\n")
    return acc, model

nb_acc,  nb_model  = evaluate("Naive Bayes",        MultinomialNB(),                       X_train, y_train, X_test, y_test)
lr_acc,  lr_model  = evaluate("Logistic Regression", LogisticRegression(max_iter=1000),    X_train, y_train, X_test, y_test)

best_model = nb_model if nb_acc >= lr_acc else lr_model
winner     = "Naive Bayes" if nb_acc >= lr_acc else "Logistic Regression"
print(f"Best model: {winner}")

# ── Save ──────────────────────────────────────────────────────────────────────
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(best_model, f)

with open(VEC_PATH, 'wb') as f:
    pickle.dump(vectorizer, f)

print(f"Model saved     → {MODEL_PATH}")
print(f"Vectorizer saved → {VEC_PATH}")