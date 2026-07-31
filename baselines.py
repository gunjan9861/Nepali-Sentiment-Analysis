"""
baselines.py
------------
Naive Bayes (BoW) and Logistic Regression (TF-IDF) baselines referenced in the
report's Table 5.1.1 but never actually implemented anywhere in the original
codebase. Run this to reproduce those two rows for real.
"""

import pandas as pd
from data_loader import clean_nepali_text
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, classification_report
)

LABEL_NAMES = ["negative", "neutral", "positive"]


def load_split(filepath):
    df = pd.read_csv(filepath).dropna(subset=["text", "label"])
    df["text"] = df["text"].apply(clean_nepali_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df["text"].tolist(), df["label"].tolist()


def report(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"\n{'-'*60}\n{name}\n{'-'*60}")
    print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=4))
    return {"accuracy": acc, "precision_macro": prec, "recall_macro": rec, "f1_macro": f1}


def main(data_dir="data"):
    X_train, y_train = load_split(f"{data_dir}/train.csv")
    X_val, y_val = load_split(f"{data_dir}/dev.csv")
    X_test, y_test = load_split(f"{data_dir}/test.csv")
    X_full, y_full = X_train + X_val, y_train + y_val

    # Naive Bayes + Bag of Words
    cv = CountVectorizer(max_features=20000, min_df=2)
    Xtr_bow = cv.fit_transform(X_full)
    Xte_bow = cv.transform(X_test)
    nb = MultinomialNB()
    nb.fit(Xtr_bow, y_full)
    nb_metrics = report("Naive Bayes + BoW", y_test, nb.predict(Xte_bow))

    # Logistic Regression + TF-IDF
    tf = TfidfVectorizer(max_features=20000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    Xtr_tf = tf.fit_transform(X_full)
    Xte_tf = tf.transform(X_test)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    lr.fit(Xtr_tf, y_full)
    lr_metrics = report("Logistic Regression + TF-IDF", y_test, lr.predict(Xte_tf))

    return {"naive_bayes": nb_metrics, "logistic_regression": lr_metrics}


if __name__ == "__main__":
    main()
