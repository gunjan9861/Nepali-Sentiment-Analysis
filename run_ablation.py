import warnings; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np, time, json
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from data_loader import clean_nepali_text
from svm_model import build_svm_pipeline

def load_split(fp):
    df = pd.read_csv(fp).dropna(subset=['text','label'])
    df['text'] = df['text'].apply(clean_nepali_text)
    df = df[df['text'].str.len()>0].reset_index(drop=True)
    return df['text'].tolist(), df['label'].tolist()

Xtr, ytr = load_split('data/train.csv')
Xval, yval = load_split('data/dev.csv')
Xte, yte = load_split('data/test.csv')

X_full = Xtr + Xval
y_full = ytr + yval
print(f"Full train+val pool: {len(X_full)} samples")

results = {}
for frac in [0.25, 0.50, 0.75, 1.00]:
    if frac < 1.0:
        X_sub, _, y_sub, _ = train_test_split(
            X_full, y_full, train_size=frac, stratify=y_full, random_state=42
        )
    else:
        X_sub, y_sub = X_full, y_full
    t0 = time.time()
    pipe = build_svm_pipeline()  # fixed C=1.0 default (no grid search, for speed/consistency across fractions)
    pipe.fit(X_sub, y_sub)
    preds = pipe.predict(Xte)
    f1 = f1_score(yte, preds, average='macro')
    acc = accuracy_score(yte, preds)
    elapsed = time.time() - t0
    results[frac] = {'n_samples': len(X_sub), 'accuracy': acc, 'f1_macro': f1, 'time_s': elapsed}
    print(f"frac={frac:.2f} | n={len(X_sub):6d} | acc={acc:.4f} | macro-F1={f1:.4f} | {elapsed:.1f}s")

with open('ablation_results.json','w') as f:
    json.dump(results, f, indent=2)
print("\nSaved ablation_results.json")
