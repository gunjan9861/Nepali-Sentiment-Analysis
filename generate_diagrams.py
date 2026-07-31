"""
generate_figures.py
Loads saved models and test data, then creates all evaluation plots.
"""

import joblib
import torch
import pandas as pd
from sklearn.metrics import classification_report
from data_loader import clean_nepali_text
from svm_model import load_svm
from transformer_model import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_device, evaluate_transformer
)
from evaluate import (
    plot_confusion_matrices,
    plot_model_comparison,
    plot_training_history,
    compute_metrics
)

def main():
    # 1. Load test data
    test_df = pd.read_csv('data/test.csv')
    test_df['text'] = test_df['text'].apply(clean_nepali_text)
    test_df = test_df[test_df['text'].str.len() > 0]
    X_test = test_df['text'].tolist()
    y_test = test_df['label'].tolist()
    label_names = ['negative', 'neutral', 'positive']

    # 2. Load SVM
    svm_pipeline = load_svm('svm_pipeline.joblib')
    svm_preds = svm_pipeline.predict(X_test)
    svm_metrics = compute_metrics(y_test, svm_preds)

    # 3. Load XLM-RoBERTa
    device = get_device()
    model = AutoModelForSequenceClassification.from_pretrained('xlmr_checkpoint')
    tokenizer = AutoTokenizer.from_pretrained('xlmr_checkpoint')
    model.to(device)
    model.eval()

    xlmr_preds, _, _ = evaluate_transformer(
        model, tokenizer, device, X_test, y_test,
        label_names=label_names
    )
    xlmr_metrics = compute_metrics(y_test, xlmr_preds)

    # 4. Plot figures
    plot_confusion_matrices(y_test, svm_preds, xlmr_preds, label_names)
    plot_model_comparison(svm_metrics, xlmr_metrics)

    # If you saved training history earlier, load it and plot
    # For now, we skip training history because it wasn't saved.
    # You can add: plot_training_history(history_dict)

    print("✅ All figures saved to ./results/")

if __name__ == '__main__':
    main()