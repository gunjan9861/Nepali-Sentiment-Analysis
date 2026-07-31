"""
main.py
-------
Complete pipeline: load splits, train SVM, train XLM-RoBERTa, evaluate, generate figures.
No dataset size experiment (to avoid errors). 
"""

import argparse
import os
import pandas as pd
from data_loader import clean_nepali_text
from svm_model import train_svm, evaluate_svm, save_svm
from transformer_model import train_transformer, evaluate_transformer, predict_single
from evaluate import compute_metrics, plot_confusion_matrices, plot_model_comparison, plot_training_history, save_results_summary

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--skip_xlmr', action='store_true')
    parser.add_argument('--demo', action='store_true')
    return parser.parse_args()

def load_split(filepath):
    df = pd.read_csv(filepath).dropna(subset=['text','label'])
    df['text'] = df['text'].apply(clean_nepali_text)
    df = df[df['text'].str.len() > 0].reset_index(drop=True)
    return df['text'].tolist(), df['label'].tolist()

def main():
    args = parse_args()
    print("\n" + "="*60)
    print("Nepali Sentiment Analysis — 3 classes (neg/neu/pos)")
    print("Dataset: Kaggle aayamoza/nepali-sentiment-analysis")
    print("="*60)
    
    # Check if splits exist
    for fname in ['train.csv', 'dev.csv', 'test.csv']:
        if not os.path.exists(os.path.join(args.data_dir, fname)):
            print(f"Missing {fname}. Run: python prepare_dataset.py first.")
            return
    
    print("\nLoading dataset splits...")
    X_train, y_train = load_split(os.path.join(args.data_dir, 'train.csv'))
    X_val, y_val = load_split(os.path.join(args.data_dir, 'dev.csv'))
    X_test, y_test = load_split(os.path.join(args.data_dir, 'test.csv'))
    label_names = ['negative', 'neutral', 'positive']
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    
    # SVM
    svm_pipeline, _ = train_svm(X_train + X_val, y_train + y_val, tune_hyperparams=True)
    svm_preds, svm_report, _ = evaluate_svm(svm_pipeline, X_test, y_test, label_names)
    svm_metrics = compute_metrics(y_test, svm_preds)
    save_svm(svm_pipeline, path='svm_pipeline.joblib')
    
    # XLM-RoBERTa
    xlmr_metrics = None
    xlmr_preds = None
    history = None
    if not args.skip_xlmr:
        model, tokenizer, device, history = train_transformer(
            X_train, y_train, X_val, y_val, num_labels=3,
            epochs=args.epochs, batch_size=args.batch_size
        )
        xlmr_preds, xlmr_report, _ = evaluate_transformer(model, tokenizer, device, X_test, y_test, label_names)
        xlmr_metrics = compute_metrics(y_test, xlmr_preds)
        
        # Print comparison
        print("\n" + "─"*50)
        print(f"{'Metric':<12} {'SVM':>10} {'XLM-RoBERTa':>14}")
        print("─"*50)
        for m in ['Accuracy','Precision','Recall','F1']:
            sv = svm_metrics[m]
            xl = xlmr_metrics[m]
            print(f"{m:<12} {sv:>10.4f} {xl:>14.4f}   (Δ {xl-sv:+.4f})")
        print("─"*50)
        
        # Generate figures
        print("\nGenerating figures...")
        plot_confusion_matrices(y_test, svm_preds, xlmr_preds, label_names)
        plot_model_comparison(svm_metrics, xlmr_metrics)
        save_results_summary(svm_metrics, xlmr_metrics, svm_report, xlmr_report)
        if history:
            plot_training_history(history)
        print("Figures saved in ./results/")
    
    # Optional demo
    if args.demo and not args.skip_xlmr:
        from transformer_model import predict_single
        class DummyLE:
            def __init__(self, classes):
                self.classes_ = classes
            def inverse_transform(self, idx):
                return [self.classes_[i] for i in idx]
        le = DummyLE(label_names)
        print("\nInteractive demo (type 'q' to quit)")
        while True:
            text = input("Enter Nepali text: ").strip()
            if text.lower() == 'q':
                break
            if text:
                cleaned = clean_nepali_text(text)
                pred, conf = predict_single(cleaned, model, tokenizer, device, label_encoder=le)
                print(f"Prediction: {pred.upper()} (confidence: {conf:.2%})")
    
    print("\nAll done!")

if __name__ == '__main__':
    main()