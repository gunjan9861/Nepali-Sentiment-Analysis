import argparse, os, pandas as pd
from data_loader import clean_nepali_text
from svm_model import train_svm, evaluate_svm, save_svm
from transformer_model import train_transformer, evaluate_transformer
from evaluate import compute_metrics, plot_confusion_matrices, plot_model_comparison, plot_training_history, save_results_summary

def load_split(filepath):
    df = pd.read_csv(filepath).dropna(subset=['text','label'])
    df['text'] = df['text'].apply(clean_nepali_text)
    df = df[df['text'].str.len() > 0].reset_index(drop=True)
    return df['text'].tolist(), df['label'].tolist()

def main():
    print("\n"+"="*60)
    print("Nepali Sentiment Analysis — 3 classes (neg/neu/pos)")
    print("Dataset: Kaggle aayamoza/nepali-sentiment-analysis")
    print("="*60)

    # Check splits exist, otherwise run prepare_dataset.py
    for fname in ['train.csv', 'dev.csv', 'test.csv']:
        if not os.path.exists(os.path.join('data', fname)):
            print("Splits not found. Running prepare_dataset.py...")
            import prepare_dataset
            prepare_dataset.main()
            break

    print("\nLoading dataset splits...")
    X_train, y_train = load_split('data/train.csv')
    X_val, y_val = load_split('data/dev.csv')
    X_test, y_test = load_split('data/test.csv')
    label_names = ['negative', 'neutral', 'positive']
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # SVM
    svm_pipeline, _ = train_svm(X_train + X_val, y_train + y_val, tune_hyperparams=True)
    svm_preds, svm_report, _ = evaluate_svm(svm_pipeline, X_test, y_test, label_names)
    svm_metrics = compute_metrics(y_test, svm_preds)
    save_svm(svm_pipeline, 'svm_pipeline.joblib')

    # XLM-RoBERTa
    model, tokenizer, device, history = train_transformer(
        X_train, y_train, X_val, y_val, num_labels=3,
        epochs=5, batch_size=16
    )
    xlmr_preds, xlmr_report, _ = evaluate_transformer(model, tokenizer, device, X_test, y_test, label_names)
    xlmr_metrics = compute_metrics(y_test, xlmr_preds)

    # Print comparison table
    print("\n" + "─"*50)
    print(f"{'Metric':<12} {'SVM':>10} {'XLM-RoBERTa':>14}")
    print("─"*50)
    for m in ['Accuracy','Precision','Recall','F1']:
        sv = svm_metrics[m]; xl = xlmr_metrics[m]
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
    print("\nAll done!")

if __name__ == '__main__':
    main()
