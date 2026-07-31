"""
evaluate.py
------------
Generate all figures (confusion matrices, comparison bar chart, training history).
No dataset size experiment – that was manually done for the paper.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score, f1_score

RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

def compute_metrics(y_true, y_pred):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'Recall': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'F1': f1_score(y_true, y_pred, average='macro', zero_division=0),
    }

def plot_confusion_matrices(y_test, svm_preds, xlmr_preds, label_names):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Confusion Matrices — Nepali Sentiment Analysis', fontsize=14, fontweight='bold')
    for ax, (preds, title) in zip(axes, [(svm_preds, 'SVM + TF-IDF'), (xlmr_preds, 'XLM-RoBERTa')]):
        cm = confusion_matrix(y_test, preds)
        disp = ConfusionMatrixDisplay(cm, display_labels=label_names)
        disp.plot(ax=ax, colorbar=False, cmap='Blues')
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()

def plot_model_comparison(svm_metrics, xlmr_metrics):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
    svm_vals = [svm_metrics[m] for m in metrics]
    xlmr_vals = [xlmr_metrics[m] for m in metrics]
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9,5))
    ax.bar(x - width/2, svm_vals, width, label='SVM + TF-IDF', color='#4C72B0')
    ax.bar(x + width/2, xlmr_vals, width, label='XLM-RoBERTa', color='#DD8452')
    for i, (sv, xv) in enumerate(zip(svm_vals, xlmr_vals)):
        ax.text(i - width/2, sv + 0.01, f'{sv:.3f}', ha='center', fontsize=9)
        ax.text(i + width/2, xv + 0.01, f'{xv:.3f}', ha='center', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0,1)
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()

def plot_training_history(history):
    epochs = list(range(1, len(history['train_loss'])+1))
    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(12,4))
    fig.suptitle('XLM-RoBERTa Training History')
    ax1.plot(epochs, history['train_loss'], 'o-', label='Train Loss')
    ax1.plot(epochs, history['val_loss'], 's--', label='Val Loss')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.legend(); ax1.grid(True)
    ax2.plot(epochs, history['val_f1'], 'D-', color='green', label='Val Macro-F1')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('F1'); ax2.set_ylim(0,1); ax2.legend(); ax2.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'training_history.png'), dpi=150, bbox_inches='tight')
    plt.close()

def save_results_summary(svm_metrics, xlmr_metrics, svm_report, xlmr_report, filename='results/results_summary.txt'):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("Nepali Sentiment Analysis — Results Summary\n")
        f.write("="*60 + "\n\n")
        f.write("SVM + TF-IDF\n")
        f.write(svm_report + "\n")
        for k,v in svm_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\nXLM-RoBERTa\n")
        f.write(xlmr_report + "\n")
        for k,v in xlmr_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\nImprovement (XLM-R - SVM)\n")
        for k in ['Accuracy','Precision','Recall','F1']:
            diff = xlmr_metrics[k] - svm_metrics[k]
            f.write(f"{k}: {diff:+.4f}\n")
    print(f"Summary saved to {filename}")