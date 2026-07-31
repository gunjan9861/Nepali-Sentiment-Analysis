"""
svm_model.py
------------
SVM + TF-IDF baseline (word + char n-grams).
"""

import time
import joblib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, f1_score

def build_svm_pipeline():
    word_tfidf = TfidfVectorizer(
        analyzer='word', ngram_range=(1,2), max_features=20000,
        sublinear_tf=True, min_df=2
    )
    char_tfidf = TfidfVectorizer(
        analyzer='char_wb', ngram_range=(2,4), max_features=15000,
        sublinear_tf=True, min_df=3
    )
    feature_union = FeatureUnion([('word', word_tfidf), ('char', char_tfidf)])
    pipeline = Pipeline([
        ('features', feature_union),
        ('clf', LinearSVC(max_iter=5000, class_weight='balanced'))
    ])
    return pipeline

def train_svm(X_train, y_train, tune_hyperparams=True, cv_folds=5):
    print("="*60)
    print("Training SVM + TF-IDF Baseline")
    print("="*60)
    pipeline = build_svm_pipeline()
    start = time.time()
    
    if tune_hyperparams:
        print(f"Running {cv_folds}-fold CV to tune C...")
        param_grid = {'clf__C': [0.1, 0.5, 1.0, 2.0, 5.0]}
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        grid_search = GridSearchCV(pipeline, param_grid, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        best_pipeline = grid_search.best_estimator_
        best_params = grid_search.best_params_
        print(f"Best params: {best_params}")
        print(f"Best CV F1 (macro): {grid_search.best_score_:.4f}")
    else:
        pipeline.fit(X_train, y_train)
        best_pipeline = pipeline
        best_params = {'clf__C': 1.0}
    
    elapsed = time.time() - start
    print(f"Training time: {elapsed:.1f}s\n")
    return best_pipeline, best_params

def evaluate_svm(pipeline, X_test, y_test, label_names=None):
    y_pred = pipeline.predict(X_test)
    f1 = f1_score(y_test, y_pred, average='macro')
    report_str = classification_report(y_test, y_pred, target_names=label_names, digits=4)
    print("─"*60)
    print("SVM Test Results")
    print("─"*60)
    print(report_str)
    print(f"Macro F1-score: {f1:.4f}\n")
    return y_pred, report_str, f1

def save_svm(pipeline, path='svm_pipeline.joblib'):
    joblib.dump(pipeline, path)
    print(f"SVM pipeline saved → {path}")

def load_svm(path='svm_pipeline.joblib'):
    return joblib.load(path)