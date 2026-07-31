import pandas as pd, os
from sklearn.model_selection import train_test_split
from data_loader import clean_nepali_text

def main():
    # Expect CSV inside data/ folder
    df = pd.read_csv('data/sentiment_analysis_nepali_final.csv')
    print(f"Original shape: {df.shape}")
    texts = df['Sentences'].astype(str)
    sentiments = df['Sentiment']
    sentiment_mapping = {-1:0, 0:1, 1:2}
    labels = sentiments.map(sentiment_mapping)
    valid = labels.notna()
    texts, labels = texts[valid], labels[valid].astype(int)
    print(f"Label distribution:\n{labels.value_counts().sort_index()}")
    texts = texts.apply(clean_nepali_text)
    non_empty = texts.str.len() > 0
    texts, labels = texts[non_empty], labels[non_empty]
    print(f"After cleaning: {len(texts)} samples")
    X_train, X_temp, y_train, y_temp = train_test_split(texts, labels, test_size=0.30, stratify=labels, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=2/3, stratify=y_temp, random_state=42)
    os.makedirs('data', exist_ok=True)
    pd.DataFrame({'text': X_train, 'label': y_train}).to_csv('data/train.csv', index=False)
    pd.DataFrame({'text': X_val,   'label': y_val}).to_csv('data/dev.csv', index=False)
    pd.DataFrame({'text': X_test,  'label': y_test}).to_csv('data/test.csv', index=False)
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print("Done. Now run: python main.py")

if __name__ == '__main__':
    main()
