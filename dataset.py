
import pandas as pd
from sklearn.model_selection import train_test_split
from data_loader import clean_nepali_text
import os

def main():
    # 1. Load the dataset
    df = pd.read_csv('data/sentiment_analysis_nepali_final.csv')
    print(f"Original dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # 2. Extract text and sentiment columns
   
    text_col = 'Sentences'
    sentiment_col = 'Sentiment'
    
    # Verify columns exist
    if text_col not in df.columns:
        raise KeyError(f"Text column '{text_col}' not found. Available: {df.columns.tolist()}")
    if sentiment_col not in df.columns:
        raise KeyError(f"Sentiment column '{sentiment_col}' not found. Available: {df.columns.tolist()}")
    
    texts = df[text_col].astype(str)
    sentiments = df[sentiment_col]
    
    # 3. Map sentiment values: assume -1,0,1 -> 0,1,2
    #    Check unique sentiment values
    unique_sent = sentiments.unique()
    print(f"Unique sentiment values found: {unique_sent}")
    

    # Based on typical Kaggle dataset, values are -1 (negative), 0 (neutral), 1 (positive)
    sentiment_mapping = {-1: 0, 0: 1, 1: 2}

    
    # Apply mapping
    labels = sentiments.map(sentiment_mapping)
    # Drop any rows where mapping failed
    valid = labels.notna()
    texts = texts[valid]
    labels = labels[valid].astype(int)
    
    print(f"After mapping: label distribution\n{labels.value_counts().sort_index()}")
    
    # 4. Clean texts
    texts = texts.apply(clean_nepali_text)
    # Remove empty texts after cleaning
    non_empty = texts.str.len() > 0
    texts = texts[non_empty]
    labels = labels[non_empty]
    
    print(f"After cleaning: {len(texts)} samples remain")
    
    # 5. Stratified split (70% train, 10% dev, 20% test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, stratify=labels, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=2/3, stratify=y_temp, random_state=42
    )
    
    # 6. Save to CSV
    os.makedirs('data', exist_ok=True)
    pd.DataFrame({'text': X_train, 'label': y_train}).to_csv('data/train.csv', index=False)
    pd.DataFrame({'text': X_val,   'label': y_val}).to_csv('data/dev.csv',   index=False)
    pd.DataFrame({'text': X_test,  'label': y_test}).to_csv('data/test.csv',  index=False)
    
    print(f"Train: {len(X_train)}, Dev: {len(X_val)}, Test: {len(X_test)}")
    print("Label distribution (0=neg,1=neu,2=pos):")
    print(pd.Series(y_train).value_counts().sort_index())

if __name__ == '__main__':
    main()