import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def clean_nepali_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'[@#]\w+', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[^\u0900-\u097F\s।]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_dataset(filepath: str, text_col='text', label_col='label'):
    df = pd.read_csv(filepath)
    df = df[[text_col, label_col]].dropna()
    df[text_col] = df[text_col].apply(clean_nepali_text)
    df = df[df[text_col].str.len() > 0].reset_index(drop=True)
    le = LabelEncoder()
    labels = le.fit_transform(df[label_col])
    return df[text_col].tolist(), labels, le
