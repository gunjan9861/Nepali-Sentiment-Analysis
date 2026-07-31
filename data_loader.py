"""
data_loader.py
--------------
Handles loading, cleaning, and splitting the Nepali sentiment dataset.
Expects a CSV with columns: 'text' (Nepali text) and 'label' (positive/negative).
"""

import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# ── Devanagari Unicode range ─────────────────────────────────────────────────
DEVANAGARI_RANGE = r'[\u0900-\u097F]'


def clean_nepali_text(text: str) -> str:
    """
    Clean a single Nepali text sample:
      - Remove URLs
      - Remove @mentions and #hashtags
      - Remove emojis and non-Devanagari special characters
      - Collapse extra whitespace
      - Preserve Devanagari diacritics (matras) and punctuation (।)
    """
    if not isinstance(text, str):
        return ""

    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)

    # Remove @mentions and #hashtags
    text = re.sub(r'[@#]\w+', '', text)

    # Remove HTML tags if any
    text = re.sub(r'<[^>]+>', '', text)

    # Remove characters that are NOT Devanagari, spaces, or Nepali punctuation
    # Keep: Devanagari block (U+0900–U+097F), space, and ।
    text = re.sub(r'[^\u0900-\u097F\s।]', ' ', text)

    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def load_dataset(filepath: str, text_col: str = 'text', label_col: str = 'label'):
    """
    Load CSV dataset, apply cleaning, and encode labels.

    Args:
        filepath:  Path to the CSV file
        text_col:  Name of the text column  (default: 'text')
        label_col: Name of the label column (default: 'label')

    Returns:
        texts  (list[str])  – cleaned text samples
        labels (list[int])  – encoded integer labels (0 / 1)
        le     (LabelEncoder) – fitted encoder (use le.classes_ to decode)
    """
    df = pd.read_csv(filepath)

    # Validate columns
    for col in [text_col, label_col]:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in CSV. "
                f"Available columns: {list(df.columns)}"
            )

    # Drop rows with missing values
    df = df[[text_col, label_col]].dropna()

    # Clean text
    df[text_col] = df[text_col].apply(clean_nepali_text)

    # Drop rows that became empty after cleaning
    df = df[df[text_col].str.len() > 0].reset_index(drop=True)

    # Encode labels  (e.g. 'positive' → 1, 'negative' → 0)
    le = LabelEncoder()
    df['encoded_label'] = le.fit_transform(df[label_col])

    print(f"\n📂 Dataset loaded: {len(df)} samples")
    print(f"   Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    print(f"   Class distribution:\n{df[label_col].value_counts().to_string()}\n")

    return df[text_col].tolist(), df['encoded_label'].tolist(), le


def split_dataset(texts, labels, test_size=0.20, val_size=0.10, random_state=42):
    """
    Stratified split into train / validation / test sets.
    Default proportions: 70% train | 10% val | 20% test.

    Returns:
        X_train, X_val, X_test  – text lists
        y_train, y_val, y_test  – integer label lists
    """
    # First split off test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_state
    )

    # Split remaining data into train and validation
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=relative_val_size,
        stratify=y_temp,
        random_state=random_state
    )

    print(f"✂️  Data split — Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test
