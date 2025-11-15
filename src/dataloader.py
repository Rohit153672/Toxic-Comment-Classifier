import pandas as pd
from sklearn.model_selection import train_test_split
from preprocess import clean_text

def load_data(path="data/toxic_train.csv"):
    df = pd.read_csv(path)
    df = df[["comment_text", "toxic"]]
    df["comment_text"] = df["comment_text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["comment_text"], df["toxic"], test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test
