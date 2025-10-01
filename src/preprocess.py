import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

def load_data(path: str):
    return pd.read_csv(path)

def preprocess(df: pd.DataFrame):
    # Drop irrelevant columns
    df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")

    # Fill missing values
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Encode categorical columns
    for col in ["Sex", "Embarked"]:
        df[col] = LabelEncoder().fit_transform(df[col])

    return df

if __name__ == "__main__":
    raw_path = "data/raw/titanic_train.csv"
    df = load_data(raw_path)
    df_processed = preprocess(df)

    # Save preprocessed CSV
    save_dir = "data/preprocess"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "preprocess.csv")
    df_processed.to_csv(save_path, index=False)

    print(f"✅ Preprocessed CSV saved at: {save_path}")
    print("Shape:", df_processed.shape)
