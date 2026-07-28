import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

DATA_PATH = "Sentences.csv"
MODEL_OUT = "pinoybot_model.pkl"
VALID_TAGS = {"ENG", "FIL", "CS", "OTH"}
RANDOM_STATE = 67

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    before = len(df)
    df = df.dropna(subset=["word", "Tag"]).copy()

    df = df[df["Tag"].isin(VALID_TAGS)].copy()
    after = len(df)

    dropped = before - after
    if dropped:
        print(f"[load_and_clean] Dropped {dropped} unusable rows "
              f"(missing word/tag or invalid tag) out of {before}.")

    df["word"] = df["word"].astype(str)
    return df

def build_feature_union() -> FeatureUnion:
    word_vectorizer = CountVectorizer(ngram_range=(1, 3))
    char_vectorizer = CountVectorizer(analyzer="char", ngram_range=(2, 3))
    return FeatureUnion([
        ("words", word_vectorizer),
        ("chars", char_vectorizer),
    ])

def split_70_15_15(X, y, random_state=RANDOM_STATE):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, train_size=0.70, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, train_size=0.5, random_state=random_state, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def report_metrics(y_true, y_pred, split_name: str):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    print(f"\n=== {split_name} set performance ===")
    print(f"Accuracy:            {acc:.4f}")
    print(f"Macro Precision:     {precision:.4f}")
    print(f"Macro Recall:        {recall:.4f}")
    print(f"Macro F1:            {f1:.4f}")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, zero_division=0))
    return acc, precision, recall, f1

def main():
    df = load_and_clean(DATA_PATH)

    X = df["word"]
    y = df["Tag"]

    X_train, X_val, X_test, y_train, y_val, y_test = split_70_15_15(X, y)
    print(f"Split sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    union = build_feature_union()
    X_train_feat = union.fit_transform(X_train)
    X_val_feat = union.transform(X_val)
    X_test_feat = union.transform(X_test)

    model = ComplementNB()
    model.fit(X_train_feat, y_train)

    val_pred = model.predict(X_val_feat)
    report_metrics(y_val, val_pred, "Validation")

    test_pred = model.predict(X_test_feat)
    report_metrics(y_test, test_pred, "Test")

    labels = sorted(VALID_TAGS)
    cm = confusion_matrix(y_test, test_pred, labels=labels)
    print(f"\nConfusion matrix (rows=true, cols=predicted), labels={labels}:")
    print(cm)

    joblib.dump({"vectorizer": union, "model": model}, MODEL_OUT)
    print(f"\nSaved bundled artifact to {MODEL_OUT}")

if __name__ == "__main__":
    main()
