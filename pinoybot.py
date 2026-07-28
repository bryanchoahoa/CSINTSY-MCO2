
import os
from typing import List

import joblib

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pinoybot_model.pkl")

_artifact = None


def _load_artifact():
    global _artifact
    if _artifact is None:
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                f"Could not find trained model at '{_MODEL_PATH}'. "
                "Run train_eval.py first to train and save the model."
            )
        _artifact = joblib.load(_MODEL_PATH)
    return _artifact


def tag_language(tokens: List[str]) -> List[str]:
    if not tokens:
        return []

    artifact = _load_artifact()
    vectorizer = artifact["vectorizer"]
    model = artifact["model"]

    clean_tokens = [str(t) for t in tokens]

    features = vectorizer.transform(clean_tokens)
    predictions = model.predict(features)

    tags = [str(tag) for tag in predictions]
    return tags


if __name__ == "__main__":

    example_tokens = ["Love", "kita", "."]
    print("Tokens:", example_tokens)
    tags = tag_language(example_tokens)
    print("Tags:  ", tags)
