import os
import sys
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app import (  # noqa: E402
    DATASET_PATH,
    PIPELINE_PATH,
    build_pipeline,
    combine_text_fields,
    load_or_generate_dataset,
)


def _top_predictive_tokens(
    pipeline: Pipeline, top_n: int = 20
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    """Inspect logistic-regression coefficients to show strongest real/fake tokens."""
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    classifier: LogisticRegression = pipeline.named_steps["classifier"]

    feature_names = np.array(vectorizer.get_feature_names_out())
    coefficients = classifier.coef_[0]

    top_fake_idx = np.argsort(coefficients)[-top_n:][::-1]
    top_real_idx = np.argsort(coefficients)[:top_n]

    fake_tokens = [(feature_names[i], float(coefficients[i])) for i in top_fake_idx]
    real_tokens = [(feature_names[i], float(coefficients[i])) for i in top_real_idx]
    return fake_tokens, real_tokens


def main() -> None:
    # Use an existing CSV when available; otherwise generate a synthetic training corpus.
    dataset = load_or_generate_dataset(DATASET_PATH).fillna("")
    texts = dataset.apply(combine_text_fields, axis=1)
    labels = dataset["fraudulent"].astype(int)

    # Keep a holdout split so the standalone trainer reports meaningful metrics.
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Fit the TF-IDF vectorizer and logistic regression classifier together.
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    os.makedirs(os.path.dirname(PIPELINE_PATH), exist_ok=True)
    joblib.dump(pipeline, PIPELINE_PATH)

    fake_tokens, real_tokens = _top_predictive_tokens(pipeline)

    print(f"Dataset source: {DATASET_PATH}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("Classification report:")
    print(classification_report(y_test, predictions, target_names=["Real", "Fake"]))
    print("Confusion matrix:")
    print(matrix)
    print("Top 20 predictive tokens for FAKE jobs:")
    for token, weight in fake_tokens:
        print(f"  {token:<25} {weight:.4f}")
    print("Top 20 predictive tokens for REAL jobs:")
    for token, weight in real_tokens:
        print(f"  {token:<25} {weight:.4f}")
    print(f"Saved pipeline to: {PIPELINE_PATH}")


if __name__ == "__main__":
    main()
