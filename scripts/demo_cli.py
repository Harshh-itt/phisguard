"""Interactive terminal demonstration for PhishGuard.

Accepts a URL from the user, extracts the 9 approved static URL features
(without any network, DNS, or webpage access), and displays predictions and
class probabilities from both the Tuned Decision Tree and Tuned ANN models.
"""

from __future__ import annotations

from urllib.parse import urlparse

import numpy as np

from src.config import LABEL_MAPPING, METADATA_DIR, MODELS_DIR, PREPROCESSORS_DIR
from src.features.extract import extract_features
from src.models.ann_tuning import load_tuned_ann_artifacts
from src.models.decision_tree_tuning import load_tuned_decision_tree_artifacts
from src.preprocessing.pipeline import build_feature_matrix


def _validate_static_url(raw_input: str) -> str:
    """Validate that input is a well-formed HTTP/HTTPS URL without network access."""
    url = raw_input.strip()
    if not url:
        raise ValueError("URL cannot be empty.")
    if any(ch.isspace() for ch in url):
        raise ValueError("URL cannot contain whitespace.")

    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("URL must start with 'http://' or 'https://'.")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("URL must include a valid hostname or IP address.")
    return url


def _format_prediction(label: int, proba: np.ndarray) -> str:
    """Format predicted class and probabilities (0=phishing, 1=legitimate)."""
    label_name = LABEL_MAPPING.get(int(label), str(label)).upper()
    p_phish = float(proba[0])
    p_legit = float(proba[1])
    return (
        f"{label_name} (label={int(label)}) | "
        f"P(phishing)={p_phish:.4f}, P(legitimate)={p_legit:.4f}"
    )


def main() -> None:
    """Run the interactive PhishGuard CLI demo loop."""
    print("=" * 70)
    print("PHISHGUARD — INTERACTIVE STATIC URL PHISHING DETECTION DEMO")
    print("=" * 70)
    print("Loading frozen Tuned Decision Tree and Tuned ANN models...")

    dt_model, dt_meta = load_tuned_decision_tree_artifacts(MODELS_DIR, METADATA_DIR)
    ann_model, ann_scaler, ann_meta = load_tuned_ann_artifacts(
        MODELS_DIR, METADATA_DIR, PREPROCESSORS_DIR
    )
    print(f"Loaded Tuned Decision Tree (depth={dt_meta.tree_depth}, nodes={dt_meta.node_count})")
    print(f"Loaded Tuned ANN (candidate={ann_meta.selected_candidate_id})")
    print("Static analysis only: no URLs are visited, fetched, or resolved via DNS.")
    print("Type a URL (e.g. https://example.com) or 'exit' to quit.\n")

    while True:
        try:
            user_input = input("Enter URL > ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting PhishGuard demo.")
            break

        if user_input.strip().lower() == "exit":
            print("Exiting PhishGuard demo.")
            break

        try:
            url = _validate_static_url(user_input)
            features = extract_features(url)
            X = build_feature_matrix([features])

            dt_pred = int(dt_model.predict(X)[0])
            dt_proba = dt_model.predict_proba(X)[0]

            X_scaled = ann_scaler.transform(X)
            ann_pred = int(ann_model.predict(X_scaled)[0])
            ann_proba = ann_model.predict_proba(X_scaled)[0]

            print(f"\nURL: {url}")
            print(f"  Static Features:     {features}")
            print(f"  Tuned Decision Tree: {_format_prediction(dt_pred, dt_proba)}")
            print(f"  Tuned ANN:           {_format_prediction(ann_pred, ann_proba)}\n")
        except ValueError as exc:
            print(f"Invalid URL: {exc}\n")


if __name__ == "__main__":
    main()

