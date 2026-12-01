"""Audit urls.json, make domain-grouped splits, and train URL classifiers."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, classification_report,
    confusion_matrix, precision_recall_curve, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.url_features import feature_frame, registered_domain


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_audit(path: Path, limit: int | None = None):
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if limit:
        raw = raw[:limit]

    labels_by_url: dict[str, set[int]] = defaultdict(set)
    rejected = Counter()
    for row in raw:
        url = str(row.get("text", "")).strip()
        label = row.get("label")
        if not url:
            rejected["empty_url"] += 1
        elif label not in (0, 1):
            rejected["invalid_label"] += 1
        else:
            labels_by_url[url].add(int(label))

    conflicts = {url for url, labels in labels_by_url.items() if len(labels) > 1}
    rows = [(url, next(iter(labels))) for url, labels in labels_by_url.items() if url not in conflicts]
    frame = pd.DataFrame(rows, columns=["url", "label"])
    def audited_domain(url):
        try:
            return registered_domain(url)
        except ValueError:
            rejected["malformed_url"] += 1
            return ""

    frame["domain"] = [audited_domain(url) for url in frame["url"]]
    missing_domain = frame["domain"].eq("")
    rejected["missing_domain"] += int(missing_domain.sum())
    frame = frame.loc[~missing_domain].reset_index(drop=True)

    audit = {
        "input_rows": len(raw),
        "accepted_unique_rows": len(frame),
        "removed_duplicate_rows": len(raw) - len(labels_by_url),
        "conflicting_unique_urls": len(conflicts),
        "rejected": dict(rejected),
        "class_counts": {str(k): int(v) for k, v in frame["label"].value_counts().sort_index().items()},
        "unique_registered_domains": int(frame["domain"].nunique()),
    }
    return frame, audit


def grouped_split(frame: pd.DataFrame, seed: int = 42):
    """Deterministically assign whole registered domains to 70/15/15 splits."""
    def bucket(domain: str) -> float:
        value = hashlib.sha256(f"{seed}:{domain}".encode()).digest()
        return int.from_bytes(value[:8], "big") / 2**64

    values = frame["domain"].map(bucket)
    split = np.where(values < 0.70, "train", np.where(values < 0.85, "validation", "test"))
    result = frame.assign(split=split)
    overlap = {
        (a, b): len(set(result.loc[result.split == a, "domain"]) & set(result.loc[result.split == b, "domain"]))
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
    }
    if any(overlap.values()):
        raise RuntimeError(f"Domain leakage detected: {overlap}")
    return result


def metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
        "classification_report": classification_report(y_true, predictions, output_dict=True, zero_division=0),
    }


def precision_threshold(y_true, probabilities, target=0.95):
    precision, _, thresholds = precision_recall_curve(y_true, probabilities)
    candidates = np.flatnonzero(precision[:-1] >= target)
    return float(thresholds[candidates[0]]) if len(candidates) else 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("urls.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/url_model"))
    parser.add_argument("--limit", type=int, help="Development-only row limit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    frame, audit = load_and_audit(args.data, args.limit)
    frame = grouped_split(frame, args.seed)
    split_stats = frame.groupby("split")["label"].agg(["count", "mean"]).to_dict("index")
    for values in split_stats.values():
        values["count"] = int(values["count"])
        values["mean"] = float(values["mean"])
    audit["splits"] = split_stats

    print(json.dumps(audit, indent=2))
    print("Extracting URL features...")
    features = feature_frame(frame["url"])
    feature_names = features.columns.tolist()
    masks = {name: frame["split"].eq(name).to_numpy() for name in ("train", "validation", "test")}
    y = frame["label"].to_numpy()

    baseline = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=500, class_weight="balanced", random_state=args.seed, n_jobs=-1),
    )
    baseline.fit(features.loc[masks["train"]], y[masks["train"]])

    model = XGBClassifier(
        n_estimators=1500, max_depth=7, learning_rate=0.05, min_child_weight=3,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        objective="binary:logistic", eval_metric="aucpr", random_state=args.seed,
        n_jobs=-1, tree_method="hist", early_stopping_rounds=60,
    )
    model.fit(
        features.loc[masks["train"]], y[masks["train"]],
        eval_set=[(features.loc[masks["validation"]], y[masks["validation"]])],
        verbose=False,
    )

    val_prob = model.predict_proba(features.loc[masks["validation"]])[:, 1]
    threshold = precision_threshold(y[masks["validation"]], val_prob, target=0.95)
    results = {"selected_threshold_95_precision": threshold, "models": {}}
    for name, estimator in (("logistic_regression", baseline), ("xgboost", model)):
        results["models"][name] = {}
        for split_name in ("validation", "test"):
            prob = estimator.predict_proba(features.loc[masks[split_name]])[:, 1]
            results["models"][name][split_name] = metrics(
                y[masks[split_name]], prob, threshold if name == "xgboost" else 0.5
            )

    model.save_model(args.output / "url_model.json")
    joblib.dump(baseline, args.output / "logistic_baseline.joblib")
    (args.output / "feature_schema.json").write_text(json.dumps(feature_names, indent=2))
    (args.output / "thresholds.json").write_text(json.dumps({"phishing": threshold}, indent=2))
    (args.output / "training_metrics.json").write_text(json.dumps(results, indent=2))
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.data),
        "dataset_sha256": file_sha256(args.data),
        "limit": args.limit,
        "seed": args.seed,
        "audit": audit,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "best_iteration": int(model.best_iteration),
    }
    (args.output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Artifacts written to {args.output}")


if __name__ == "__main__":
    main()

