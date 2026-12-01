"""Calibrate a saved model using validation domains; leave test domains for evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier

from src.train_url_model import file_sha256, grouped_split, load_and_audit, metrics, precision_threshold
from src.url_features import feature_frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts/url_model'))
    args = parser.parse_args()
    root = args.artifacts
    manifest = json.loads((root / 'dataset_manifest.json').read_text())
    data = Path(manifest['dataset'])
    if file_sha256(data) != manifest['dataset_sha256']:
        raise ValueError('Dataset checksum differs from the training dataset')
    frame, _ = load_and_audit(data, manifest['limit'])
    frame = grouped_split(frame, manifest['seed'])
    validation = frame.loc[frame.split == 'validation'].copy()
    # Separate calibration fitting from threshold selection by whole domain.
    fit = validation.domain.map(lambda d: int(hashlib.sha256(d.encode()).hexdigest()[:8], 16) % 2 == 0)
    model = XGBClassifier()
    model.load_model(root / 'url_model.json')
    schema = json.loads((root / 'feature_schema.json').read_text())
    print('Extracting validation features...', flush=True)
    raw = model.predict_proba(feature_frame(validation.url)[schema])[:, 1]
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(raw[fit], validation.label.to_numpy()[fit])
    probabilities = calibrator.predict(raw[~fit])
    threshold = precision_threshold(validation.label.to_numpy()[~fit], probabilities)
    test = frame.loc[frame.split == 'test']
    print('Evaluating test domains...', flush=True)
    raw_test = model.predict_proba(feature_frame(test.url)[schema])[:, 1]
    report = {
        'method': 'isotonic',
        'note': 'Validation was also used for model early stopping; use fresh data for final deployment calibration.',
        'calibration_rows': int(fit.sum()),
        'threshold_selection_rows': int((~fit).sum()),
        'phishing_threshold': threshold,
        'raw_test': metrics(test.label, raw_test),
        'calibrated_test': metrics(test.label, calibrator.predict(raw_test), threshold),
    }
    joblib.dump(calibrator, root / 'probability_calibrator.joblib')
    (root / 'calibration_metrics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
