"""Predict individual URLs without making any network requests."""
import argparse
import json
from pathlib import Path

import joblib
from xgboost import XGBClassifier

from src.url_features import feature_frame, registered_domain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('urls', nargs='+')
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts/url_model'))
    args = parser.parse_args()
    root = args.artifacts
    model = XGBClassifier()
    model.load_model(root / 'url_model.json')
    schema = json.loads((root / 'feature_schema.json').read_text())
    calibrator = joblib.load(root / 'probability_calibrator.joblib')
    threshold = json.loads((root / 'calibration_metrics.json').read_text())['phishing_threshold']
    for url in args.urls:
        try:
            if not registered_domain(url):
                raise ValueError('URL has no hostname')
            raw = float(model.predict_proba(feature_frame([url])[schema])[0, 1])
            probability = float(calibrator.predict([raw])[0])
            result = {
                'url': url,
                'result': 'Phishing' if probability >= threshold else 'Likely Safe',
                'phishing_probability': round(probability, 6),
                'raw_model_score': round(raw, 6),
                'threshold': threshold,
                'scope': 'URL features only; webpage not inspected',
            }
        except ValueError as error:
            result = {'url': url, 'error': str(error)}
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
