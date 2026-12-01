# PhishLens

Website URL analysis with XGBoost, explainable rules, DNS and TLS checks, and HTML inspection. The responsive dashboard presents stage findings and selectable session history. The architecture page explains training, data flow, and live analysis.

## Local setup

Use Python 3.12. On macOS, run `brew install libomp` if XGBoost reports a missing OpenMP library.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload
```

Open http://127.0.0.1:8000 and http://127.0.0.1:8000/architecture.

## Vercel deployment

1. Push the project to your Git provider and import it into Vercel.
2. Set Root Directory to `phishing-dataset` if nested in a larger repository.
3. Use the FastAPI integration and Python 3.12. `index.py` exports the application.
4. Leave the frontend build command and output directory unset.
5. Deploy and verify the scanner, `/architecture`, and a public HTTPS URL.

`vercel.json` and `.vercelignore` exclude datasets, virtual environments, test data, and unused artifacts. Runtime dependencies use the CPU-only XGBoost distribution on Linux. Keep the actual model JSON, feature schema, `src/`, and `web/` in the deployment. Do not upload raw training datasets. No database or secrets are required. Deployment has not been executed or verified here.

The application loads `artifacts/url_model/url_model.json` at startup. Its feature order comes from `feature_schema.json`. History stays in browser memory and is cleared on refresh. No URL history is stored on the server.

## Analysis

| Stage | Evidence |
| --- | --- |
| Parsing | Scheme, hostname, registered domain, path, length |
| URL rules | Ten weighted checks and triggered observations |
| Model | Numerical URL features and raw XGBoost score |
| Network | DNS addresses, verified certificate, expiry, redirect chain |
| Content | Password fields, form actions, iframes, links, meta refresh |

Rule scores are heuristic indicators, not probabilities. The API displays model and rule scores separately and uses the raw model rather than the CLI calibrator. The dataset has a known imbalance affecting ordinary homepage predictions; results should support review rather than certify safety.

Network inspection connects only to validated public IPs on ports 80 and 443, rechecks redirect destinations, limits redirects, and reads up to 1 MB of HTML. It does not execute JavaScript or submit forms. Blocked and failed connections are inconclusive. Socket timeouts apply per operation, not as a strict total deadline. Rate limiting and total request budgets should be added before broad public access.

## Train and test

### Complete training procedure

1. Install Python 3.12 and Git. On macOS with Homebrew:

   ```bash
   brew install python@3.12 git libomp
   ```

2. Clone the project and create an isolated environment:

   ```bash
   git clone https://github.com/vijaihariharan31/phishlens.git
   cd phishlens
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements-training.txt
   python -c "import xgboost, sklearn; print(xgboost.__version__, sklearn.__version__)"
   ```

3. Download and verify the dataset:

   ```bash
   curl -L --fail -o urls.json https://huggingface.co/datasets/ealvaradob/phishing-dataset/resolve/55caf9af01ae498d68ff44886ff69a4b165eb54b/urls.json
   shasum -a 256 urls.json
   ```

   Expected SHA256: `32cfba42892c915b041a3f0ca6ffd0f484b2590c4c2ca91b13d3ea1330b2c9bd`.

4. Run tests and a small training check:

   ```bash
   python -m pytest -q
   python -m src.train_url_model --limit 50000 --output artifacts/url_model_smoke
   python -m json.tool artifacts/url_model_smoke/training_metrics.json
   ```

5. Train on the complete dataset. This replaces the saved model and training
   outputs under `artifacts/url_model`; retain a copy first if needed.

   ```bash
   python -m src.train_url_model --output artifacts/url_model
   python -m json.tool artifacts/url_model/training_metrics.json
   ```

6. Fit the optional CLI calibration and predict a URL:

   ```bash
   python -m src.calibrate
   python -m src.predict "https://example.com"
   ```

   Review the calibration report; calibration is not guaranteed to improve
   performance. The web API uses raw model scores, not this CLI calibrator.

7. Start the dashboard with the saved model:

   ```bash
   python -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload
   ```

   Open http://127.0.0.1:8000. Press Ctrl+C to stop the server. In a new terminal,
   run `source .venv/bin/activate` again before using Python commands.

### Dataset provenance and reproducibility

Clone the repository, create the environment using the local setup above, then
download the URL dataset into the project root. The raw dataset is intentionally
not committed to this application repository.

```bash
git clone https://github.com/vijaihariharan31/phishlens.git
cd phishlens
curl -L --fail -o urls.json https://huggingface.co/datasets/ealvaradob/phishing-dataset/resolve/55caf9af01ae498d68ff44886ff69a4b165eb54b/urls.json
shasum -a 256 urls.json
```

Expected dataset SHA256:
`32cfba42892c915b041a3f0ca6ffd0f484b2590c4c2ca91b13d3ea1330b2c9bd`.
Verify this before training. If the hash differs, do not claim reproduction of
the recorded dataset results.

```bash
pip install -r requirements-training.txt
python -m pytest -q
python -m src.train_url_model --limit 50000 --output artifacts/url_model_smoke
python -m src.train_url_model --output artifacts/url_model
python -m src.calibrate
python -m src.predict "https://example.com"
```

Training audits `urls.json`, removes duplicate and malformed records, groups registered domains into separate splits, and compares logistic regression with XGBoost. Maximum training is 1,500 boosting rounds with 60 rounds of early-stopping patience. Calibration uses validation data, which was also used for early stopping; use fresh data for final deployment calibration.

These steps recreate the training workflow, not a bit-for-bit identical model.
The saved model was trained with Python 3.14.6, XGBoost 3.4.1, and scikit-learn
1.9.1, as recorded in `dataset_manifest.json`. The deployment dependencies use
XGBoost 3.0.2. Library versions and platform differences can change retraining
results. The known homepage bias has not been corrected by this workflow.

The recorded full-data test contains 108,747 URLs: accuracy 93.24%, phishing precision 94.88%, recall 90.93%, and false-positive rate 4.60%. These are dataset-specific results. Metrics and provenance are retained in `artifacts/url_model/`.

Dataset: [ealvaradob/phishing-dataset](https://huggingface.co/datasets/ealvaradob/phishing-dataset). Labels: `0` benign, `1` phishing. Preserve upstream attribution and review the constituent datasets' licensing before redistribution. Existing raw datasets and upstream loader files are retained; deployment excludes them.

## Project structure

```text
index.py                    Vercel entry point
vercel.json                 Function settings
requirements.txt            Runtime dependencies
requirements-training.txt   Training and test dependencies
src/                        API, inspection, training, prediction
web/                        Dashboard and architecture views
tests/                      Regression tests
artifacts/url_model/        Model, schema, metrics, provenance
```
