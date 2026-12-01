.PHONY: setup test train smoke

setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -r requirements-training.txt

test:
	.venv/bin/python -m pytest -q

smoke:
	.venv/bin/python -m src.train_url_model --limit 50000 --output artifacts/url_model_smoke

train:
	.venv/bin/python -m src.train_url_model --data urls.json --output artifacts/url_model

