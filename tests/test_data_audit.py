import json

from src.train_url_model import load_and_audit


def test_malformed_ipv6_does_not_abort_audit(tmp_path):
    path = tmp_path / "urls.json"
    path.write_text(json.dumps([
        {"text": "http://[broken/login", "label": 1},
        {"text": "https://example.com/login", "label": 0},
        {"text": "http://[::1]/login", "label": 1},
    ]))
    frame, audit = load_and_audit(path)
    assert len(frame) == 2
    assert audit["rejected"]["malformed_url"] == 1
    assert set(frame["domain"]) == {"example.com", "::1"}
