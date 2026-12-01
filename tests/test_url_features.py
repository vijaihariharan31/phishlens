from src.url_features import extract_url_features, registered_domain


def test_registered_domain_handles_public_suffix():
    assert registered_domain("https://login.example.co.uk/a") == "example.co.uk"


def test_ip_and_suspicious_url_features():
    features = extract_url_features("http://192.168.1.10/login?account=1")
    assert features["host_is_ip"] == 1
    assert features["is_https"] == 0
    assert features["suspicious_word_count"] >= 2


def test_normal_domain():
    features = extract_url_features("https://www.example.com/docs/start")
    assert features["host_is_ip"] == 0
    assert features["is_https"] == 1
    assert features["subdomain_count"] == 1

