"""Deterministic, network-free URL parsing and feature extraction."""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import parse_qsl, unquote, urlsplit

import pandas as pd
import tldextract


# Disable live suffix-list downloads so training and inference are reproducible.
_TLD = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

SHORTENERS = {
    "bit.ly", "buff.ly", "cutt.ly", "goo.gl", "is.gd", "ow.ly",
    "rebrand.ly", "t.co", "tiny.cc", "tinyurl.com", "tr.im",
}
SUSPICIOUS_WORDS = {
    "account", "auth", "bank", "banking", "confirm", "credential",
    "invoice", "login", "password", "payment", "recover", "secure",
    "signin", "support", "suspend", "unlock", "update", "verify", "wallet",
}
SUSPICIOUS_EXTENSIONS = {
    ".apk", ".bat", ".cmd", ".com", ".exe", ".hta", ".jar", ".js", ".scr",
}


def parse_url(raw_url: str):
    """Parse a URL, adding a scheme only when required for correct hostname parsing."""
    value = str(raw_url).strip()
    candidate = value if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value) else f"http://{value}"
    return value, urlsplit(candidate)


def registered_domain(raw_url: str) -> str:
    _, parsed = parse_url(raw_url)
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return ""
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        result = _TLD(host)
        return result.top_domain_under_public_suffix or host


def _entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return -sum((n / length) * math.log2(n / length) for n in counts.values())


def _longest_run(pattern: str, value: str) -> int:
    runs = re.findall(pattern, value, flags=re.IGNORECASE)
    return max(map(len, runs), default=0)


def extract_url_features(raw_url: str) -> dict[str, float]:
    original, parsed = parse_url(raw_url)
    lower = original.lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""
    extracted = _TLD(host)
    registered = extracted.top_domain_under_public_suffix or host
    subdomain = extracted.subdomain or ""
    decoded = unquote(lower)

    try:
        ipaddress.ip_address(host)
        host_is_ip = 1
    except ValueError:
        host_is_ip = 0

    letters = sum(c.isalpha() for c in original)
    digits = sum(c.isdigit() for c in original)
    specials = len(original) - letters - digits
    host_digits = sum(c.isdigit() for c in host)
    tokens = [t for t in re.split(r"[^a-z0-9]+", decoded) if t]
    path_segments = [x for x in path.split("/") if x]
    explicit_scheme = bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", original))

    try:
        port = parsed.port
        invalid_port = 0
    except ValueError:
        port = None
        invalid_port = 1

    length = max(len(original), 1)
    host_length = max(len(host), 1)
    return {
        "url_length": len(original),
        "host_length": len(host),
        "registered_domain_length": len(registered),
        "subdomain_length": len(subdomain),
        "path_length": len(path),
        "query_length": len(query),
        "fragment_length": len(fragment),
        "path_segment_count": len(path_segments),
        "longest_path_segment": max(map(len, path_segments), default=0),
        "query_parameter_count": len(parse_qsl(query, keep_blank_values=True)),
        "dot_count": original.count("."),
        "host_dot_count": host.count("."),
        "subdomain_count": 0 if not subdomain else subdomain.count(".") + 1,
        "hyphen_count": original.count("-"),
        "host_hyphen_count": host.count("-"),
        "digit_count": digits,
        "special_count": specials,
        "slash_count": original.count("/"),
        "at_count": original.count("@"),
        "percent_count": original.count("%"),
        "equals_count": original.count("="),
        "ampersand_count": original.count("&"),
        "underscore_count": original.count("_"),
        "digit_ratio": digits / length,
        "special_ratio": specials / length,
        "host_digit_ratio": host_digits / host_length,
        "host_to_url_ratio": len(host) / length,
        "url_entropy": _entropy(lower),
        "host_entropy": _entropy(host),
        "path_entropy": _entropy(path.lower()),
        "distinct_char_ratio": len(set(lower)) / length,
        "longest_digit_run": _longest_run(r"\d+", original),
        "longest_alpha_run": _longest_run(r"[a-z]+", original),
        "token_count": len(tokens),
        "suspicious_word_count": sum(t in SUSPICIOUS_WORDS for t in tokens),
        "host_is_ip": host_is_ip,
        "has_explicit_scheme": int(explicit_scheme),
        "is_https": int(parsed.scheme.lower() == "https"),
        "has_at_symbol": int("@" in original),
        "has_punycode": int("xn--" in host),
        "is_shortener": int(registered in SHORTENERS),
        "has_userinfo": int(parsed.username is not None or parsed.password is not None),
        "extra_double_slash": int("//" in (parsed.path or "")),
        "has_percent_encoding": int(bool(re.search(r"%[0-9a-fA-F]{2}", original))),
        "https_token_in_host": int("https" in host),
        "http_token_in_host": int("http" in host),
        "nonstandard_port": int(port is not None and port not in {80, 443}),
        "invalid_port": invalid_port,
        "suspicious_extension": int(any(path.lower().endswith(ext) for ext in SUSPICIOUS_EXTENSIONS)),
        "repeated_char_run": _longest_run(r"(.)\1+", lower),
    }


def feature_frame(urls) -> pd.DataFrame:
    """Create a stable numeric feature matrix for a sequence of URLs."""
    return pd.DataFrame.from_records(extract_url_features(url) for url in urls).astype("float32")

