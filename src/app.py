"""Local dashboard and URL validation API. No submitted websites are fetched."""
import json
from pathlib import Path
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from xgboost import XGBClassifier

from src.url_features import extract_url_features, feature_frame, parse_url, registered_domain
from src.network_checks import inspect_website

ROOT = Path(__file__).resolve().parents[1]
state = {}


@asynccontextmanager
async def lifespan(app):
    root = ROOT / 'artifacts/url_model'
    model = XGBClassifier()
    model.load_model(root / 'url_model.json')
    state['model'] = model
    state['schema'] = json.loads((root / 'feature_schema.json').read_text())
    yield
    state.clear()


app = FastAPI(title='PhishLens', lifespan=lifespan)


class Scan(BaseModel):
    url: str = Field(min_length=1, max_length=8192)


@app.get('/')
def index():
    html = (ROOT / 'web/index.html').read_text()
    return HTMLResponse(html.replace('</body>', '<script src="/client.js"></script></body>'))


@app.get('/architecture')
def architecture():
    html = (ROOT / 'web/architecture.html').read_text()
    return HTMLResponse(html.replace('</body>', '<script src="/architecture-layout.js"></script><script src="/client.js"></script></body>'))


@app.get('/client.js')
def client_assets():
    return FileResponse(ROOT / 'web/client.js', media_type='application/javascript')


@app.get('/architecture-layout.js')
def architecture_layout():
    return FileResponse(ROOT / 'web/architecture-layout.js', media_type='application/javascript')


@app.get('/enhance.js')
def enhancements():
    return FileResponse(ROOT / 'web/enhance.js', media_type='application/javascript')


@app.post('/api/analyze')
def analyze(scan: Scan):
    start = perf_counter()
    try:
        original, parsed = parse_url(scan.url)
        if parsed.scheme not in {'http', 'https'} or not registered_domain(original):
            raise ValueError('Enter a valid HTTP or HTTPS URL with a hostname')
        f = extract_url_features(original)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    observations = []
    checks = [
        ('host_is_ip', 30, 'IP address hostname', 'The URL uses an IP address instead of a domain.'),
        ('has_userinfo', 30, 'Embedded credentials', 'The URL contains user information before the actual hostname.'),
        ('has_punycode', 10, 'Internationalized hostname', 'Review the internationalized domain for impersonation.'),
        ('is_shortener', 10, 'Shortened URL', 'The destination is hidden behind a URL shortener.'),
        ('https_token_in_host', 5, 'HTTPS in hostname', 'The hostname contains the word https.'),
        ('nonstandard_port', 5, 'Unusual port', 'The URL specifies a non-standard web port.'),
    ]
    for key, weight, title, detail in checks:
        if f[key]:
            observations.append(dict(title=title, detail=detail, weight=weight))
    for condition, weight, title, detail in [
        (f['url_length'] > 100, 10, 'Long URL', 'The URL is longer than 100 characters.'),
        (f['subdomain_count'] >= 3, 10, 'Many subdomains', 'The hostname has at least three subdomains.'),
        (f['suspicious_word_count'] > 0, 10, 'Sensitive keywords', 'Account or authentication words appear in the URL; these also occur on legitimate sites.'),
        (not f['is_https'], 5, 'Unencrypted scheme', 'HTTP does not encrypt transport; this alone does not establish phishing.'),
    ]:
        if condition:
            observations.append(dict(title=title, detail=detail, weight=weight))
    network, content, network_findings = inspect_website(original)
    observations.extend(network_findings)
    risk = min(100, sum(x['weight'] for x in observations))
    raw = float(state['model'].predict_proba(feature_frame([original])[state['schema']])[0, 1])
    # The biased model is advisory; do not manufacture a combined probability.
    result = 'High risk indicators' if risk >= 50 else 'Review recommended' if risk >= 20 or raw >= .547 else 'No strong URL indicators'
    return dict(url=original, hostname=parsed.hostname, result=result, rule_score=risk,
                model_score=round(raw * 100, 2), observations=observations,
                duration_ms=round((perf_counter()-start)*1000),
                steps=[dict(name='URL parsing',status='complete',data={'hostname':parsed.hostname,'scheme':parsed.scheme,'registered_domain':registered_domain(original),'path':parsed.path or '/', 'url_length':len(original)}),
                       dict(name='URL rule validation',status='complete',data={'rules_evaluated':10,'triggered':len(observations),'risk_score':risk,'findings':observations}),
                       dict(name='Custom model inference',status='complete',data={'feature_count':len(state['schema']),'raw_score':round(raw,6),'review_threshold':.547,'features':f}),
                       dict(name='DNS and certificate',status='inconclusive' if network.get('error') else 'complete',data=network),
                       dict(name='Webpage content',status=content['status'],data=content)],
                limitation='Model score is a learned signal, not a confidence percentage. HTML is inspected without executing JavaScript; unavailable checks do not establish safety.')
