"""Bounded, public-address-only network inspection; never executes page scripts."""
import http.client
import ipaddress
import socket
import ssl
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

from src.url_features import registered_domain


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.forms = []
        self.passwords = 0
        self.iframes = 0
        self.links = []
        self.meta_refresh = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'form':
            self.forms.append(a.get('action', ''))
        if tag == 'input' and a.get('type', '').lower() == 'password':
            self.passwords += 1
        if tag == 'iframe':
            self.iframes += 1
        if tag == 'a' and a.get('href'):
            self.links.append(a['href'])
        if tag == 'meta' and a.get('http-equiv', '').lower() == 'refresh':
            self.meta_refresh = True


def inspect_website(url):
    network = {'redirects': [], 'dns': [], 'tls': 'not applicable'}
    findings = []
    current = url if '://' in url else 'https://' + url
    try:
        for hop in range(4):
            p = urlsplit(current)
            if p.scheme not in {'http', 'https'} or not p.hostname or p.username or p.password:
                raise ValueError('Only HTTP(S) URLs without embedded credentials can be fetched')
            port = p.port or (443 if p.scheme == 'https' else 80)
            if port not in {80, 443}:
                raise ValueError('Network inspection permits ports 80 and 443 only')
            addresses = sorted({item[4][0] for item in socket.getaddrinfo(p.hostname, port, type=socket.SOCK_STREAM)})
            if not addresses or any(not ipaddress.ip_address(ip).is_global for ip in addresses):
                raise ValueError('Network inspection blocked: destination resolves to a non-public address')
            network['dns'].append({'hostname': p.hostname, 'addresses': addresses})
            # Connect to the validated IP, preserving the hostname for TLS verification.
            connection = http.client.HTTPConnection(p.hostname, port, timeout=4)
            sock = socket.create_connection((addresses[0], port), timeout=4)
            try:
                if p.scheme == 'https':
                    sock = ssl.create_default_context().wrap_socket(sock, server_hostname=p.hostname)
                    cert = sock.getpeercert()
                    network['tls'] = {'status': 'valid', 'hostname': p.hostname, 'expires': cert.get('notAfter'), 'issuer': str(cert.get('issuer'))}
                connection.sock = sock
                connection.request('GET', (p.path or '/') + ('?' + p.query if p.query else ''), headers={'Host':p.netloc,'User-Agent':'PhishLens/1.0','Accept':'text/html','Accept-Encoding':'identity'})
                response = connection.getresponse()
                network['http_status'] = response.status
                if response.status in {301,302,303,307,308} and response.getheader('Location'):
                    target = urljoin(current, response.getheader('Location'))
                    network['redirects'].append({'from':current,'to':target,'status':response.status})
                    if hop == 3:
                        raise ValueError('Redirect limit reached')
                    current = target
                    continue
                content_type = response.getheader('Content-Type', '')
                network['final_url'] = current
                network['domain_changed'] = registered_domain(current) != registered_domain(url)
                if 'html' not in content_type.lower():
                    return network, {'status':'skipped','reason':'Response is not HTML','content_type':content_type}, findings
                body = response.read(1_000_001)
                truncated = len(body) > 1_000_000
                page = PageParser()
                page.feed(body[:1_000_000].decode('utf-8', errors='replace'))
                actions = [urljoin(current, a) for a in page.forms]
                external = [a for a in actions if urlsplit(a).scheme in {'http','https'} and registered_domain(a) != registered_domain(current)]
                insecure = [a for a in actions if urlsplit(a).scheme == 'http']
                if external:
                    findings.append(dict(title='Cross-domain form action',detail='A form targets another registered domain. Review whether this destination is expected.',weight=20))
                if insecure and page.passwords:
                    findings.append(dict(title='Unencrypted password form',detail='The page contains password inputs and an HTTP form destination.',weight=30))
                return network, dict(status='complete',password_fields=page.passwords,form_actions=actions,external_form_actions=external,insecure_form_actions=insecure,iframe_count=page.iframes,link_count=len(page.links),meta_refresh=page.meta_refresh,bytes_inspected=min(len(body),1_000_000),truncated=truncated,javascript_executed=False), findings
            finally:
                connection.close()
                sock.close()
    except (OSError, ValueError, http.client.HTTPException) as exc:
        network['error'] = str(exc)
        return network, {'status':'unavailable','reason':'Page could not be inspected: '+str(exc)}, findings
