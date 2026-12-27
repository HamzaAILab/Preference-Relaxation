"""Run the PR dashboard on a loopback-only HTTP server."""
import csv
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from src.dataset import fixture
from src.model import infer


def index():
    with Path('data/table1.csv').open() as f:
        rows = list(csv.DictReader(f))
    return Path('template.html').read_text(encoding='utf8').replace(
        '__PAPER__', json.dumps(rows).replace('<', r'\u003c'))


def compute(params):
    mode = params['engine']
    g = float(params['gamma']) if params['gamma'] else None
    weight = float(params['weight'])
    n, seed = int(params['samples']), int(params['seed'])
    if not (-5 <= weight <= 5 and 1 <= n <= 10000 and 0 <= seed <= 999999):
        raise ValueError('out of range')
    if g not in (None, .001, .01):
        raise ValueError('unsupported gamma')
    d = fixture()
    d['rules'][2][1] = weight
    p, stats = infer(d, 'mc' if mode == 'lazy' else mode, g, mode == 'lazy', n, seed)
    return dict(p=p, truth=infer(d)[0], filtered=stats['filtered'], stages=stats['stages'])


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == '/':
            mime, body = 'text/html', index()
        elif url.path == '/infer':
            try:
                params = dict(parse_qsl(url.query, keep_blank_values=True))
                mime, body = 'application/json', json.dumps(compute(params))
            except (ValueError, KeyError, TimeoutError):
                return self.send_error(400)
        else:
            return self.send_error(404)
        payload = body.encode('utf8')
        self.send_response(200)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(payload)


if __name__ == '__main__':
    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        address = f'http://127.0.0.1:{server.server_port}/'
        print(address, flush=True)
        webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
