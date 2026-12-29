"""Loopback-only workbench. Run python -m resflow.web_app --port 8765."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from socketserver import TCPServer

from . import __version__
from .multilayer_3d import compare_3d
from .polymer_eor import compare_eor

ROOT = Path(__file__).resolve().parents[1]
RANGES = {
    "/api/simulate_eor": dict(ppm=3000, slug_pv=.6, oil_usd_bbl=500, polymer_usd_kg=100, discount=1),
    "/api/simulate_3d": dict(kv_kh=1, fractions=1)
}


def validate(path, body):
    if not isinstance(body,dict) or body.keys()-RANGES[path].keys():
        raise ValueError("Expected a JSON object with supported parameters")
    for key, value in body.items():
        items = value if key == "fractions" else [value]
        if not isinstance(items,list) or (key == "fractions" and len(items)!=3):
            raise ValueError("Expected three layer fractions")
        if not all(type(v) in (int,float) and 0 <= v <= RANGES[path][key] for v in items):
            raise ValueError(f"Invalid {key}")
        if key == "fractions" and not math.isclose(sum(items),1,abs_tol=1e-10,rel_tol=0):
            raise ValueError("Layer fractions must sum to one")


class Workbench(ThreadingHTTPServer):
    def server_bind(self):
        # No hostname lookup is needed even when completely offline.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address

    def __init__(self, port=8765):
        archive = ROOT/"results"/"summary.json"
        if not archive.exists():
            archive = Path.cwd()/"results"/"summary.json"
        self.archive = archive.read_bytes()
        saved = json.loads(self.archive)
        if saved.get("version") != __version__:
            raise ValueError(f"Rebuild the v{__version__} archive with python run_demo.py")
        self.ensemble = saved["design"]["ensemble"]
        self.field = saved["matching"]["posterior"]["mean"]
        self.page = Path(__file__).with_name("workbench.html").read_bytes()
        super().__init__(("127.0.0.1",port),Handler)


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, status=200, mime="application/json"):
        if not isinstance(data,bytes):
            data = json.dumps(data, allow_nan=False, default=lambda a:a.tolist()).encode()
        self.send_response(status)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.reply(self.server.page,mime="text/html")
        elif self.path == "/api/health":
            self.reply(dict(status="ok",version=__version__))
        elif self.path == "/api/summary":
            self.reply(self.server.archive)
        elif self.path == "/api/ensemble":
            self.reply(self.server.ensemble)
        else:
            self.reply(dict(error="Unknown path"),404)

    def do_POST(self):
        if self.path not in RANGES:
            return self.reply(dict(error="Unknown path"),404)
        if self.headers.get_content_type() != "application/json":
            return self.reply(dict(error="Expected application/json"),415)
        try:
            size = int(self.headers.get("Content-Length","0"))
            if not 0 < size <= 4096:
                return self.reply(dict(error="Invalid request size"),413)
            body = json.loads(self.rfile.read(size))
            validate(self.path,body)
            run = compare_eor if self.path.endswith("_eor") else compare_3d
            result = run(self.server.field,**body)
        except (ValueError,RecursionError) as error:
            return self.reply(dict(error=str(error)),400)
        except ArithmeticError as error:
            return self.reply(dict(error=str(error)),422)
        self.reply(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8765)
    with Workbench(parser.parse_args().port) as server:
        print(f"ResFlow v{__version__}  http://127.0.0.1:{server.server_port}/",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
