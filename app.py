"""Local browser interface for the frozen MOGP-MMF FASTA annotator."""
from __future__ import annotations

import argparse
import json
import logging
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

from webapp.inference import DEFAULT_CONFIG, Deployment, parse_fasta
from webapp.model_io import Blocked

STATIC = Path(__file__).resolve().parent / "static"
ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
MAX_BODY = 20_000


def make_handler(deployment, example):
    gpu_slot = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def write(self, content, mime, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)

        def json(self, payload, status=HTTPStatus.OK):
            self.write(json.dumps(payload, allow_nan=False).encode(), "application/json", status)

        def local_settings(self):
            try:
                host = urlsplit("//" + self.headers.get("Host", "")).hostname
                return ip_address(self.client_address[0]).is_loopback and (
                    host == "localhost" or ip_address(host).is_loopback
                )
            except ValueError:
                return False

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/config":
                self.json({**deployment.public_config(), "example": example,
                           "can_configure": self.local_settings()})
            elif path == "/api/resources":
                if self.local_settings():
                    self.json(deployment.resources.public_paths())
                else:
                    self.json({"error": "Resource settings are available on the local server."}, HTTPStatus.FORBIDDEN)
            elif path in ROUTES:
                page, mime = ROUTES[path]
                self.write((STATIC / page).read_bytes(), mime)
            else:
                self.json({"error": "Page not found."}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in ("/api/predict", "/api/resources"):
                self.json({"error": "Page not found."}, HTTPStatus.NOT_FOUND)
                return
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                self.json({"error": "Request must come from this application."}, HTTPStatus.FORBIDDEN)
                return
            if path == "/api/resources":
                self.save_resources()
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                if not 0 < size <= MAX_BODY:
                    raise ValueError("Enter a sequence or a FASTA file under 20 KB.")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict) or not all(isinstance(payload.get(key), str) for key in ("fasta", "mode")):
                    raise ValueError("Provide FASTA text and a prediction mode.")
                mode = payload["mode"]
                profile = payload.get("profile", "prott5")
                if not isinstance(profile, str):
                    raise ValueError("Select a valid feature space.")
                deployment.mode(profile, mode)
                records = parse_fasta(payload["fasta"], deployment.manifest["max_sequences"],
                                      deployment.manifest["sequence_limit"])
            except (ValueError, UnicodeError) as error:
                self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                return
            if not gpu_slot.acquire(blocking=False):
                self.json({"error": "The GPU is handling another prediction. Try again shortly."},
                          HTTPStatus.SERVICE_UNAVAILABLE)
                return
            try:
                result = deployment.predict(records, mode, profile)
            except Blocked as error:
                logging.warning("Prediction unavailable for %s/%s", profile, mode, exc_info=True)
                self.json({"error": str(error)}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            except Exception:
                logging.exception("Prediction failed for %s/%s", profile, mode)
                self.json({"error": "Prediction failed. Check GPU availability and the server log."},
                          HTTPStatus.SERVICE_UNAVAILABLE)
                return
            finally:
                gpu_slot.release()
            self.json(result)

        def save_resources(self):
            if not self.local_settings():
                self.json({"error": "Resource settings are available on the local server."}, HTTPStatus.FORBIDDEN)
                return
            if self.headers.get_content_type() != "application/json":
                self.json({"error": "Send the resource paths as JSON."}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                if not 0 < size <= MAX_BODY:
                    raise ValueError("Resource settings must be under 20 KB.")
                paths = json.loads(self.rfile.read(size))
            except (ValueError, UnicodeError) as error:
                self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                return
            if not gpu_slot.acquire(blocking=False):
                self.json({"error": "Wait for the current prediction to finish before saving."}, HTTPStatus.CONFLICT)
                return
            try:
                result = deployment.set_resource_paths(paths)
            except (ValueError, Blocked) as error:
                self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                return
            except OSError:
                logging.exception("Could not save web resource settings")
                self.json({"error": "The service could not save the settings file."}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            finally:
                gpu_slot.release()
            self.json(result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    deployment = Deployment(config=args.config, web_settings=True)
    example = (Path(__file__).resolve().parent / "example.fasta").read_text(encoding="ascii").strip()
    with ThreadingHTTPServer((args.host, args.port), make_handler(deployment, example)) as server:
        print(f"Local: http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
