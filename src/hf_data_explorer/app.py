#!/usr/bin/env python3
"""Light local web application to explore the ASSAS-PWR-1300 dataset.

Serves a single-page table built from the Hugging Face mirror's scenarios.csv
(scenario name, scenario type, size, number of steps, duration), with filters
by name and by scenario type, row selection, and generation of a tuned bash
download script for the selected simulations.

Usage (from the repository root):

    python -m src.hf_data_explorer.app [--port PORT] [--refresh] [--no-browser]

Only the Python standard library is required. scenarios.csv is downloaded once
from Hugging Face and cached next to this script.
"""

import argparse
import functools
import threading
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
CSV_PATH = APP_DIR / "scenarios.csv"
CSV_URL = "https://huggingface.co/datasets/assas-data/ASSAS-PWR-1300/raw/main/scenarios.csv"


def ensure_scenarios_csv(refresh: bool = False) -> None:
    if CSV_PATH.exists() and not refresh:
        return
    print(f"Downloading {CSV_URL} ...")
    request = urllib.request.Request(CSV_URL, headers={"User-Agent": "assas-hf-explorer/1"})
    with urllib.request.urlopen(request, timeout=120) as response, open(CSV_PATH, "wb") as out:
        out.write(response.read())
    print(f"Saved {CSV_PATH} ({CSV_PATH.stat().st_size / 1e6:.1f} MB)")


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def make_server(host: str, port: int) -> ThreadingHTTPServer:
    handler = functools.partial(QuietHandler, directory=str(APP_DIR))
    last_error = None
    for candidate in range(port, port + 10):
        try:
            return ThreadingHTTPServer((host, candidate), handler)
        except OSError as exc:
            last_error = exc
    raise last_error


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--refresh", action="store_true",
                        help="re-download scenarios.csv even if a cached copy exists")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open the browser automatically")
    args = parser.parse_args()

    ensure_scenarios_csv(args.refresh)
    server = make_server(args.host, args.port)
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"Serving ASSAS-PWR-1300 explorer at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=[url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
