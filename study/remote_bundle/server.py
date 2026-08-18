#!/usr/bin/env python3
"""Serving + collection for the remote labeling study (v3).

Data safety model:
  * All collected data live OUTSIDE the served directory, in
    ../fc-labeling-data/, so no URL normalization trick can reach them.
  * Static files are served from an explicit allow-list of extensions and
    resolved paths are required to stay inside the served root.
  * Raters are identified by pre-issued opaque tokens (?p=XXXXXXXX in their
    personal link). Names are never collected; the token-to-person mapping
    is a file the researcher keeps offline. Unknown tokens cannot submit.
  * The server stamps bundle root and receive time on every stored row;
    client-supplied values are kept separately for audit.
  * Through the tunnel, progress returns answered trial ids only; the
    status endpoint answers only on the researcher's machine.
"""
import json
import re
import secrets
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "fc-labeling-data"
LABELS = DATA / "labels"
LABELS.mkdir(parents=True, exist_ok=True)
TOKENS_FILE = DATA / "participant_tokens.txt"
LOCK = threading.Lock()
PORT = 8767
N_TOKENS = 10

MANIFEST_IDS = {t["id"] for t in
                json.loads((ROOT / "manifest.json").read_text())["trials"]}
SERVER_BUNDLE = (ROOT / "bundle_root.txt").read_text().strip()[:16] \
    if (ROOT / "bundle_root.txt").exists() else "unknown"
TUNNEL_HDRS = ("Cf-Connecting-Ip", "Cf-Ray", "X-Forwarded-For")
STATIC_OK = {".html", ".png", ".json", ".txt", ".ico"}

if not TOKENS_FILE.exists():
    toks = [secrets.token_hex(4) for _ in range(N_TOKENS)]
    TOKENS_FILE.write_text("".join(
        f"{t}   <- впишите, кому отдали эту ссылку\n" for t in toks))
TOKENS = {ln.split()[0] for ln in TOKENS_FILE.read_text().splitlines()
          if ln.strip() and re.fullmatch(r"[0-9a-f]{8}", ln.split()[0])}


def tok_of(value):
    v = str(value or "")
    return v if re.fullmatch(r"[0-9a-f]{8}", v) and v in TOKENS else None


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def log_message(self, fmt, *args):
        pass

    def from_tunnel(self):
        return any(self.headers.get(h) for h in TUNNEL_HDRS)

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # ---- static: allow-listed extensions, resolved path confined to ROOT
    def send_head(self):
        resolved = Path(self.translate_path(self.path)).resolve()
        try:
            resolved.relative_to(ROOT)
        except ValueError:
            self.send_error(404)
            return None
        if resolved.is_dir():
            resolved = resolved / "index.html"
        if resolved.suffix.lower() not in STATIC_OK or resolved.name == "server.py":
            self.send_error(404)
            return None
        return super().send_head()

    # ---- api ------------------------------------------------------------
    def do_POST(self):
        path = urlparse(self.path).path
        try:
            n = int(self.headers.get("Content-Length", "0"))
            assert 0 < n < 100_000
            row = json.loads(self.rfile.read(n))
        except Exception:
            return self._json({"error": "bad request"}, 400)

        tok = tok_of(row.get("rater"))
        if not tok:
            return self._json({"error": "unknown participant token"}, 403)

        if path == "/api/event":
            if str(row.get("type")) not in ("img_error", "img_stuck", "consent"):
                return self._json({"error": "bad request"}, 400)
            out = LABELS / "events.jsonl"
        elif path == "/api/answer":
            if str(row.get("trial_id", "")) not in MANIFEST_IDS:
                return self._json({"error": "bad request"}, 400)
            if str(row.get("response")) not in ("0", "1", "2", "3", "x"):
                return self._json({"error": "bad request"}, 400)
            out = LABELS / f"{tok}.jsonl"
        else:
            return self._json({"error": "not found"}, 404)

        row["rater"] = tok
        row["bundle_client"] = str(row.pop("bundle", ""))[:16]
        row["bundle"] = SERVER_BUNDLE          # authoritative, server-stamped
        row["server_ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with LOCK:
            with open(out, "a", encoding="utf-8") as f:
                f.write(line)
            if path == "/api/answer":
                with open(LABELS / "_all.jsonl", "a", encoding="utf-8") as f:
                    f.write(line)
        return self._json({"ok": True})

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/progress":
            q = parse_qs(urlparse(self.path).query)
            tok = tok_of((q.get("rater") or [""])[0])
            if not tok:
                return self._json({"error": "unknown participant token"}, 403)
            rows = {}
            f = LABELS / f"{tok}.jsonl"
            if f.exists():
                with LOCK:
                    text = f.read_text(encoding="utf-8")
                for ln in text.splitlines():
                    try:
                        r = json.loads(ln)
                        rows[r["trial_id"]] = r
                    except Exception:
                        continue
            if self.from_tunnel():
                return self._json({"rater": tok, "n": len(rows),
                                   "answered": sorted(rows)})
            return self._json({"rater": tok, "n": len(rows), "answers": rows})
        if path == "/api/status":
            if self.from_tunnel():
                return self._json({"error": "not found"}, 404)
            out = {}
            for f in sorted(LABELS.glob("*.jsonl")):
                if f.name != "_all.jsonl":
                    out[f.stem] = sum(1 for _ in open(f, encoding="utf-8"))
            return self._json(out)
        return super().do_GET()


if __name__ == "__main__":
    print(f"serving {ROOT.name} on http://127.0.0.1:{PORT}", flush=True)
    print(f"data (outside web root): {LABELS}", flush=True)
    print("participant links: send ONE per person, append the token to the "
          "tunnel URL as ?p=<token>; record who got which in "
          f"{TOKENS_FILE}", flush=True)
    for t in sorted(TOKENS):
        print(f"  ?p={t}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
