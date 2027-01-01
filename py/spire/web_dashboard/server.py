"""Threaded stdlib HTTP server for the SpireNet training web dashboard."""
from __future__ import annotations

import json
import mimetypes
import posixpath
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from . import data as D
from . import process_mgr as P

STATIC_DIR = Path(__file__).resolve().parent / "static"


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], repo: Path):
        self.repo = repo.resolve()
        super().__init__(server_address, DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep stdout clean; silence per-poll GET logs
        pass

    # ------------------------------------------------------------------ response helpers

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, message: str, status: int = 400) -> None:
        self._send_json({"error": message}, status=status)

    def _read_json_body(self) -> dict[str, Any]:
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise PermissionError("Content-Type must be application/json")
        length_s = self.headers.get("Content-Length", "0")
        try:
            length = int(length_s)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0 or length > 10_000_000:
            raise ValueError("request body size out of bounds")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON body: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError("JSON body must be an object")
        return obj

    def _serve_static(self, rel_path: str) -> None:
        normalized = posixpath.normpath("/" + rel_path).lstrip("/")
        if not normalized or normalized == ".":
            normalized = "index.html"
        try:
            target = D.resolve_under(STATIC_DIR, normalized)
        except ValueError:
            self._send_error("forbidden", 403)
            return
        if not target.is_file():
            self._send_error("not found", 404)
            return
        ctype, _ = mimetypes.guess_type(target.name)
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif not ctype:
            ctype = "application/octet-stream"
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # ------------------------------------------------------------------ routing

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query, keep_blank_values=False)

        try:
            if path == "/" or path == "/index.html":
                self._serve_static("index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
                return

            repo = self.server.repo
            if path == "/api/overview":
                settings = P.load_settings(repo)
                force = qs.get("force", ["0"])[0] in ("1", "true")
                system = P.get_system_status(repo, settings, force=force)
                ppo_runs = D.list_ppo_runs(repo)
                distill_logs = D.list_distill_logs(repo)

                latest_distill = None
                if distill_logs:
                    try:
                        p = D.resolve_under(repo / "runs", distill_logs[0]["file"])
                        latest_distill = D.parse_distill_log(p)
                    except (OSError, ValueError):
                        latest_distill = None

                latest_ppo = None
                if ppo_runs:
                    try:
                        latest_ppo = D.load_ppo_run(repo, ppo_runs[0]["name"])
                    except (OSError, ValueError):
                        latest_ppo = None

                # Choose which active panel to highlight
                state = system["state"]
                if state == "distilling":
                    focus = "distill"
                elif state in ("training_ppo", "watchdog_waiting"):
                    focus = "ppo"
                elif latest_distill and latest_ppo:
                    focus = "distill" if latest_distill["summary"]["mtime"] >= (latest_ppo["summary"].get("last_t") or 0) else "ppo"
                elif latest_distill:
                    focus = "distill"
                else:
                    focus = "ppo"

                self._send_json({
                    "repo": str(repo),
                    "focus": focus,
                    "system": system,
                    "settings": settings,
                    "ppo_runs": ppo_runs,
                    "distill_logs": distill_logs,
                    "active_distill": latest_distill,
                    "active_ppo": latest_ppo,
                })
                return

            if path == "/api/runs":
                self._send_json({
                    "ppo_runs": D.list_ppo_runs(repo),
                    "distill_logs": D.list_distill_logs(repo),
                })
                return

            if path.startswith("/api/ppo/"):
                run_name = unquote(path[len("/api/ppo/"):])
                self._send_json(D.load_ppo_run(repo, run_name))
                return

            if path == "/api/distill":
                file_name = qs.get("file", [None])[0]
                if file_name:
                    p = D.resolve_under(repo / "runs", file_name)
                    if not D._is_log_file(p):
                        self._send_error("forbidden: not a log file", 403)
                        return
                    self._send_json(D.parse_distill_log(p))
                else:
                    logs = D.list_distill_logs(repo)
                    if not logs:
                        self._send_json({"empty": True, "summary": None, "series": None, "tail": [], "logs": []})
                    else:
                        p = D.resolve_under(repo / "runs", logs[0]["file"])
                        payload = D.parse_distill_log(p)
                        payload["logs"] = logs
                        self._send_json(payload)
                return

            if path == "/api/logs":
                self._send_json({"logs": D.list_logs(repo)})
                return

            if path == "/api/logs/tail":
                file_name = qs.get("file", [""])[0]
                if not file_name:
                    self._send_error("missing 'file' query parameter", 400)
                    return
                try:
                    lines = int(qs.get("lines", ["250"])[0])
                except ValueError:
                    lines = 250
                self._send_json(D.tail_log(repo, file_name, lines=lines))
                return

            if path == "/api/configs":
                self._send_json(D.list_configs(repo))
                return

            if path == "/api/configs/read":
                name = qs.get("name", [""])[0]
                if not name:
                    self._send_error("missing 'name' query parameter", 400)
                    return
                self._send_json(D.read_run_config(repo, name))
                return

            if path == "/api/sampling":
                run_name = qs.get("run", [""])[0]
                if not run_name:
                    self._send_error("missing 'run' query parameter", 400)
                    return
                self._send_json(D.read_sampling(repo, run_name))
                return

            if path == "/api/checkpoints":
                self._send_json({
                    "checkpoints": D.list_checkpoints(repo),
                    "evaluations": D.list_evaluations(repo),
                })
                return

            if path == "/api/settings":
                self._send_json(P.load_settings(repo))
                return

            self._send_error("not found", 404)
        except FileNotFoundError as exc:
            self._send_error(str(exc), 404)
        except PermissionError as exc:
            self._send_error(str(exc), 403)
        except ValueError as exc:
            self._send_error(str(exc), 400)
        except Exception as exc:
            self._send_error(f"internal error: {exc}", 500)

    def _check_same_origin(self) -> None:
        host = (self.headers.get("Host") or "").strip().lower()
        host_name = host.split(":", 1)[0]
        if host_name.startswith("["):
            host_name = host.split("]", 1)[0] + "]"
        if host_name and host_name not in ("127.0.0.1", "localhost", "[::1]"):
            raise PermissionError("forbidden Host header")
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            o = urlparse(origin)
            if o.scheme not in ("http", "https") or o.netloc.lower() != host:
                raise PermissionError("cross-origin request rejected")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        repo = self.server.repo

        try:
            self._check_same_origin()
            body = self._read_json_body()

            if path == "/api/configs/save":
                name = str(body.get("name") or "").strip()
                data = body.get("data")
                self._send_json(D.save_run_config(repo, name, data))
                return

            if path == "/api/sampling":
                run_name = str(body.get("run") or "").strip()
                data = body.get("data")
                self._send_json(D.save_sampling(repo, run_name, data))
                return

            if path == "/api/control/stop-file":
                run_name = str(body.get("run") or "").strip()
                present = bool(body.get("present", True))
                self._send_json(D.set_control_file(repo, run_name, "STOP", present))
                return

            if path == "/api/control/kick-release":
                run_name = str(body.get("run") or "").strip()
                present = bool(body.get("present", True))
                self._send_json(D.set_control_file(repo, run_name, "KICK_RELEASE", present))
                return

            if path == "/api/control/launch-ppo":
                settings = P.load_settings(repo)
                self._send_json(P.launch_ppo(repo, settings, body))
                return

            if path == "/api/control/launch-distill":
                settings = P.load_settings(repo)
                self._send_json(P.launch_distill(repo, settings, body))
                return

            if path == "/api/control/kill":
                settings = P.load_settings(repo)
                raw_pid = body.get("pid")
                if isinstance(raw_pid, bool) or not isinstance(raw_pid, (int, str)):
                    raise ValueError("pid must be an integer")
                try:
                    pid = int(raw_pid)
                except ValueError as exc:
                    raise ValueError("pid must be an integer") from exc
                force = bool(body.get("force", False))
                self._send_json(P.kill_process(settings, pid, force=force))
                return

            if path == "/api/settings":
                self._send_json(P.save_settings(repo, body))
                return

            self._send_error("not found", 404)
        except FileNotFoundError as exc:
            self._send_error(str(exc), 404)
        except PermissionError as exc:
            self._send_error(str(exc), 403)
        except ValueError as exc:
            self._send_error(str(exc), 400)
        except Exception as exc:
            self._send_error(f"internal error: {exc}", 500)


def create_server(repo: Path, host: str = "127.0.0.1", port: int = 8765) -> DashboardServer:
    return DashboardServer((host, port), repo)
