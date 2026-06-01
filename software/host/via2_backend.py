#!/usr/bin/env python3
"""Small HTTP backend for the ViA2 application.

The server is intentionally dependency-free for bring-up. It exposes a stable
JSON API that the frontend can call while the underlying implementation remains
the existing host-side FPGA orchestration.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import via2_app
from via2_profiles import get_profile, profile_names


MAX_UPLOAD_BYTES = 32 * 1024 * 1024
DEFAULT_UPLOAD_DIR = Path("build") / "via2_uploads"
DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "web"
TOKEN_RE = re.compile(r'([^=;\s]+)(?:="([^"]*)"|=([^;]*))?')
FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass
class JobState:
    id: str
    status: str = "queued"
    request: via2_app.ClassifyRequest | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    progress: dict[str, Any] | None = None


@dataclass(frozen=True)
class BackendDefaults:
    profile: str
    backend: str
    board_port: str | None
    board_command: str | None
    vector_root: Path | None
    reference_root: Path | None
    checkpoint: Path | None
    trace: Path | None
    labels: Path | None
    response_timeout: float
    write_timeout: float
    board_timeout: float
    chunk_size: int
    keep_board_payloads: bool
    progress_every: int
    topk: int
    boundary_precision: str | None
    patch_precision: str | None
    quiet: bool
    mock_mmap: bool
    upload_dir: Path
    static_dir: Path


def parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def parse_int(value: Any, default: int) -> int:
    if value is None or value == "":
        return default
    return int(value)


def parse_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    return float(value)


def parse_optional_path(value: Any, default: Path | None = None) -> Path | None:
    if value is None or value == "":
        return default
    return Path(str(value))


def safe_filename(filename: str) -> str:
    name = Path(filename).name or "upload.png"
    return FILENAME_SAFE_RE.sub("_", name)


def parse_content_type(value: str) -> tuple[str, dict[str, str]]:
    parts: dict[str, str] = {}
    tokens = TOKEN_RE.findall(value)
    if not tokens:
        return value.lower(), parts
    media_type = tokens[0][0].lower()
    for key, quoted, plain in tokens[1:]:
        parts[key.lower()] = quoted or plain
    return media_type, parts


def parse_content_disposition(value: str) -> dict[str, str]:
    _, params = parse_content_type(value)
    return params


def parse_multipart(
    body: bytes,
    content_type: str,
    upload_dir: Path,
) -> tuple[dict[str, str], Path | None]:
    media_type, params = parse_content_type(content_type)
    if media_type != "multipart/form-data":
        raise ValueError(f"not multipart/form-data: {media_type}")
    boundary = params.get("boundary")
    if not boundary:
        raise ValueError("multipart request is missing boundary")

    upload_dir.mkdir(parents=True, exist_ok=True)
    delimiter = b"--" + boundary.encode("utf-8")
    fields: dict[str, str] = {}
    image_path: Path | None = None

    for raw_part in body.split(delimiter):
        part = raw_part.strip(b"\r\n")
        if not part or part == b"--":
            continue
        if part.endswith(b"--"):
            part = part[:-2].rstrip(b"\r\n")
        if b"\r\n\r\n" not in part:
            continue

        header_blob, data = part.split(b"\r\n\r\n", 1)
        headers: dict[str, str] = {}
        for line in header_blob.decode("utf-8", errors="replace").split("\r\n"):
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()

        disposition = parse_content_disposition(headers.get("content-disposition", ""))
        name = disposition.get("name")
        if not name:
            continue

        filename = disposition.get("filename")
        if filename is not None:
            stamp = int(time.time() * 1000)
            dst = upload_dir / f"{stamp}_{safe_filename(filename)}"
            dst.write_bytes(data)
            image_path = dst
        else:
            fields[name] = data.decode("utf-8", errors="replace")

    return fields, image_path


def profile_to_json(name: str) -> dict[str, Any]:
    profile = get_profile(name)
    data = asdict(profile)
    data["vector_root"] = str(profile.vector_root)
    data["checkpoint"] = str(profile.checkpoint)
    data["trace"] = str(profile.trace)
    data["labels"] = list(profile.labels)
    data["num_classes"] = profile.num_classes
    return data


def request_from_defaults(
    defaults: BackendDefaults,
    image_path: Path,
    fields: dict[str, Any] | None = None,
) -> via2_app.ClassifyRequest:
    fields = fields or {}
    backend = str(fields.get("backend") or defaults.backend)
    port = fields.get("port")
    port_text = str(port) if port else defaults.board_port
    board_command = fields.get("board_command") or defaults.board_command

    return via2_app.ClassifyRequest(
        image=image_path,
        profile_name=str(fields.get("profile") or defaults.profile),
        backend=backend,
        board_command=str(board_command) if board_command else None,
        port=port_text,
        vector_root=parse_optional_path(fields.get("vector_root"), defaults.vector_root),
        reference_root=parse_optional_path(
            fields.get("reference_root"), defaults.reference_root
        ),
        checkpoint=parse_optional_path(fields.get("checkpoint"), defaults.checkpoint),
        trace=parse_optional_path(fields.get("trace"), defaults.trace),
        labels=parse_optional_path(fields.get("labels"), defaults.labels),
        response_timeout=parse_float(
            fields.get("response_timeout"), defaults.response_timeout
        ),
        write_timeout=parse_float(fields.get("write_timeout"), defaults.write_timeout),
        chunk_size=parse_int(fields.get("chunk_size"), defaults.chunk_size),
        keep_board_payloads=parse_bool(
            fields.get("keep_board_payloads"), defaults.keep_board_payloads
        ),
        board_timeout=parse_float(fields.get("board_timeout"), defaults.board_timeout),
        progress_every=parse_int(fields.get("progress_every"), defaults.progress_every),
        topk=parse_int(fields.get("topk"), defaults.topk),
        boundary_precision=(
            str(fields["boundary_precision"])
            if fields.get("boundary_precision")
            else defaults.boundary_precision
        ),
        patch_precision=(
            str(fields["patch_precision"])
            if fields.get("patch_precision")
            else defaults.patch_precision
        ),
        quiet=parse_bool(fields.get("quiet"), defaults.quiet),
        mock_mmap=parse_bool(fields.get("mock_mmap"), defaults.mock_mmap),
    )


def warmup_backend(
    server: Via2BackendServer,
    image_path: Path,
) -> None:
    """Run one classification at startup so later requests use the hot path."""
    print(f"[via2_backend] warmup start image={image_path}")
    t0 = time.monotonic()
    try:
        request = request_from_defaults(server.defaults, image_path)
        result = via2_app.classify_image(request)
    except Exception as exc:  # noqa: BLE001 - keep server usable after warmup failure.
        server.warmed = False
        server.warmup_result = None
        server.warmup_error = str(exc)
        print(f"[via2_backend] warmup failed: {exc}")
        return

    elapsed = time.monotonic() - t0
    server.warmed = True
    server.warmup_error = None
    server.warmup_result = {
        "image": str(image_path),
        "elapsed_s": elapsed,
        "timings": result.get("timings", {}),
        "classification": result.get("classification", {}),
    }
    timings = result.get("timings", {})
    print(
        "[via2_backend] warmup done "
        f"elapsed={elapsed:.2f}s total={float(timings.get('total_s', 0.0)):.2f}s"
    )


class Via2BackendServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        defaults: BackendDefaults,
    ) -> None:
        super().__init__(server_address, handler_class)
        self.defaults = defaults
        self.jobs_lock = threading.Lock()
        self.jobs: dict[str, JobState] = {}
        self.job_queue: list[str] = []
        self.worker_cond = threading.Condition(self.jobs_lock)
        self.warmed = False
        self.warmup_result: dict[str, Any] | None = None
        self.warmup_error: str | None = None
        
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def _worker_loop(self) -> None:
        while True:
            with self.jobs_lock:
                while not self.job_queue:
                    self.worker_cond.wait()
                job_id = self.job_queue.pop(0)
                job = self.jobs[job_id]
                job.status = "running"
                job.progress = None
            
            try:
                def progress_cb(update: dict[str, Any]) -> None:
                    with self.jobs_lock:
                        job.progress = update

                result = via2_app.classify_image(job.request, progress_callback=progress_cb)  # type: ignore
                with self.jobs_lock:
                    job.result = result
                    job.status = "completed"
            except Exception as e:
                with self.jobs_lock:
                    job.error = str(e)
                    job.status = "error"


class Via2Handler(BaseHTTPRequestHandler):
    server: Via2BackendServer

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API.
        self.send_response(204)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API.
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self.send_json(
                200,
                {
                    "status": "ok",
                    "backend": self.server.defaults.backend,
                    "board_port": self.server.defaults.board_port,
                    "warmed": self.server.warmed,
                    "warmup": self.server.warmup_result,
                    "warmup_error": self.server.warmup_error,
                    "defaults": {
                        "boundary_precision": self.server.defaults.boundary_precision,
                        "patch_precision": self.server.defaults.patch_precision,
                        "quiet": self.server.defaults.quiet,
                        "progress_every": self.server.defaults.progress_every,
                    },
                },
            )
            return
        if parsed.path == "/api/profiles":
            self.send_json(
                200,
                {"profiles": [profile_to_json(name) for name in profile_names()]},
            )
            return
        if parsed.path.startswith("/api/jobs/"):
            job_id = parsed.path.split("/")[-1]
            with self.server.jobs_lock:
                if job_id not in self.server.jobs:
                    self.send_json(404, {"status": "error", "error": "job not found"})
                    return
                job = self.server.jobs[job_id]
                position = -1
                if job.status == "queued" and job_id in self.server.job_queue:
                    position = self.server.job_queue.index(job_id)
                
                pct = 0
                if job.status == "running" and job.progress:
                    p = job.progress
                    last = p.get("last_window", 1)
                    last = last if last > 0 else 1
                    pct = (p.get("window", 0) / last) * 100
                
                resp = {
                    "id": job.id,
                    "status": job.status,
                    "position": position,
                    "progress_percent": pct,
                    "progress": job.progress,
                    "result": job.result,
                    "error": job.error,
                }
            self.send_json(200, resp)
            return
        if self.try_send_static(parsed.path):
            return
        self.send_json(404, {"status": "error", "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API.
        parsed = urlparse(self.path)
        if parsed.path == "/api/classify":
            self.send_json(400, {"status": "error", "error": "use /api/classify/jobs instead"})
            return
            
        if parsed.path != "/api/classify/jobs":
            self.send_json(404, {"status": "error", "error": "not found"})
            return

        try:
            request = self.read_classify_request()
            job_id = str(uuid.uuid4())
            job = JobState(id=job_id, request=request)
            with self.server.jobs_lock:
                self.server.jobs[job_id] = job
                self.server.job_queue.append(job_id)
                self.server.worker_cond.notify()
            self.send_json(200, {"status": "ok", "job_id": job_id})
        except Exception as exc:  # noqa: BLE001 - HTTP API should return JSON.
            self.send_json(500, {"status": "error", "error": str(exc)})

    def read_body(self) -> bytes:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"request body is {content_length} bytes; max is {MAX_UPLOAD_BYTES}"
            )
        return self.rfile.read(content_length)

    def read_classify_request(self) -> via2_app.ClassifyRequest:
        defaults = self.server.defaults
        content_type = self.headers.get("Content-Type", "")
        media_type, _ = parse_content_type(content_type)
        body = self.read_body()
        fields: dict[str, Any]
        image_path: Path | None = None

        if media_type == "application/json":
            fields = json.loads(body.decode("utf-8")) if body else {}
            raw_image = fields.get("image_path") or fields.get("image")
            if raw_image:
                image_path = Path(str(raw_image))
        elif media_type == "application/x-www-form-urlencoded":
            parsed = parse_qs(body.decode("utf-8"), keep_blank_values=True)
            fields = {key: values[-1] for key, values in parsed.items()}
            raw_image = fields.get("image_path") or fields.get("image")
            if raw_image:
                image_path = Path(str(raw_image))
        elif media_type == "multipart/form-data":
            fields, image_path = parse_multipart(
                body,
                content_type,
                defaults.upload_dir.resolve(),
            )
            raw_image = fields.get("image_path") or fields.get("image")
            if image_path is None and raw_image:
                image_path = Path(str(raw_image))
        else:
            raise ValueError(f"unsupported Content-Type: {content_type}")

        if image_path is None:
            raise ValueError("request must provide an image file or image_path")

        return request_from_defaults(defaults, image_path, fields)

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def try_send_static(self, request_path: str) -> bool:
        static_root = self.server.defaults.static_dir.resolve()
        rel_path = Path("index.html") if request_path in {"", "/"} else Path(request_path.lstrip("/"))
        if str(rel_path).replace("\\", "/").startswith("api/"):
            return False

        target = (static_root / rel_path).resolve()
        if static_root not in target.parents and target != static_root:
            self.send_json(403, {"status": "error", "error": "forbidden"})
            return True
        if target.is_dir():
            target = target / "index.html"
        if not target.exists() or not target.is_file():
            return False

        content = target.read_bytes()
        content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)
        return True

    def log_message(self, fmt: str, *args: Any) -> None:
        if self.server.defaults.quiet:
            return
        print(f"[via2_backend] {self.address_string()} - {fmt % args}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--profile", choices=profile_names(), default="cifar10")
    parser.add_argument("--backend", choices=("command", "mock", "golden", "local"), default="command")
    parser.add_argument("--board-port", help="Default UART port for command backend.")
    parser.add_argument("--board-command")
    parser.add_argument("--vector-root", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--response-timeout", type=float, default=600.0)
    parser.add_argument("--write-timeout", type=float, default=300.0)
    parser.add_argument("--board-timeout", type=float, default=3600.0)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--keep-board-payloads", action="store_true")
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--boundary-precision", choices=("exact", "fast"), default="fast")
    parser.add_argument("--patch-precision", choices=("exact", "fast"), default="exact")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--mock-mmap", action="store_true")
    parser.add_argument(
        "--warmup-image",
        type=Path,
        help="Run one startup inference to load weights, mmap, and preload blocks.",
    )
    parser.add_argument("--upload-dir", type=Path, default=DEFAULT_UPLOAD_DIR)
    parser.add_argument("--static-dir", type=Path, default=DEFAULT_STATIC_DIR)
    args = parser.parse_args()

    defaults = BackendDefaults(
        profile=args.profile,
        backend=args.backend,
        board_port=args.board_port,
        board_command=args.board_command,
        vector_root=args.vector_root,
        reference_root=args.reference_root,
        checkpoint=args.checkpoint,
        trace=args.trace,
        labels=args.labels,
        response_timeout=args.response_timeout,
        write_timeout=args.write_timeout,
        board_timeout=args.board_timeout,
        chunk_size=args.chunk_size,
        keep_board_payloads=args.keep_board_payloads,
        progress_every=args.progress_every,
        topk=args.topk,
        boundary_precision=args.boundary_precision,
        patch_precision=args.patch_precision,
        quiet=args.quiet,
        mock_mmap=args.mock_mmap,
        upload_dir=args.upload_dir,
        static_dir=args.static_dir,
    )
    server = Via2BackendServer((args.host, args.port), Via2Handler, defaults)
    if args.warmup_image is not None:
        warmup_backend(server, args.warmup_image)
    print(f"[via2_backend] listening on http://{args.host}:{args.port}")
    print(
        "[via2_backend] defaults "
        f"profile={args.profile} backend={args.backend} board_port={args.board_port} "
        f"boundary={args.boundary_precision} patch={args.patch_precision} "
        f"quiet={args.quiet} warmed={server.warmed}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[via2_backend] shutting down")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
