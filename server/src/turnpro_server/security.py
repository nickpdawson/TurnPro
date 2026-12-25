"""Bearer auth, streaming multipart upload, and name validation.

The upload path parses multipart/form-data straight off the request stream and
writes file parts to fixed names inside the job's input directory. Nothing is
spooled to a temp dir first, so the byte limit applies before data reaches disk,
and client-supplied filenames never become paths.
"""

from __future__ import annotations

import hmac
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from fastapi import HTTPException, Request, status
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import MultipartParser, parse_options_header

ARTIFACT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

METADATA_MAX_BYTES = 64 * 1024
PART_HEADERS_MAX_BYTES = 8 * 1024

# Upload field -> allowed client extensions -> stored base name.
FILE_FIELDS: dict[str, tuple[tuple[str, ...], str]] = {
    "video": ((".mov", ".mp4"), "video"),
    "imu_bundle": ((".json", ".zip"), "imu_bundle"),
    "boxes": ((".json",), "boxes"),
    "lidar_dem": ((".tif", ".tiff"), "lidar_dem"),
}
TEXT_FIELDS = ("metadata",)


def check_bearer(request: Request, token: str | None) -> None:
    """Raise 401 unless the request carries the configured bearer token."""
    if not token:
        return
    header = request.headers.get("authorization", "")
    scheme, _, supplied = header.partition(" ")
    supplied = supplied.strip()
    ok = scheme.lower() == "bearer" and hmac.compare_digest(
        supplied.encode("utf-8"), token.encode("utf-8")
    )
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _hostname(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):
        return host[1 : host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


class RequestGuard:
    """Rejects requests a browser could forge against this server.

    - Host not in the allowlist (DNS rebinding): 400.
    - State-changing request with an Origin header that is not an allowed
      CORS origin (cross-site form posts need no preflight): 403.
    Non-browser clients send no Origin and are unaffected.
    """

    def __init__(self, app: ASGIApp, allowed_hosts: set[str] | None, allowed_origins: set[str]):
        self.app = app
        self.allowed_hosts = allowed_hosts
        self.allowed_origins = allowed_origins

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            if self.allowed_hosts is not None:
                if _hostname(headers.get("host", "")) not in self.allowed_hosts:
                    await JSONResponse({"detail": "invalid Host header"}, 400)(scope, receive, send)
                    return
            if scope["method"] not in ("GET", "HEAD", "OPTIONS"):
                origin = headers.get("origin")
                if origin is not None and origin not in self.allowed_origins:
                    await JSONResponse({"detail": "cross-origin request refused"}, 403)(
                        scope, receive, send
                    )
                    return
        await self.app(scope, receive, send)


def is_safe_artifact_name(name: str) -> bool:
    return bool(ARTIFACT_NAME_RE.fullmatch(name)) and ".." not in name


def client_extension(field_name: str, filename: str | None) -> str:
    """Validate a client filename and return its lowercase extension.

    The name is only inspected, never used as a path. Separators, parent
    references, control characters and wrong extensions are rejected with 400.
    """
    allowed, _ = FILE_FIELDS[field_name]
    if not filename:
        raise _bad(f"{field_name}: filename is required")
    if (
        "/" in filename
        or "\\" in filename
        or ".." in filename
        or any(ord(c) < 32 or ord(c) == 127 for c in filename)
        or len(filename) > 255
    ):
        raise _bad(f"{field_name}: unsafe filename")
    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise _bad(f"{field_name}: extension must be one of {', '.join(allowed)}")
    return ext


def _bad(msg: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)


def _too_large(limit: int) -> HTTPException:
    return HTTPException(
        status_code=413,
        detail=f"upload exceeds TURNPRO_MAX_UPLOAD_MB ({limit // (1024 * 1024)} MB)",
    )


@dataclass
class ParsedUpload:
    files: dict[str, Path] = field(default_factory=dict)
    texts: dict[str, bytes] = field(default_factory=dict)


class _Collector:
    """Callback sink for python-multipart's streaming parser."""

    def __init__(self, dest: Path):
        self.dest = dest
        self.result = ParsedUpload()
        self._seen: set[str] = set()
        self._header_field = bytearray()
        self._header_value = bytearray()
        self._headers: dict[bytes, bytes] = {}
        self._name: str | None = None
        self._fh: IO[bytes] | None = None
        self._text: bytearray | None = None
        self.ended = False

    def on_end(self) -> None:
        self.ended = True

    def on_part_begin(self) -> None:
        self._headers = {}
        self._name = None
        self._fh = None
        self._text = None

    def _header_budget(self) -> None:
        used = len(self._header_field) + len(self._header_value) + sum(
            len(k) + len(v) for k, v in self._headers.items()
        )
        if used > PART_HEADERS_MAX_BYTES or len(self._headers) > 16:
            raise _bad("multipart part headers too large")

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._header_field += data[start:end]
        self._header_budget()

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._header_value += data[start:end]
        self._header_budget()

    def on_header_end(self) -> None:
        self._headers[bytes(self._header_field).lower()] = bytes(self._header_value)
        self._header_field.clear()
        self._header_value.clear()

    def on_headers_finished(self) -> None:
        disp = self._headers.get(b"content-disposition")
        if not disp:
            raise _bad("multipart part without Content-Disposition")
        kind, opts = parse_options_header(disp)
        if kind != b"form-data" or b"name" not in opts:
            raise _bad("multipart part is not form-data with a name")
        try:
            name = opts[b"name"].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _bad("multipart field name is not UTF-8") from exc
        if name in self._seen:
            raise _bad(f"duplicate field {name!r}")
        self._seen.add(name)
        self._name = name

        if name in FILE_FIELDS:
            raw_fn = opts.get(b"filename")
            filename = raw_fn.decode("utf-8", errors="replace") if raw_fn is not None else None
            ext = client_extension(name, filename)
            path = self.dest / (FILE_FIELDS[name][1] + ext)
            self._fh = open(path, "xb")
            self.result.files[name] = path
        elif name in TEXT_FIELDS:
            self._text = bytearray()
        else:
            raise _bad(f"unknown field {name!r}")

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._fh is not None:
            self._fh.write(data[start:end])
        elif self._text is not None:
            self._text += data[start:end]
            if len(self._text) > METADATA_MAX_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"{self._name} exceeds {METADATA_MAX_BYTES} bytes",
                )

    def on_part_end(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._text is not None and self._name:
            self.result.texts[self._name] = bytes(self._text)
            self._text = None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


async def receive_multipart(request: Request, dest: Path, limit_bytes: int) -> ParsedUpload:
    """Stream a multipart body into `dest`, enforcing `limit_bytes` on the
    whole request body. The caller removes `dest` if this raises."""
    ctype, params = parse_options_header(request.headers.get("content-type", ""))
    if ctype != b"multipart/form-data" or not params.get(b"boundary"):
        raise HTTPException(
            status_code=415,
            detail="expected multipart/form-data with a boundary",
        )

    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit_bytes:
                raise _too_large(limit_bytes)
        except ValueError as exc:
            raise _bad("invalid Content-Length") from exc

    collector = _Collector(dest)
    callbacks = {
        name: getattr(collector, name)
        for name in (
            "on_part_begin",
            "on_part_data",
            "on_part_end",
            "on_header_field",
            "on_header_value",
            "on_header_end",
            "on_headers_finished",
            "on_end",
        )
    }
    parser = MultipartParser(params[b"boundary"], callbacks)  # type: ignore[arg-type]
    received = 0
    try:
        async for chunk in request.stream():
            received += len(chunk)
            if received > limit_bytes:
                raise _too_large(limit_bytes)
            if chunk:
                parser.write(chunk)
        parser.finalize()
        if not collector.ended:
            raise _bad("multipart body ended before the closing boundary")
    except MultipartParseError as exc:
        raise _bad(f"malformed multipart body: {exc}") from exc
    finally:
        collector.close()

    if "video" not in collector.result.files:
        raise _bad("field 'video' is required")
    return collector.result
