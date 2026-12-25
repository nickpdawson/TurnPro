"""Server settings, read only from TURNPRO_* environment variables.

Nothing about a particular deployment (host, token, paths) lives in code.
Defaults bind to loopback so a fresh install is never reachable from the
network by accident.
"""

from __future__ import annotations

import ipaddress
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

RUNNER_BACKENDS = ("cli", "synthetic")


class ConfigError(ValueError):
    """Raised when an environment variable holds an invalid value."""


def _default_work_dir(env: Mapping[str, str]) -> Path:
    base = env.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "turnpro-companion-server"


def _int(env: Mapping[str, str], name: str, default: int, lo: int, hi: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if not lo <= value <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


def _bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be a boolean (1/0, true/false), got {raw!r}")


def is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8780
    work_dir: Path = field(default_factory=lambda: _default_work_dir(os.environ))
    weights_dir: Path | None = None
    api_token: str | None = field(default=None, repr=False)
    max_upload_mb: int = 4096
    runner_backend: str = "cli"
    cli_bin: tuple[str, ...] = ("turnpro-companion",)
    max_concurrent_jobs: int = 1
    max_queued_jobs: int = 32
    job_timeout_s: int = 3600
    job_ttl_hours: int = 168
    cors_origins: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()
    allow_no_auth: bool = False

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def jobs_dir(self) -> Path:
        return self.work_dir / "jobs"

    @property
    def db_path(self) -> Path:
        return self.work_dir / "jobs.db"

    def host_allowlist(self) -> set[str] | None:
        """Host header values to accept, or None to accept any.

        Without a token, the Host check stops DNS-rebinding pages from
        reaching a loopback server through the user's browser. With a token,
        the check applies only if TURNPRO_ALLOWED_HOSTS is set.
        """
        if self.api_token and not self.allowed_hosts:
            return None
        names = {"localhost", "127.0.0.1", "::1"}
        if self.host not in ("0.0.0.0", "::", ""):
            names.add(self.host.lower())
        names.update(h.lower() for h in self.allowed_hosts)
        return names

    def check_exposure(self) -> None:
        """Refuse to serve an unauthenticated API on a non-loopback address."""
        if self.api_token or self.allow_no_auth or is_loopback_host(self.host):
            return
        raise ConfigError(
            f"TURNPRO_SERVER_HOST={self.host} is reachable from the network but "
            "TURNPRO_API_TOKEN is not set. Set a token, or set "
            "TURNPRO_ALLOW_NO_AUTH=1 if another layer authenticates clients."
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env

        host = env.get("TURNPRO_SERVER_HOST", "").strip() or "127.0.0.1"
        port = _int(env, "TURNPRO_SERVER_PORT", 8780, 1, 65535)

        work_raw = env.get("TURNPRO_WORK_DIR", "").strip()
        work_dir = Path(work_raw).expanduser() if work_raw else _default_work_dir(env)

        weights_raw = env.get("TURNPRO_WEIGHTS_DIR", "").strip()
        weights_dir = Path(weights_raw).expanduser() if weights_raw else None

        token = env.get("TURNPRO_API_TOKEN", "")
        token = token.strip() or None
        if token is not None and len(token) < 16:
            raise ConfigError("TURNPRO_API_TOKEN must be at least 16 characters")

        backend = env.get("TURNPRO_RUNNER_BACKEND", "").strip().lower() or "cli"
        if backend not in RUNNER_BACKENDS:
            raise ConfigError(
                f"TURNPRO_RUNNER_BACKEND must be one of {RUNNER_BACKENDS}, got {backend!r}"
            )

        cli_raw = env.get("TURNPRO_CLI_BIN", "").strip() or "turnpro-companion"
        try:
            cli_bin = tuple(shlex.split(cli_raw))
        except ValueError as exc:
            raise ConfigError(f"TURNPRO_CLI_BIN is not a valid command line: {exc}") from exc
        if not cli_bin:
            raise ConfigError("TURNPRO_CLI_BIN is empty")

        origins = tuple(
            o.strip() for o in env.get("TURNPRO_CORS_ORIGINS", "").split(",") if o.strip()
        )
        if "*" in origins:
            raise ConfigError("TURNPRO_CORS_ORIGINS must list explicit origins, not '*'")

        allowed_hosts = tuple(
            h.strip().lower() for h in env.get("TURNPRO_ALLOWED_HOSTS", "").split(",") if h.strip()
        )

        return cls(
            host=host,
            port=port,
            work_dir=work_dir,
            weights_dir=weights_dir,
            api_token=token,
            max_upload_mb=_int(env, "TURNPRO_MAX_UPLOAD_MB", 4096, 1, 1024 * 1024),
            runner_backend=backend,
            cli_bin=cli_bin,
            max_concurrent_jobs=_int(env, "TURNPRO_MAX_CONCURRENT_JOBS", 1, 1, 64),
            max_queued_jobs=_int(env, "TURNPRO_MAX_QUEUED_JOBS", 32, 1, 10000),
            job_timeout_s=_int(env, "TURNPRO_JOB_TIMEOUT_S", 3600, 1, 7 * 24 * 3600),
            job_ttl_hours=_int(env, "TURNPRO_JOB_TTL_HOURS", 168, 0, 24 * 365),
            cors_origins=origins,
            allowed_hosts=allowed_hosts,
            allow_no_auth=_bool(env, "TURNPRO_ALLOW_NO_AUTH", False),
        )
