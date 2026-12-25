"""Entry point: `python -m turnpro_server` or `turnpro-companion-server`."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys

from . import __version__
from .config import ConfigError, Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="turnpro-companion-server",
        description="TurnPro outboard round-trip server. Configure with TURNPRO_* "
        "environment variables; the flags below override them.",
    )
    parser.add_argument("--host", help="bind address (TURNPRO_SERVER_HOST)")
    parser.add_argument("--port", type=int, help="bind port (TURNPRO_SERVER_PORT)")
    parser.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    parser.add_argument("--check-config", action="store_true", help="validate settings and exit")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        settings = Settings.from_env()
        overrides = {}
        if args.host:
            overrides["host"] = args.host
        if args.port is not None:
            if not 1 <= args.port <= 65535:
                raise ConfigError("--port must be between 1 and 65535")
            overrides["port"] = args.port
        settings = dataclasses.replace(settings, **overrides)
        settings.check_exposure()
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    if args.check_config:
        print(settings)
        return 0

    import uvicorn

    from .app import create_app

    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level=args.log_level,
        proxy_headers=False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
