"""Nothing under cli/ may leak private hosts, addresses, personal paths or tokens.

Patterns are assembled at runtime so this file can scan itself.
"""

import os
import re
from pathlib import Path

CLI_DIR = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", "build", "dist"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".json", ".txt", ".cfg", ".ini", ".yaml", ".yml", ".usda", ""}

_j = "".join
PATTERNS = {
    "private host": re.compile(r"\b[a-z0-9-]+\.(?:local|internal|lan|home\.arpa)\b", re.IGNORECASE),
    "RFC1918 address": re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"),
    "personal path": re.compile(_j(["/Us", "ers/"]) + r"[A-Za-z]|" + _j(["/ho", "me/"]) + r"[a-z]+/|" + r"~/" + _j(["Devel", "opment"])),
    "token": re.compile(_j(["gl", "pat-"]) + "|" + _j(["gh", "p_"]) + r"[A-Za-z0-9]{10}|" + _j(["sk-", "ant"]) + "|"
                        + r"Bearer\s+[A-Za-z0-9._-]{16,}|" + _j(["AK", "IA"]) + r"[0-9A-Z]{12}"),
    "personal email": re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|icloud|outlook|yahoo)\.com", re.IGNORECASE),
}


def _extra_denylist() -> list[re.Pattern]:
    path = os.environ.get("TURNPRO_SAFETY_DENYLIST")
    if not path:
        return []
    terms = [line.strip() for line in Path(path).read_text().splitlines() if line.strip() and not line.strip().startswith("#")]
    return [re.compile(re.escape(t), re.IGNORECASE) for t in terms]


def _files():
    for p in CLI_DIR.rglob("*"):
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in p.relative_to(CLI_DIR).parts):
            continue
        if p.is_file() and p.suffix in TEXT_SUFFIXES:
            yield p


def test_no_private_data_in_cli_tree():
    extra = _extra_denylist()
    hits = []
    for p in _files():
        text = p.read_text(errors="replace")
        for label, pat in PATTERNS.items():
            for m in pat.finditer(text):
                hits.append(f"{p.relative_to(CLI_DIR)}: {label}: {m.group(0)!r}")
        for pat in extra:
            for m in pat.finditer(text):
                hits.append(f"{p.relative_to(CLI_DIR)}: denylist: {m.group(0)!r}")
    assert hits == []


def test_no_media_or_weights_committed():
    banned = {".mov", ".mp4", ".gpx", ".fit", ".ckpt", ".pth", ".pt", ".onnx", ".safetensors", ".tif", ".tiff", ".usdz"}
    found = [str(p.relative_to(CLI_DIR)) for p in CLI_DIR.rglob("*")
             if p.suffix.lower() in banned and not any(s in p.parts for s in SKIP_DIRS)]
    assert found == []


def test_scanner_catches_known_leaks():
    samples = {
        "private host": "ssh admin@worker" + ".local",
        "RFC1918 address": "http://" + "10.0" + ".0.42:8080",
        "personal path": _j(["/Us", "ers/"]) + "someone/x",
        "token": _j(["gl", "pat-"]) + "abc",
    }
    for label, text in samples.items():
        assert PATTERNS[label].search(text), label
