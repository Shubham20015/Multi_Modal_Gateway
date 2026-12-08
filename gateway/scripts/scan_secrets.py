#!/usr/bin/env python3
"""Scan tracked files for credential-shaped strings (GW-408).

The check is deliberately pattern-based: it looks for provider key formats,
gateway keys, bearer tokens, private-key blocks and AWS access keys. Known
test sentinels live in ``ALLOWLIST`` so fixtures can keep exercising redaction
without failing CI.

Usage::

    python scripts/scan_secrets.py .
    python scripts/scan_secrets.py app tests --exclude .venv
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Finding", "scan_path", "scan_text", "main"]

_SKIP_DIRECTORIES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
    }
)

_TEXT_SUFFIXES = frozenset(
    {
        ".cfg",
        ".env",
        ".example",
        ".ini",
        ".js",
        ".json",
        ".md",
        ".py",
        ".sh",
        ".sql",
        ".toml",
        ".txt",
        ".yaml",
        ".yml",
    }
)

ALLOWLIST: frozenset[str] = frozenset(
    {
        # Contract-suite sentinels that exist to prove redaction works.
        "sk-contract-secret-never-log-me-0001",
        "gw-contract-secret-never-log-me-0001",
        # Test-fixture sentinels: these are fake values asserted on in tests.
        "sk-test-secret-1234",
        "sk-invalid-secret-9999",
        "sk-rotated-secret-5678",
        "sk-live-secret-1111",
        "sk-personal-user-key",
        "sk-ant-super-secret-key",
        "sk-super-secret-1234",
        "sk-test-secret-key-123",
        "sk-super-secret-value-0001",
        "gw_test_bootstrap_key",
        "gw_abcdef1234567890",
        "gw_bootstrap_secret_value_123",
        # Documentation examples that illustrate bootstrap credentials.
        "gw_admin_ghB2V1x0s4KzCqFf8aY4eOw4k1Yq",
        "gw_bootstrap_abc123",
    }
)

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("gateway_key", re.compile(r"\bgw_[A-Za-z0-9_-]{16,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{20,}")),
)


@dataclass(frozen=True, slots=True)
class Finding:
    """One credential-shaped match."""

    path: str
    line: int
    kind: str
    match: str

    def render(self) -> str:
        """Return a short human-readable report line."""
        return f"{self.path}:{self.line}: {self.kind}: {self.match}"


def scan_text(
    text: str, *, path: str = "<text>", allowlist: Iterable[str] = ALLOWLIST
) -> list[Finding]:
    """Return every credential-shaped match in ``text``."""
    allowed = set(allowlist)
    findings: list[Finding] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for kind, pattern in _PATTERNS:
            for match in pattern.finditer(line):
                value = match.group(0)
                if any(secret in value for secret in allowed):
                    continue
                findings.append(Finding(path=path, line=line_number, kind=kind, match=value))
    return findings


def scan_path(
    root: Path,
    *,
    excludes: Sequence[str] = (),
    allowlist: Iterable[str] = ALLOWLIST,
) -> list[Finding]:
    """Scan ``root`` recursively, skipping binaries, VCS data and excludes."""
    excluded = {Path(item).resolve() for item in excludes}
    findings: list[Finding] = []
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    for path in files:
        if not path.is_file() or path.resolve() in excluded:
            continue
        if any(part in _SKIP_DIRECTORIES for part in path.parts):
            continue
        if path.suffix.lower() not in _TEXT_SUFFIXES and path.name != ".env":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        findings.extend(scan_text(text, path=str(path), allowlist=allowlist))
    return findings


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns a non-zero exit status when findings exist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", default=["."], help="files or directories to scan")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="path to skip (repeatable)",
    )
    args = parser.parse_args(argv)

    targets = args.paths or ["."]
    findings: list[Finding] = []
    for target in targets:
        findings.extend(scan_path(Path(target), excludes=args.exclude))

    if not findings:
        print("scan_secrets: no credential-shaped strings found")
        return 0

    for finding in findings:
        print(finding.render(), file=sys.stderr)
    print(f"scan_secrets: {len(findings)} finding(s)", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
