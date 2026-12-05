"""Create a local ``.env`` from ``.env.example`` and fill required secrets.

Idempotent: existing non-empty values are preserved.
"""

from __future__ import annotations

import re
from pathlib import Path

from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"
EXAMPLE = ROOT / ".env.example"

REQUIRED = {
    "MASTER_ENCRYPTION_KEY": lambda: Fernet.generate_key().decode(),
    "ADMIN_BOOTSTRAP_KEY": lambda: f"gw_admin_{Fernet.generate_key().decode()[:24]}",
}


def main() -> None:
    if not ENV.exists():
        ENV.write_text(EXAMPLE.read_text())

    text = ENV.read_text()
    for key, factory in REQUIRED.items():
        pattern = re.compile(rf"^{key}=(.*)$", re.MULTILINE)
        match = pattern.search(text)
        if match is None:
            text += f"\n{key}={factory()}\n"
        elif not match.group(1).strip():
            text = pattern.sub(f"{key}={factory()}", text)
    ENV.write_text(text)
    print(f"wrote {ENV}")


if __name__ == "__main__":
    main()
