"""Print base64-encoded YouTube OAuth and cookies secrets for GitHub Actions."""

from __future__ import annotations

import base64
import sys
from pathlib import Path


def _encode_file(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> int:
    root = Path(__file__).resolve().parent
    client_secret = root / "credentials" / "client_secret.json"
    token_file = root / "credentials" / "token.json"
    cookies_file = root / "credentials" / "cookies.txt"

    try:
        secret_b64 = _encode_file(client_secret)
        token_b64 = _encode_file(token_file)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        return 1

    print("\n=== Copy these into GitHub Repo -> Settings -> Secrets and variables -> Actions ===\n")
    print("YOUTUBE_CLIENT_SECRET_B64:")
    print(secret_b64)
    print("\nYOUTUBE_TOKEN_B64:")
    print(token_b64)

    if cookies_file.exists():
        cookies_b64 = _encode_file(cookies_file)
        print("\nYOUTUBE_COOKIES_B64:")
        print(cookies_b64)
    else:
        print(
            "\n[INFO] credentials/cookies.txt not found yet. Export YouTube cookies to "
            "credentials/cookies.txt and re-run export_secrets.py to generate YOUTUBE_COOKIES_B64."
        )

    print("\nAlso add GROQ_API_KEY (and optionally MAKE_WEBHOOK_URL / NICHE_KEYWORDS) as GitHub Secrets.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
