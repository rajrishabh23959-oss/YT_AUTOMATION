"""One-time interactive YouTube OAuth 2.0 setup script.

Reads `credentials/client_secret.json`, opens a local browser window once for
consent, and saves `credentials/token.json` with a persistent `refresh_token`.
"""

from __future__ import annotations

import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

from src.config import load_config
from src.youtube_uploader import SCOPES


def main() -> int:
    config = load_config(require_groq_key=False)
    client_secret = config.client_secret_path
    token_path = config.token_path

    if not client_secret.exists():
        print(
            f"[ERROR] Missing OAuth client secrets file: {client_secret}\n\n"
            "Setup instructions:\n"
            "1. Open Google Cloud Console -> APIs & Services -> Credentials.\n"
            "2. Enable 'YouTube Data API v3'.\n"
            "3. Create an OAuth 2.0 Client ID (Application type: Desktop app).\n"
            "4. Download the JSON file and save it as:\n"
            f"   {client_secret}\n"
            "5. Re-run: python auth_setup.py"
        )
        return 1

    print(f"Starting one-time OAuth flow using: {client_secret}")
    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret), SCOPES)
    creds = flow.run_local_server(
        port=0,
        access_type="offline",
        prompt="consent",
    )

    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    print(f"[OK] Saved persistent OAuth credentials to: {token_path}")

    if not creds.refresh_token:
        print(
            "[WARNING] No refresh_token was returned. Revoke app access in your "
            "Google Account security settings and re-run auth_setup.py."
        )
        return 1

    print("You can now run `python main.py` unattended.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
