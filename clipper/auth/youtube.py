"""YouTube OAuth: local-browser flow on a laptop, token refresh on the server."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from ..errors import AuthError
from .tokens import load_token, save_token, token_path

log = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]
TOKEN_NAME = "youtube"


def run_local_flow(client_secrets: str | Path, tokens_dir: str | Path, port: int = 0) -> Path:
    """Open a browser on THIS machine, complete consent, save tokens/youtube.json."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets), SCOPES)
    creds = flow.run_local_server(port=port, access_type="offline", prompt="consent", open_browser=True)
    if not creds.refresh_token:
        raise AuthError("youtube", "Google returned no refresh token; revoke the app at "
                                   "https://myaccount.google.com/permissions and retry")
    return save_token(tokens_dir, TOKEN_NAME, json.loads(creds.to_json()))


class YouTubeAuth:
    """Loads credentials from tokens/youtube.json and refreshes them as needed."""

    def __init__(self, tokens_dir: str | Path):
        self.tokens_dir = Path(tokens_dir)
        self._creds = None

    def exists(self) -> bool:
        return token_path(self.tokens_dir, TOKEN_NAME).is_file()

    def credentials(self, force_refresh: bool = False) -> Any:
        from google.auth.exceptions import RefreshError, TransportError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        if self._creds is None:
            data = load_token(self.tokens_dir, TOKEN_NAME)
            if data is None:
                raise AuthError("youtube", f"missing {token_path(self.tokens_dir, TOKEN_NAME)}; run `python -m clipper.auth youtube` on your laptop")
            try:
                self._creds = Credentials.from_authorized_user_info(data, SCOPES)
            except (ValueError, KeyError) as e:
                raise AuthError("youtube", f"token file invalid: {e}") from e
        creds = self._creds
        if force_refresh or not creds.valid:
            if not creds.refresh_token:
                raise AuthError("youtube", "no refresh token; re-run `python -m clipper.auth youtube`")
            try:
                creds.refresh(Request())
            except RefreshError as e:
                raise AuthError("youtube", f"token refresh rejected ({e}); re-run `python -m clipper.auth youtube`") from e
            except TransportError as e:
                from ..errors import TransientError

                raise TransientError(f"youtube token refresh network error: {e}") from e
            save_token(self.tokens_dir, TOKEN_NAME, json.loads(creds.to_json()))
            log.info("youtube access token refreshed")
        return creds

    def expiry_ts(self) -> Optional[float]:
        c = self._creds
        return c.expiry.timestamp() if c is not None and c.expiry else None
