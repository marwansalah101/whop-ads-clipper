"""codex_exec provider: headless `codex exec` using the ChatGPT login in ~/.codex/auth.json."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from ..config import CodexCfg
from ..errors import SelectionError
from .base import LLMProvider

log = logging.getLogger(__name__)

_AUTH_HINT = re.compile(r"(log ?in|unauthori[sz]ed|401|auth\.json|refresh token|expired)", re.I)
_LIMIT_HINT = re.compile(r"(usage limit|rate limit|429|quota)", re.I)
_FLAG_HINT = re.compile(r"(unexpected argument|unrecognized|unknown (option|argument)|found argument)", re.I)

# Stripped from codex's environment so `codex exec` always authenticates with the
# ChatGPT login cached in $CODEX_HOME/auth.json, never with an API key.
API_KEY_ENV = ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL")


def codex_env(base: Optional[dict] = None) -> dict:
    env = dict(os.environ if base is None else base)
    for k in API_KEY_ENV:
        env.pop(k, None)
    return env


def codex_home(env: Optional[dict] = None) -> Path:
    env = env if env is not None else os.environ
    return Path(env.get("CODEX_HOME") or Path(env.get("HOME", str(Path.home()))) / ".codex")


class CodexExecProvider(LLMProvider):
    name = "codex_exec"

    def __init__(self, cfg: CodexCfg, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run):
        self.cfg = cfg
        self.runner = runner

    def build_cmd(self, schema_path: Path, out_path: Path, images: tuple = ()) -> list[str]:
        binary = shutil.which(self.cfg.binary) or self.cfg.binary
        # --image=<file> (one value per flag) right after `exec`, so it can never swallow the "-" prompt argument
        cmd = [binary, "exec", *[f"--image={p}" for p in images], "--skip-git-repo-check", "--sandbox", "read-only",
               "--color", "never",
               "--output-last-message", str(out_path)]
        if self.cfg.use_output_schema:
            cmd += ["--output-schema", str(schema_path)]
        if self.cfg.model:
            cmd += ["--model", self.cfg.model]
        cmd += list(self.cfg.extra_args)
        cmd.append("-")  # read the prompt from stdin
        return cmd

    def complete(self, prompt: str, schema: dict, images: tuple = ()) -> str:
        """``images`` are attached with ``--image`` (codex CLI); if the installed CLI rejects the flag the
        call is repeated text-only."""
        if images:
            try:
                return self._complete(prompt, schema, tuple(str(i) for i in images))
            except SelectionError as e:
                if not _FLAG_HINT.search(str(e)):
                    raise
                log.warning("codex rejected --image; retrying text-only: %s", e)
        return self._complete(prompt, schema, ())

    def _complete(self, prompt: str, schema: dict, images: tuple) -> str:
        with tempfile.TemporaryDirectory(prefix="clipper-codex-") as td:
            tdp = Path(td)
            schema_path = tdp / "schema.json"
            out_path = tdp / "last_message.json"
            schema_path.write_text(json.dumps(schema))
            cmd = self.build_cmd(schema_path, out_path, images)
            try:
                res = self.runner(cmd, input=prompt.encode("utf-8"), capture_output=True, timeout=self.cfg.timeout_s, cwd=td,
                                  env=codex_env())
            except FileNotFoundError:
                raise SelectionError(f"codex binary not found ({self.cfg.binary}); install it or change llm.chain") from None
            except subprocess.TimeoutExpired:
                raise SelectionError(f"codex exec timed out after {self.cfg.timeout_s}s") from None
            stderr = (res.stderr or b"").decode("utf-8", "replace")
            if res.returncode != 0:
                tail = stderr.strip()[-600:]
                if _AUTH_HINT.search(stderr):
                    raise SelectionError(f"codex login problem (copy a fresh ~/.codex/auth.json): {tail}")
                if _LIMIT_HINT.search(stderr):
                    raise SelectionError(f"codex usage limit reached: {tail}")
                raise SelectionError(f"codex exec exited {res.returncode}: {tail}")
            if out_path.is_file() and out_path.read_text().strip():
                return out_path.read_text()
            stdout = (res.stdout or b"").decode("utf-8", "replace")
            if stdout.strip():
                return stdout
            raise SelectionError("codex exec produced no output")


# ---------------------------------------------------------------------------- smoke test
SMOKE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ok", "word"],
    "properties": {"ok": {"type": "boolean"}, "word": {"type": "string"}},
}
SMOKE_PROMPT = 'Reply with JSON only: {"ok": true, "word": "clipper"}'


@dataclass
class SmokeResult:
    ok: bool
    auth_mode: str  # chatgpt | api_key | not_logged_in | unknown
    detail: str


def login_mode(cfg: CodexCfg, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
               env: Optional[dict] = None) -> tuple[str, str]:
    """Ask `codex login status` how the CLI is authenticated (API-key env vars removed)."""
    env = env if env is not None else codex_env()
    binary = shutil.which(cfg.binary) or cfg.binary
    try:
        res = runner([binary, "login", "status"], capture_output=True, timeout=30, env=env)
        text = ((res.stdout or b"") + b"\n" + (res.stderr or b"")).decode("utf-8", "replace")
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        text = f"{type(e).__name__}"
    low = text.lower()
    if "using chatgpt" in low:
        return "chatgpt", text.strip().splitlines()[0]
    if "api key" in low:
        return "api_key", "logged in with an API key (masked)"
    if "not logged in" in low:
        return "not_logged_in", "not logged in"
    # fall back to the auth file's own marker
    auth = codex_home(env) / "auth.json"
    try:
        data = json.loads(auth.read_text())
    except (OSError, ValueError):
        return "unknown", text.strip()[:200] or "no status output and no auth.json"
    if data.get("tokens") and not data.get("OPENAI_API_KEY"):
        return "chatgpt", f"auth.json has ChatGPT tokens (auth_mode={data.get('auth_mode', 'n/a')})"
    if data.get("OPENAI_API_KEY"):
        return "api_key", "auth.json holds an API key"
    return "unknown", "auth.json has neither tokens nor key"


def smoke_test(cfg: CodexCfg, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> SmokeResult:
    """Run a real tiny `codex exec` call with OPENAI_API_KEY/CODEX_API_KEY removed."""
    provider = CodexExecProvider(cfg, runner=runner)
    mode, mode_detail = login_mode(cfg, runner=runner)
    try:
        raw = provider.complete(SMOKE_PROMPT, SMOKE_SCHEMA)
    except SelectionError as e:
        return SmokeResult(False, mode, f"codex exec failed: {e} [{mode_detail}]")
    try:
        data = json.loads(raw.strip().strip("`").removeprefix("json").strip())
        ok = data.get("ok") is True
    except ValueError:
        ok = False
    if not ok:
        return SmokeResult(False, mode, f"codex exec returned unexpected output: {raw[:120]!r}")
    used = {"chatgpt": "used ChatGPT login", "api_key": "used an API key login, NOT ChatGPT"}.get(mode, f"auth: {mode}")
    return SmokeResult(mode == "chatgpt", mode, f"codex exec OK, {used} ({mode_detail}; OPENAI_API_KEY unset)")
