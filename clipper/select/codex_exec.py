"""codex_exec provider: headless `codex exec` using the ChatGPT login in ~/.codex/auth.json."""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from ..config import CodexCfg
from ..errors import SelectionError
from .base import LLMProvider

log = logging.getLogger(__name__)

_AUTH_HINT = re.compile(r"(log ?in|unauthori[sz]ed|401|auth\.json|refresh token|expired)", re.I)
_LIMIT_HINT = re.compile(r"(usage limit|rate limit|429|quota)", re.I)


class CodexExecProvider(LLMProvider):
    name = "codex_exec"

    def __init__(self, cfg: CodexCfg, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run):
        self.cfg = cfg
        self.runner = runner

    def build_cmd(self, schema_path: Path, out_path: Path) -> list[str]:
        binary = shutil.which(self.cfg.binary) or self.cfg.binary
        cmd = [binary, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--color", "never",
               "--output-last-message", str(out_path)]
        if self.cfg.use_output_schema:
            cmd += ["--output-schema", str(schema_path)]
        if self.cfg.model:
            cmd += ["--model", self.cfg.model]
        cmd += list(self.cfg.extra_args)
        cmd.append("-")  # read the prompt from stdin
        return cmd

    def complete(self, prompt: str, schema: dict) -> str:
        with tempfile.TemporaryDirectory(prefix="clipper-codex-") as td:
            tdp = Path(td)
            schema_path = tdp / "schema.json"
            out_path = tdp / "last_message.json"
            schema_path.write_text(json.dumps(schema))
            cmd = self.build_cmd(schema_path, out_path)
            try:
                res = self.runner(cmd, input=prompt.encode("utf-8"), capture_output=True, timeout=self.cfg.timeout_s, cwd=td)
            except FileNotFoundError:
                raise SelectionError(f"codex binary not found ({self.cfg.binary}); install it or set llm.provider") from None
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
