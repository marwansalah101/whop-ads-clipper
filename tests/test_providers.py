import json
import os
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from clipper.config import AnthropicCfg, CodexCfg
from clipper.errors import SelectionError
from clipper.select.anthropic_api import AnthropicProvider
from clipper.select.base import OUTPUT_SCHEMA
from clipper.select.codex_exec import CodexExecProvider

GOOD = json.dumps({"decisions": []})


def test_codex_cmd_flags():
    p = CodexExecProvider(CodexCfg(model="gpt-5-codex", extra_args=["--foo"]))
    from pathlib import Path

    cmd = p.build_cmd(Path("/s.json"), Path("/o.json"))
    assert cmd[1:3] == ["exec", "--skip-git-repo-check"]
    for flag in ("--sandbox", "read-only", "--output-schema", "/s.json", "--output-last-message", "/o.json", "--model", "--foo"):
        assert flag in cmd
    assert cmd[-1] == "-"


def test_codex_fake_runner_reads_last_message():
    def runner(cmd, input, capture_output, timeout, cwd):
        assert b"CANDIDATES" in input
        out = cmd[cmd.index("--output-last-message") + 1]
        schema = json.loads(open(cmd[cmd.index("--output-schema") + 1]).read())
        assert schema["required"] == ["decisions"]
        open(out, "w").write(GOOD)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    assert CodexExecProvider(CodexCfg(), runner=runner).complete("CANDIDATES", OUTPUT_SCHEMA) == GOOD


@pytest.mark.parametrize("stderr,frag", [
    (b"Error: not logged in. Run codex login", "login problem"),
    (b"You've hit your usage limit", "usage limit"),
    (b"segfault", "exited 1"),
])
def test_codex_failures(stderr, frag):
    runner = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, b"", stderr)
    with pytest.raises(SelectionError) as e:
        CodexExecProvider(CodexCfg(), runner=runner).complete("x", OUTPUT_SCHEMA)
    assert frag in str(e.value)


def test_codex_real_subprocess_with_fake_binary(tmp_path):
    fake = tmp_path / "codex"
    fake.write_text(f"""#!{sys.executable}
import sys, json
args = sys.argv[1:]
prompt = sys.stdin.read()
out = args[args.index('--output-last-message') + 1]
open(out, 'w').write(json.dumps({{"decisions": [], "echo": len(prompt)}}))
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    res = CodexExecProvider(CodexCfg(binary=str(fake), timeout_s=30)).complete("hello", OUTPUT_SCHEMA)
    assert json.loads(res)["echo"] == 5
    with pytest.raises(SelectionError):
        CodexExecProvider(CodexCfg(binary=str(tmp_path / "missing"))).complete("x", OUTPUT_SCHEMA)


class FakeAnthropic:
    def __init__(self, stop="end_turn", text=GOOD):
        self.kwargs = None
        outer = self

        class Msgs:
            def create(self, **kw):
                outer.kwargs = kw
                return SimpleNamespace(stop_reason=stop, stop_details=None,
                                       content=[SimpleNamespace(type="text", text=text)])

        self.messages = Msgs()
        self.beta = SimpleNamespace(messages=Msgs())


def test_anthropic_provider_structured_output():
    client = FakeAnthropic()
    assert AnthropicProvider(AnthropicCfg(), client=client).complete("p", OUTPUT_SCHEMA) == GOOD
    kw = client.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"]["format"] == {"type": "json_schema", "schema": OUTPUT_SCHEMA}
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    with pytest.raises(SelectionError):
        AnthropicProvider(AnthropicCfg(), client=FakeAnthropic(stop="refusal")).complete("p", OUTPUT_SCHEMA)
    with pytest.raises(SelectionError):
        AnthropicProvider(AnthropicCfg(), client=FakeAnthropic(stop="max_tokens")).complete("p", OUTPUT_SCHEMA)
