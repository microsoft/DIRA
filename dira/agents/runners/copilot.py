# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

from dira.agents.runner import (
    MCP_NAME,
    TOKEN_KEYS,
    Job,
    ParsedAttempt,
    scratch_home,
    startup_text,
)
from dira.agents.runners import Runner, effort_level, write_mcp_json

WEB_TOOLS = ("web_search", "web_fetch")


WEB_FLAGS = ["--allow-tool", "github-mcp-server", "--allow-tool", "web_fetch", "--allow-all-urls"]
NO_TOOLS = "dira-none"
TOKEN_ENV = ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")


class CopilotRunner(Runner):
    name = "copilot"
    exe = "copilot.exe" if os.name == "nt" else "copilot"

    default_model = "gpt-6-astra"
    prefix = f"{MCP_NAME}-"

    def prepare(self, job: Job) -> None:
        write_mcp_json(job, tools=["*"])

    def command(self, job: Job, model: str | None, effort: str, cwd: Path) -> list[str]:
        run = job.run_dir
        # the prompt goes on stdin: no command line limit (32K characters on Windows); `-p` would
        # make the CLI ignore stdin
        cmd = [self.exe]
        if model:
            cmd += ["--model", model]
        cmd += ["--reasoning-effort", effort_level(effort)]
        cmd += ["--output-format", "json", "--allow-tool", MCP_NAME, "--no-ask-user"]
        cmd += WEB_FLAGS if job.web else ["--disable-builtin-mcps"]
        cmd += ["--disable-mcp-server", "dira"]
        cmd += ["--no-custom-instructions", "--no-auto-update"]
        cmd += ["--log-dir", str(run), "--usage-output-file", str(run / "usage.json")]
        cmd += ["--available-tools", *(self.tool_list(job.tools, job.web) or [NO_TOOLS])]
        if job.mcp is not None:
            cmd += ["--additional-mcp-config", f"@{run / 'mcp.json'}"]
        if job.image is not None:
            cmd += ["--attachment", str(job.image)]
        return cmd

    def stdin(self, job: Job) -> bytes:
        return (job.run_dir / "prompt.md").read_bytes()

    def tool_list(self, tools: tuple[str, ...], web: bool) -> list[str]:
        return [self.prefix + t for t in tools] + (list(WEB_TOOLS) if web else [])

    def env(self, job: Job) -> dict[str, str]:
        env = {"COPILOT_AUTO_UPDATE": "false", "USE_TGREP": "false"}
        sign_in = own_home_sign_in(os.environ)
        if sign_in is not None:
            home = scratch_home(job.run_dir)
            home.mkdir(mode=0o700, parents=True, exist_ok=True)
            env |= {"COPILOT_HOME": str(home), **sign_in}
        return env

    def parse(
        self, job: Job, code: int, stderr: str, events: list[dict], model: str | None
    ) -> ParsedAttempt:
        p = ParsedAttempt(text=final_text(events))
        p.tokens, p.premium_requests = read_usage(job.run_dir, events)
        if job.mcp is not None:
            p.tool_failure = mcp_failure(events)
        p.startup = p.text == "" and startup_text(stderr)
        return p


def user_home(environ: Mapping[str, str]) -> Path:
    return Path(environ.get("COPILOT_HOME") or Path.home() / ".copilot").expanduser()


def stored_token(config_json: Path) -> str | None:
    try:
        text = config_json.read_text(encoding="utf-8")
    except OSError:
        return None
    body = "\n".join(x for x in text.splitlines() if not x.lstrip().startswith("//"))
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    last = data.get("lastLoggedInUser")
    if not isinstance(last, dict):
        return None
    login = last.get("login")
    if not isinstance(login, str) or not login:
        return None
    key = f"{last.get('host') or 'https://github.com'}:{login}"
    tokens = data.get("copilotTokens")
    token = tokens.get(key) if isinstance(tokens, dict) else None
    auth = data.get("authTokens")
    if not token and isinstance(auth, dict) and isinstance(auth.get(key), dict):
        token = auth[key].get("token")
    return token if isinstance(token, str) and token else None


def own_home_sign_in(environ: Mapping[str, str]) -> dict[str, str] | None:
    named = [k for k in TOKEN_ENV if environ.get(k)]
    injected = named == ["GITHUB_TOKEN"] and bool(environ.get("CODESPACES"))
    if named and not injected:
        return {}
    token = stored_token(user_home(environ) / "config.json")
    if token is not None:
        return {"COPILOT_GITHUB_TOKEN": token}
    return None


def final_text(events: list[dict]) -> str:
    text = ""
    for d in events:
        if d.get("type") == "assistant.message":
            c = (d.get("data") or {}).get("content")
            if isinstance(c, str) and c.strip():
                text = c
    return text


def mcp_failure(events: list[dict]) -> str:
    for d in events:
        data = d.get("data") or {}
        if (
            d.get("type") == "session.mcp_server_status_changed"
            and data.get("serverName") == MCP_NAME
            and data.get("status") == "failed"
        ):
            return str(data.get("error") or "unit server failed")
    return ""


def read_usage(run_dir: Path, events: list[dict]) -> tuple[dict, int]:
    try:
        u = json.loads((run_dir / "usage.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        u = {}
    tokens = dict.fromkeys(TOKEN_KEYS, 0)
    td = u.get("tokenDetails") or {}
    if td:
        for k in ("input", "output", "cache_read", "cache_write"):
            tokens[k] = int((td.get(k) or {}).get("tokenCount", 0) or 0)
        tokens["reasoning"] = sum(
            int((m.get("usage") or {}).get("reasoningTokens", 0) or 0)
            for m in (u.get("modelMetrics") or {}).values()
        )
    else:
        for d in events:
            if d.get("type") != "assistant.usage":
                continue
            data = d.get("data") or {}
            tokens["input"] += int(data.get("inputTokens", 0) or 0)
            tokens["output"] += int(data.get("outputTokens", 0) or 0)
            tokens["cache_read"] += int(data.get("cacheReadTokens", 0) or 0)
            tokens["cache_write"] += int(data.get("cacheWriteTokens", 0) or 0)
            tokens["reasoning"] += int(data.get("reasoningTokens", 0) or 0)
    requests = int(u.get("totalPremiumRequestCost", 0) or 0)
    if requests == 0 and int(u.get("totalNanoAiu", 0) or 0) > 0:
        requests = 1
    return tokens, requests
