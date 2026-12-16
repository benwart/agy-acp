"""Non-interactive KiroCrew CLI compatibility command (`--list-models` and `/usage`)."""

from __future__ import annotations

import json
import sys
from typing import Annotated, Any

import anyio
from cyclopts import Parameter

from agy_acp.commands.serve import (
    AGENT_ENGINE_HELP,
    WORKSPACE_TRUST_HELP,
    normalize_agent_engine,
    normalize_workspace_trust,
)
from agy_acp.logic.quota_tracker import QuotaTracker, format_local_reset_date
from agy_acp.providers.agy_acp_client import AgyAcpClientProvider

DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000


async def default(
    *prompts: str,
    list_models: bool = False,
    format: str = "text",
    no_interactive: bool = False,
    agent_engine: Annotated[str | None, Parameter(help=AGENT_ENGINE_HELP)] = None,
    workspace_trust: Annotated[str | None, Parameter(help=WORKSPACE_TRUST_HELP)] = None,
    agent: str | None = None,
    model: str | None = None,
    **extra_kwargs: Any,
) -> int:
    """Execute KiroCrew `--list-models` catalog query or non-interactive `/usage` scrape."""
    try:
        normalize_agent_engine(agent_engine)
        normalize_workspace_trust(workspace_trust)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)

    await anyio.sleep(0)
    _ = (format, no_interactive, agent_engine, workspace_trust, agent, model, extra_kwargs)

    if list_models:
        async with AgyAcpClientProvider() as provider:
            discovered = await provider.discover_models()
        catalog_rows = [
            {
                "model_id": m["modelId"],
                "model_name": m["modelId"],
                "display_name": m.get("name") or m["modelId"],
                "description": m.get("description") or m.get("name") or m["modelId"],
                "context_window_tokens": DEFAULT_CONTEXT_WINDOW_TOKENS,
            }
            for m in discovered
            if m.get("modelId")
        ]
        print(json.dumps({"models": catalog_rows}))
        return 0

    prompt_text = " ".join(prompts).strip()
    if prompt_text in {"/usage", "/quota", "/credits"} or not prompt_text:
        tracker = QuotaTracker()
        try:
            status = await tracker.get_unified_status()
        except OSError, RuntimeError, TimeoutError:
            status = tracker.get_cached_status()
        kiro_credits = status.get("credits", {}).get("kiro_credits", {})
        capacity = float(kiro_credits.get("credit_capacity", 200.0) or 200.0)
        remaining = float(kiro_credits.get("effective_credits", capacity))
        used_credits = round(max(0.0, capacity - remaining), 1)
        plan_credits = round(capacity, 1)
        raw_reset = str(kiro_credits.get("reset_time", "") or "")
        reset_date = format_local_reset_date(raw_reset) or "2026-10-24"
        md = await tracker.format_slash_command_response(prompt_text or "/usage", status=status)
        print(
            f"Estimated Usage | resets on {reset_date} | Antigravity\n"
            f"Credits used: 0.0\n"
            f"({used_credits} of {plan_credits} covered in plan)\n\n"
            f"{md}"
        )
        return 0

    async with AgyAcpClientProvider() as provider:
        outcome = await provider.stream_prompt(
            cwd=".",
            prompt=prompt_text,
            model=model,
            session_id="cli-chat",
        )
    print(outcome.response)
    return 0
