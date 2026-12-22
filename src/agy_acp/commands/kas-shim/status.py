"""Inspect KiroCrew KAS pin, installed agy-acp shims, and macOS LaunchAgent watcher."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

from cyclopts import Parameter

from agy_acp.logic.kas_shim import DEFAULT_KIROCREW_APP, get_kas_shim_status


def default(
    *,
    root: Path | None = None,
    kirocrew_app: Path = DEFAULT_KIROCREW_APP,
    launch_agents_dir: Path | None = None,
    json_output: Annotated[bool, Parameter(name="--json", negative="")] = False,
) -> int:
    """Display active KiroCrew KAS pin, managed shim versions, and LaunchAgent status."""
    status = get_kas_shim_status(
        root=root,
        kirocrew_app=kirocrew_app,
        launch_agents_dir=launch_agents_dir,
    )
    if json_output:
        print(json.dumps(status.to_dict(), indent=2))
        return 0

    pin_label = status.detected_pin or "not detected"
    if status.detected_pin is None:
        active_label = "unknown"
    elif status.active_pin_managed:
        active_label = "shimmed (agy-acp managed)"
    elif status.active_pin_shimmed:
        active_label = "installed (unmanaged KiroCrew KAS bundle)"
    else:
        active_label = "not shimmed"

    managed_label = ", ".join(status.managed_versions) if status.managed_versions else "none"
    plist_label = (
        f"installed ({status.launch_agent_plist})"
        if status.launch_agent_installed
        else "not installed"
    )
    print(f"Detected pin:  {pin_label}")
    print(f"Shim root:     {status.shim_root}")
    print(f"Active pin:    {active_label}")
    print(f"Managed shims: {managed_label}")
    print(f"LaunchAgent:   {plist_label}")
    return 0
