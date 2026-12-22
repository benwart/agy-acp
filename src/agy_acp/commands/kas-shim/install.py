"""Install the agy-acp KAS bundle shim and optional macOS LaunchAgent watcher."""

from __future__ import annotations

import sys
from pathlib import Path

from agy_acp.logic.kas_shim import (
    DEFAULT_KIROCREW_APP,
    KasShimError,
    install_kas_shim,
)


def default(
    *,
    version: str | None = None,
    root: Path | None = None,
    kirocrew_app: Path = DEFAULT_KIROCREW_APP,
    agy_acp_bin: str | None = None,
    watch: bool = False,
    no_load: bool = False,
    launch_agents_dir: Path | None = None,
    force: bool = False,
) -> int:
    """Install a KiroCrew KAS bundle shim pointing at `agy-acp acp --agent-engine kas`."""
    try:
        result = install_kas_shim(
            version=version,
            root=root,
            kirocrew_app=kirocrew_app,
            agy_acp_bin=agy_acp_bin,
            watch=watch,
            no_load=no_load,
            launch_agents_dir=launch_agents_dir,
            force=force,
        )
    except KasShimError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Installed agy-acp KAS shim for {result.version}")
    print(f"Shim dir:   {result.shim_dir}")
    print(f"Target bin: {result.agy_acp_bin}")
    if result.watch_plist is not None:
        loaded_state = "loaded" if result.launchctl_loaded else "written (not loaded)"
        print(f"Watcher:    {result.watch_plist} ({loaded_state})")
    return 0
