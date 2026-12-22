"""Remove agy-acp-managed KAS bundle shims and unload the macOS LaunchAgent watcher."""

from __future__ import annotations

import sys
from pathlib import Path

from agy_acp.logic.kas_shim import KasShimError, uninstall_kas_shim


def default(
    *,
    version: str | None = None,
    root: Path | None = None,
    no_load: bool = False,
    launch_agents_dir: Path | None = None,
) -> int:
    """Remove agy-acp-managed KAS shims and unload/delete the LaunchAgent plist if present."""
    try:
        result = uninstall_kas_shim(
            version=version,
            root=root,
            no_load=no_load,
            launch_agents_dir=launch_agents_dir,
        )
    except KasShimError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    removed_label = ", ".join(result.removed_versions) if result.removed_versions else "none"
    print(f"Removed shims:     {removed_label}")
    if result.skipped_unmanaged:
        print(f"Skipped unmanaged: {', '.join(result.skipped_unmanaged)}")
    if result.launch_agent_removed:
        unload_state = "unloaded and removed" if result.launchctl_unloaded else "removed"
        print(f"LaunchAgent:       {unload_state}")
    return 0
