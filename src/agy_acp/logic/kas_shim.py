"""KAS engine bundle shim for KiroCrew v0.17.0-rc.4+ and macOS LaunchAgent watcher."""

from __future__ import annotations

import ast
import json
import os
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ACP_SERVER_FILENAME",
    "DEFAULT_KIROCREW_APP",
    "INSTALL_RECORD_NAME",
    "LAUNCH_AGENT_LABEL",
    "LAUNCH_AGENT_PLIST_NAME",
    "LAUNCHER_FILENAME",
    "MANAGED_BY_VALUE",
    "KasShimError",
    "KasShimInstallResult",
    "KasShimStatus",
    "KasShimUninstallResult",
    "atomic_write_bytes",
    "atomic_write_text",
    "build_launch_agent_plist",
    "build_launcher_script",
    "default_launch_agent_log_path",
    "default_launch_agents_dir",
    "default_shim_root",
    "detect_kas_pin_version",
    "get_kas_shim_status",
    "install_kas_shim",
    "is_managed_shim_dir",
    "resolve_agy_acp_bin",
    "uninstall_kas_shim",
    "validate_version",
]

DEFAULT_KIROCREW_APP = Path("/Applications/KiroCrew.app")
LAUNCH_AGENT_LABEL = "com.agy-acp.kas-shim"
LAUNCH_AGENT_PLIST_NAME = f"{LAUNCH_AGENT_LABEL}.plist"
MANAGED_BY_VALUE = "agy-acp"
ACP_SERVER_FILENAME = "acp-server.js"
LAUNCHER_FILENAME = "launcher.sh"
INSTALL_RECORD_NAME = "install.json"

_VERSION_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]{0,63}$")
_KAS_PIN_REL_CANDIDATES: tuple[str, ...] = (
    "kirocrew-backend/lib/python3.12/site-packages/kiro_crew/acp/kas_pin.py",
    "kirocrew-backend-arm64/lib/python3.12/site-packages/kiro_crew/acp/kas_pin.py",
    "kirocrew-backend-x64/lib/python3.12/site-packages/kiro_crew/acp/kas_pin.py",
)
_ACP_SERVER_PLACEHOLDER = (
    "// agy-acp KAS shim placeholder (never executed; launcher.sh invokes agy-acp)\n"
)


class KasShimError(Exception):
    """Raised when a KAS shim operation fails validation or safety checks."""


@dataclass(frozen=True)
class KasShimInstallResult:
    """Outcome of installing a KAS bundle shim."""

    version: str
    shim_dir: Path
    install_json: Path
    launcher: Path
    acp_server: Path
    agy_acp_bin: str
    watch_plist: Path | None
    launchctl_loaded: bool


@dataclass(frozen=True)
class KasShimStatus:
    """Current state of the KAS bundle shim and macOS LaunchAgent watcher."""

    detected_pin: str | None
    kirocrew_app: Path
    shim_root: Path
    active_pin_shimmed: bool
    active_pin_managed: bool
    managed_versions: tuple[str, ...]
    launch_agent_plist: Path
    launch_agent_installed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize status to a JSON-compatible dictionary."""
        return {
            "detected_pin": self.detected_pin,
            "kirocrew_app": str(self.kirocrew_app),
            "shim_root": str(self.shim_root),
            "active_pin_shimmed": self.active_pin_shimmed,
            "active_pin_managed": self.active_pin_managed,
            "managed_versions": list(self.managed_versions),
            "launch_agent_plist": str(self.launch_agent_plist),
            "launch_agent_installed": self.launch_agent_installed,
        }


@dataclass(frozen=True)
class KasShimUninstallResult:
    """Outcome of removing managed KAS shims and the LaunchAgent watcher."""

    removed_versions: tuple[str, ...]
    skipped_unmanaged: tuple[str, ...]
    launch_agent_removed: bool
    launchctl_unloaded: bool


def default_shim_root() -> Path:
    """Return the default KiroCrew KAS engine root (`~/.kiro/crew/engines/kas`)."""
    return Path.home() / ".kiro" / "crew" / "engines" / "kas"


def default_launch_agents_dir() -> Path:
    """Return the default macOS LaunchAgents directory (`~/Library/LaunchAgents`)."""
    return Path.home() / "Library" / "LaunchAgents"


def default_launch_agent_log_path() -> Path:
    """Return the default macOS LaunchAgent log path (`~/Library/Logs/agy-acp-kas-shim.log`)."""
    return Path.home() / "Library" / "Logs" / "agy-acp-kas-shim.log"


def validate_version(version: str) -> str:
    """Validate a KAS pin version string, rejecting traversal and unsafe characters."""
    if (
        not version
        or ".." in version
        or "/" in version
        or "\\" in version
        or not _VERSION_RE.fullmatch(version)
    ):
        raise KasShimError(
            f"Invalid KAS version {version!r}: must match ^[0-9A-Za-z][0-9A-Za-z._-]{{0,63}}$ "
            "and must not contain '/' or '..'."
        )
    return version


def _find_kas_pin_file(kirocrew_app: Path) -> Path:
    backend_dist = kirocrew_app / "Contents" / "Resources" / "backend-dist"
    for rel in _KAS_PIN_REL_CANDIDATES:
        candidate = backend_dist / rel
        if candidate.is_file():
            return candidate
    if backend_dist.is_dir():
        for match in sorted(backend_dist.glob("**/kiro_crew/acp/kas_pin.py")):
            if match.is_file():
                return match
    raise KasShimError(
        f"Could not locate kiro_crew/acp/kas_pin.py under {backend_dist}. "
        "Pass --version <pin> or --kirocrew-app <path>."
    )


def _extract_kas_pin_literal(py_file: Path) -> str:
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    except (OSError, SyntaxError) as exc:
        raise KasShimError(f"Failed to read {py_file}: {exc}") from exc

    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "KAS_PIN_VERSION"
        ):
            try:
                value = ast.literal_eval(stmt.value)
            except (ValueError, TypeError, SyntaxError) as exc:
                raise KasShimError(f"Non-literal KAS_PIN_VERSION in {py_file}") from exc
            if isinstance(value, str):
                return value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "KAS_PIN_VERSION"
            and stmt.value is not None
        ):
            try:
                value = ast.literal_eval(stmt.value)
            except (ValueError, TypeError, SyntaxError) as exc:
                raise KasShimError(f"Non-literal KAS_PIN_VERSION in {py_file}") from exc
            if isinstance(value, str):
                return value

    raise KasShimError(f"KAS_PIN_VERSION assignment not found in {py_file}")


def detect_kas_pin_version(kirocrew_app: Path = DEFAULT_KIROCREW_APP) -> str:
    """Auto-detect `KAS_PIN_VERSION` from an installed `KiroCrew.app` bundle."""
    pin_file = _find_kas_pin_file(kirocrew_app.expanduser())
    return validate_version(_extract_kas_pin_literal(pin_file))


def resolve_agy_acp_bin(agy_acp_bin: str | Path | None = None) -> str:
    """Resolve the `agy-acp` executable path for `launcher.sh` and `LaunchAgent`."""
    if agy_acp_bin is not None:
        raw = str(agy_acp_bin).strip()
        if not raw:
            raise KasShimError("--agy-acp-bin must not be empty.")
        return raw

    found = shutil.which("agy-acp")
    if found:
        return str(Path(found).resolve())

    argv0 = sys.argv[0] if sys.argv else ""
    if argv0:
        return str(Path(argv0).expanduser().resolve())
    raise KasShimError("Could not locate `agy-acp` executable; pass --agy-acp-bin <path>.")


def atomic_write_bytes(target: Path, content: bytes, *, mode: int = 0o644) -> None:
    """Atomically write *content* to *target* with permissions *mode*."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(target: Path, content: str, *, mode: int = 0o644) -> None:
    """Atomically write UTF-8 *content* to *target* with permissions *mode*."""
    atomic_write_bytes(target, content.encode("utf-8"), mode=mode)


def build_launcher_script(agy_acp_bin: str) -> str:
    """Return the POSIX `/bin/sh` launcher script for KiroCrew's KAS bundle route."""
    quoted_bin = shlex.quote(agy_acp_bin)
    return (
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        '  case "$arg" in\n'
        "    --require|--require=*)\n"
        "      exit 0\n"
        "      ;;\n"
        "  esac\n"
        "done\n"
        f"exec {quoted_bin} acp --agent-engine kas\n"
    )


def _read_install_record(version_dir: Path) -> dict[str, Any] | None:
    record_path = version_dir / INSTALL_RECORD_NAME
    if not record_path.is_file():
        return None
    try:
        data = json.loads(record_path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    return data if isinstance(data, dict) else None


def is_managed_shim_dir(version_dir: Path) -> bool:
    """Return True if *version_dir* contains an `agy-acp`-managed `install.json`."""
    record = _read_install_record(version_dir)
    return record is not None and record.get("managed_by") == MANAGED_BY_VALUE


def _resolve_version_dir(root: Path, version: str) -> Path:
    validated = validate_version(version)
    resolved_root = root.expanduser().resolve()
    version_dir = (root.expanduser() / validated).resolve()
    if version_dir.parent != resolved_root:
        raise KasShimError(f"Version directory {version_dir} escapes root {resolved_root}.")
    return root.expanduser() / validated


def build_launch_agent_plist(
    *,
    agy_acp_bin: str,
    root: Path,
    kirocrew_app: Path,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Build the macOS LaunchAgent plist payload watching `KiroCrew.app/Contents/Info.plist`."""
    program_args = [agy_acp_bin, "kas-shim", "install"]
    if root.expanduser() != default_shim_root():
        program_args.extend(["--root", str(root.expanduser())])
    if kirocrew_app.expanduser() != DEFAULT_KIROCREW_APP:
        program_args.extend(["--kirocrew-app", str(kirocrew_app.expanduser())])

    effective_log = str((log_path or default_launch_agent_log_path()).expanduser())
    return {
        "Label": LAUNCH_AGENT_LABEL,
        "ProgramArguments": program_args,
        "WatchPaths": [str(kirocrew_app.expanduser() / "Contents" / "Info.plist")],
        "RunAtLoad": True,
        "StandardOutPath": effective_log,
        "StandardErrorPath": effective_log,
    }


def _load_launch_agent(plist_path: Path) -> bool:
    if sys.platform != "darwin":
        raise KasShimError(
            "Loading a macOS LaunchAgent via launchctl is only supported on macOS; "
            "pass --no-load to write the plist without loading it."
        )
    domain = f"gui/{os.getuid()}"
    first = subprocess.run(
        ["launchctl", "bootstrap", domain, str(plist_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if first.returncode == 0:
        return True

    subprocess.run(
        ["launchctl", "bootout", f"{domain}/{LAUNCH_AGENT_LABEL}"],
        capture_output=True,
        text=True,
        check=False,
    )
    second = subprocess.run(
        ["launchctl", "bootstrap", domain, str(plist_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if second.returncode != 0:
        err = (second.stderr or second.stdout or "").strip()
        raise KasShimError(
            f"launchctl bootstrap failed for {plist_path} (rc={second.returncode}): {err}"
        )
    return True


def _unload_launch_agent() -> bool:
    if sys.platform != "darwin":
        return False
    domain = f"gui/{os.getuid()}"
    proc = subprocess.run(
        ["launchctl", "bootout", f"{domain}/{LAUNCH_AGENT_LABEL}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def install_kas_shim(
    *,
    version: str | None = None,
    root: Path | None = None,
    kirocrew_app: Path = DEFAULT_KIROCREW_APP,
    agy_acp_bin: str | Path | None = None,
    watch: bool = False,
    no_load: bool = False,
    launch_agents_dir: Path | None = None,
    force: bool = False,
) -> KasShimInstallResult:
    """Install the `agy-acp` KAS bundle shim and optional macOS LaunchAgent watcher."""
    pin = validate_version(version) if version is not None else detect_kas_pin_version(kirocrew_app)
    effective_root = (root or default_shim_root()).expanduser()
    resolved_bin = resolve_agy_acp_bin(agy_acp_bin)
    version_dir = _resolve_version_dir(effective_root, pin)

    if version_dir.exists() and not is_managed_shim_dir(version_dir) and not force:
        raise KasShimError(
            f"Refusing to overwrite non-agy-acp bundle at {version_dir}; pass --force to replace."
        )

    version_dir.mkdir(parents=True, exist_ok=True)
    acp_server_path = version_dir / ACP_SERVER_FILENAME
    launcher_path = version_dir / LAUNCHER_FILENAME
    install_json_path = version_dir / INSTALL_RECORD_NAME

    atomic_write_text(acp_server_path, _ACP_SERVER_PLACEHOLDER, mode=0o644)
    atomic_write_text(launcher_path, build_launcher_script(resolved_bin), mode=0o755)
    record = {
        "acp_server": ACP_SERVER_FILENAME,
        "node_bin": LAUNCHER_FILENAME,
        "node_version": "",
        "managed_by": MANAGED_BY_VALUE,
    }
    atomic_write_text(
        install_json_path,
        json.dumps(record, indent=2) + "\n",
        mode=0o644,
    )

    watch_plist: Path | None = None
    launchctl_loaded = False
    if watch:
        agents_dir = (launch_agents_dir or default_launch_agents_dir()).expanduser()
        watch_plist = agents_dir / LAUNCH_AGENT_PLIST_NAME
        plist_payload = build_launch_agent_plist(
            agy_acp_bin=resolved_bin,
            root=effective_root,
            kirocrew_app=kirocrew_app,
        )
        atomic_write_bytes(watch_plist, plistlib.dumps(plist_payload), mode=0o644)
        if not no_load:
            launchctl_loaded = _load_launch_agent(watch_plist)

    return KasShimInstallResult(
        version=pin,
        shim_dir=version_dir,
        install_json=install_json_path,
        launcher=launcher_path,
        acp_server=acp_server_path,
        agy_acp_bin=resolved_bin,
        watch_plist=watch_plist,
        launchctl_loaded=launchctl_loaded,
    )


def get_kas_shim_status(
    *,
    root: Path | None = None,
    kirocrew_app: Path = DEFAULT_KIROCREW_APP,
    launch_agents_dir: Path | None = None,
) -> KasShimStatus:
    """Inspect active KAS pin, managed shim versions, and LaunchAgent watcher state."""
    effective_root = (root or default_shim_root()).expanduser()
    effective_app = kirocrew_app.expanduser()
    plist_path = (launch_agents_dir or default_launch_agents_dir()).expanduser() / (
        LAUNCH_AGENT_PLIST_NAME
    )

    try:
        detected_pin: str | None = detect_kas_pin_version(effective_app)
    except KasShimError:
        detected_pin = None

    managed: list[str] = []
    if effective_root.is_dir():
        for entry in sorted(effective_root.iterdir(), key=lambda p: p.name):
            if entry.is_dir() and is_managed_shim_dir(entry):
                managed.append(entry.name)

    active_pin_shimmed = False
    active_pin_managed = False
    if detected_pin is not None:
        pin_dir = effective_root / detected_pin
        active_pin_shimmed = (pin_dir / INSTALL_RECORD_NAME).is_file()
        active_pin_managed = is_managed_shim_dir(pin_dir)

    return KasShimStatus(
        detected_pin=detected_pin,
        kirocrew_app=effective_app,
        shim_root=effective_root,
        active_pin_shimmed=active_pin_shimmed,
        active_pin_managed=active_pin_managed,
        managed_versions=tuple(managed),
        launch_agent_plist=plist_path,
        launch_agent_installed=plist_path.is_file(),
    )


def uninstall_kas_shim(
    *,
    version: str | None = None,
    root: Path | None = None,
    no_load: bool = False,
    launch_agents_dir: Path | None = None,
) -> KasShimUninstallResult:
    """Remove `agy-acp`-managed KAS shim directories and unload/remove the LaunchAgent."""
    effective_root = (root or default_shim_root()).expanduser()
    removed: list[str] = []
    skipped: list[str] = []

    if version is not None:
        version_dir = _resolve_version_dir(effective_root, version)
        if version_dir.exists():
            if not is_managed_shim_dir(version_dir):
                raise KasShimError(
                    f"Refusing to remove {version_dir}: bundle is not managed by agy-acp."
                )
            shutil.rmtree(version_dir)
            removed.append(version)
    elif effective_root.is_dir():
        for entry in sorted(effective_root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            if is_managed_shim_dir(entry):
                shutil.rmtree(entry)
                removed.append(entry.name)
            elif (entry / INSTALL_RECORD_NAME).is_file():
                skipped.append(entry.name)

    plist_path = (launch_agents_dir or default_launch_agents_dir()).expanduser() / (
        LAUNCH_AGENT_PLIST_NAME
    )
    launchctl_unloaded = False
    launch_agent_removed = False
    if plist_path.is_file():
        if not no_load:
            launchctl_unloaded = _unload_launch_agent()
        plist_path.unlink(missing_ok=True)
        launch_agent_removed = True

    return KasShimUninstallResult(
        removed_versions=tuple(removed),
        skipped_unmanaged=tuple(skipped),
        launch_agent_removed=launch_agent_removed,
        launchctl_unloaded=launchctl_unloaded,
    )
