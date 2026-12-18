"""Full-duplex ACP stdio client provider for driving `agy acp --stdio --process-per-session`."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import errno
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Self

import anyio
import anyio.abc
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from anyio.streams.text import TextReceiveStream
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.context import Context

from agy_acp.logic.retry_warning_filter import RetryFilterStep, RetryWarningStreamFilter
from agy_acp.logic.tool_classifier import (
    FALLBACK_MODELS,
    PATH_ARGUMENT_KEYS,
    PER_SESSION_MCP_ENV_KEYS,
    PromptOutcome,
    QueuedSteer,
    ToolCallClassification,
    ToolCallEvent,
    ToolPermissionDecision,
    _extract_first_str,
    _pairs_to_dict,
    _resolve_builtin_triple,
    _split_model_effort_suffix,
    build_scrubbed_subprocess_env,
    classify_tool_call_step,
    list_agy_binary_candidates,
    resolve_agy_binary,
    resolve_model_for_effort,
    translate_mcp_server,
)
from agy_acp.logic.wire.base import DEFAULT_MODEL_ID, synthesize_task_command
from agy_acp.providers.acp_logger import log_acp_event, redact_sensitive_data
from agy_acp.providers.state_store import SqliteStateStoreProvider, is_auto_oauth_disabled
from agy_acp.providers.telemetry import get_telemetry

_NATIVE_SUBAGENT_TOOLS: frozenset[str] = frozenset(
    {"invoke_subagent", "define_subagent", "manage_subagents", "invoke_sub_agent"}
)
_READ_ONLY_ACP_KINDS: frozenset[str] = frozenset({"read", "search", "fetch"})
_FAILED_TOOL_STATUSES: frozenset[str] = frozenset({"failed", "error", "cancelled", "canceled"})
_DONE_TOOL_STATUSES: frozenset[str] = frozenset({"completed", "done", "succeeded"})
_KIND_TO_FALLBACK_TOOL: dict[str, str] = {
    "execute": "run_command",
    "read": "read_file",
    "edit": "edit_file",
    "delete": "delete_file",
    "search": "grep_search",
    "fetch": "web_fetch",
}


class AgyAcpError(RuntimeError):
    """Base error raised by `AgyAcpClientProvider`."""


_CORRUPTION_SIGNAL_NAMES: frozenset[str] = frozenset(
    {"SIGKILL", "SIGBUS", "SIGSEGV", "SIGILL", "SIGABRT"}
)
_EBADARCH_ERRNO: int = getattr(errno, "EBADARCH", 86)


def _decode_signal_name(returncode: int) -> str:
    """Decode a negative POSIX return code into its signal name."""
    sig_num = -returncode
    try:
        return signal.Signals(sig_num).name
    except ValueError:
        return f"SIG{sig_num}"


def _format_process_exit_status(returncode: int | None) -> str:
    """Format a subprocess return code, decoding POSIX negative signal numbers."""
    if returncode is None:
        return "code=unknown"
    if returncode < 0:
        sig_num = -returncode
        sig_name = _decode_signal_name(returncode)
        return f"code={returncode}/{sig_name} (shell exit {128 + sig_num})"
    return f"code={returncode}"


class AgyAcpTransportError(AgyAcpError):
    """Raised when the `agy acp` subprocess exits unexpectedly or closes stdio."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        bin_path: str | None = None,
        os_errno: int | None = None,
        failure_kind: str | None = None,
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.bin_path = bin_path
        self.os_errno = os_errno
        self.failure_kind = failure_kind


def _preflight_check_binary(bin_path: str) -> AgyAcpTransportError | None:
    """Check an existing candidate binary file for 0-byte truncation or missing execute bits."""
    path = Path(bin_path)
    try:
        if not path.is_file():
            return None
        file_size = path.stat().st_size
    except OSError:
        return None

    if file_size == 0:
        return AgyAcpTransportError(
            f"agy binary at {bin_path} is empty (0-byte file)",
            bin_path=bin_path,
            failure_kind="empty_binary",
        )
    if os.name != "nt" and not os.access(bin_path, os.X_OK):
        return AgyAcpTransportError(
            f"agy binary at {bin_path} is not executable (Permission denied)",
            bin_path=bin_path,
            os_errno=errno.EACCES,
            failure_kind="not_executable",
        )
    return None


def _diagnose_binary_failure(err: AgyAcpTransportError) -> tuple[str | None, str | None]:
    """Classify a transport error into `(category, short_cause)` for remediation guidance."""
    if err.failure_kind == "empty_binary":
        return "corrupted", "empty (0-byte) file"
    if err.failure_kind == "not_executable" or err.os_errno == errno.EACCES:
        return "permission", "not executable / permission denied"
    if err.os_errno == errno.ENOEXEC:
        return "corrupted", "Exec format error"
    if err.os_errno == _EBADARCH_ERRNO or "bad cpu type" in str(err).lower():
        return "corrupted", "Bad CPU type / incompatible architecture"
    if err.os_errno == errno.ENOENT:
        return "missing", "binary not found"
    if err.returncode is not None and err.returncode < 0:
        sig_name = _decode_signal_name(err.returncode)
        if sig_name in _CORRUPTION_SIGNAL_NAMES:
            return "corrupted", _format_process_exit_status(err.returncode)
    return None, None


def _format_binary_remediation_hint(
    failures: Sequence[AgyAcpTransportError],
    *,
    is_pinned: bool,
) -> str | None:
    """Build an actionable remediation hint for corrupted, unusable, or missing `agy` binaries."""
    category: str | None = None
    primary_path: str | None = None
    for err in failures:
        diag_cat, _ = _diagnose_binary_failure(err)
        if diag_cat is not None:
            category = diag_cat
            primary_path = err.bin_path
            break
    if category is None:
        return None

    target = primary_path or (failures[0].bin_path if failures else None) or "agy"
    agy_bin_step = (
        "update or unset AGY_BIN to point to a working agy binary"
        if is_pinned
        else "set AGY_BIN to a working agy binary"
    )
    if category == "corrupted":
        return (
            f"Hint: The agy binary at {target} may be corrupted, truncated, or rejected by OS "
            f"code-signing/Gatekeeper. Reinstall agy, remove or replace {target}, "
            f"or {agy_bin_step}."
        )
    if category == "permission":
        return (
            f"Hint: The agy binary at {target} is not executable (Permission denied). "
            f"Run 'chmod +x {target}', reinstall agy, or {agy_bin_step}."
        )
    return f"Hint: The agy binary at {target} was not found. Reinstall agy or {agy_bin_step}."


def _format_binary_failure_error(
    failures: Sequence[AgyAcpTransportError],
    *,
    is_pinned: bool,
) -> AgyAcpTransportError:
    """Combine candidate failure details with an actionable remediation hint when applicable."""
    primary = failures[0]
    hint = _format_binary_remediation_hint(failures, is_pinned=is_pinned)
    if len(failures) == 1:
        base_msg = str(primary)
    else:
        combined = "; ".join(str(err) for err in failures)
        base_msg = f"All agy CLI candidates failed: {combined}"
    final_msg = f"{base_msg}. {hint}" if hint else base_msg
    return AgyAcpTransportError(
        final_msg,
        returncode=primary.returncode,
        bin_path=primary.bin_path,
        os_errno=primary.os_errno,
        failure_kind=primary.failure_kind,
    )


def _format_binary_fallback_warning(
    failures: Sequence[AgyAcpTransportError],
    *,
    active_bin: str,
) -> str:
    """Build a concise user-facing warning when falling back from a broken primary `agy` binary."""
    primary = failures[0]
    failed_bin = primary.bin_path or "agy"
    category, short_cause = _diagnose_binary_failure(primary)
    if short_cause:
        detail = short_cause
        if category == "corrupted":
            detail = (
                f"{short_cause}; binary may be corrupted, truncated, "
                "or rejected by OS code-signing/Gatekeeper"
            )
    elif primary.returncode is not None:
        detail = _format_process_exit_status(primary.returncode)
    else:
        detail = str(primary)
    return (
        f"Warning: primary agy binary at {failed_bin} failed ({detail}); "
        f"using fallback {active_bin}. "
        f"Remove or reinstall {failed_bin} (or set AGY_BIN={active_bin}) to fix permanently."
    )


def _emit_stderr_warning(message: str) -> None:
    """Write a user-facing warning line to `stderr` without touching JSON-RPC `stdout`."""
    with contextlib.suppress(OSError):
        sys.stderr.write(f"{message}\n")
        sys.stderr.flush()


class AgyAcpRpcError(AgyAcpError):
    """Raised when `agy acp` returns a JSON-RPC 2.0 error response."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"JSON-RPC error {code}: {message}")
        self.code = code
        self.rpc_message = message
        self.data = data


_SESSION_NEW_RETRY_DELAYS: tuple[float, ...] = (0.15, 0.35, 0.7)
_TRANSIENT_SESSION_NEW_MARKERS: tuple[str, ...] = (
    "failed to start antigravity conversation",
    "initialized by another opener",
)
DEFAULT_AUTH_TIMEOUT_SECONDS: float = 180.0
_AUTH_FAILURE_COOLDOWN_SECONDS: float = 15.0
_AUTH_REMEDIATION_HINT: str = "Run 'agy login' or 'agy-acp login' to sign back in."
_AUTH_REQUIRED_MARKERS: tuple[str, ...] = (
    "authentication required",
    "unauthenticated",
    "not logged in",
    "sign-in required",
    "signinrequired",
)


def _is_transient_session_new_error(exc: AgyAcpRpcError) -> bool:
    """Return True when `exc` is a transient `-32603` conversation DB opener race."""
    if exc.code != -32603:
        return False
    haystack = f"{exc} {exc.data or ''}".lower()
    return any(marker in haystack for marker in _TRANSIENT_SESSION_NEW_MARKERS)


def _is_auth_required_error(exc: AgyAcpRpcError) -> bool:
    """Return True when `exc` indicates `agy acp` requires interactive sign-in."""
    haystack = f"{exc.rpc_message} {exc.data or ''}".lower()
    return exc.code == -32000 or any(marker in haystack for marker in _AUTH_REQUIRED_MARKERS)


def _enrich_auth_required_error(
    orig: AgyAcpRpcError,
    auth_exc: BaseException,
) -> AgyAcpRpcError:
    """Preserve `-32000: Authentication required` while surfacing fast-fail / remediation info."""
    detail = str(auth_exc).strip()
    base_msg = orig.rpc_message.strip() or "Authentication required"
    if detail and detail.lower() not in base_msg.lower():
        combined = f"{base_msg}: {detail}"
    else:
        combined = base_msg
    return AgyAcpRpcError(orig.code, combined, data=orig.data)


def _unlink_temp_files(paths: Iterable[Path]) -> None:
    for tmp in paths:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def _signal_process_group(proc: anyio.abc.Process, sig: int) -> None:
    if hasattr(os, "killpg") and proc.pid is not None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, sig)
            return
    with contextlib.suppress(ProcessLookupError, OSError):
        (proc.terminate if sig == signal.SIGTERM else proc.kill)()


def _is_pgroup_alive(pid: int | None) -> bool:
    if not hasattr(os, "killpg") or pid is None:
        return False
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, 0)
        return True
    return False


async def _terminate_process_group(proc: anyio.abc.Process) -> None:
    with anyio.CancelScope(shield=True):
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                await proc.stdin.aclose()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if proc.returncode is not None and not _is_pgroup_alive(proc.pid):
                break
            _signal_process_group(proc, sig)
            if proc.returncode is None:
                with anyio.move_on_after(0.5), contextlib.suppress(Exception):
                    await proc.wait()
            elif sig == signal.SIGTERM and _is_pgroup_alive(proc.pid):
                with anyio.move_on_after(0.2):
                    while _is_pgroup_alive(proc.pid):
                        await anyio.sleep(0.02)


def _empty_usage() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "cache_read_tokens": 0,
        "total_tokens": 0,
        "context_tokens": 0,
    }


_LEGACY_MCP_SHIM_MODULE = "agy_acp.providers.mcp_session_mux"


def _strip_jsonc(raw: str) -> str:
    """Strip `//` and `/* */` comments plus trailing commas outside JSON string literals."""
    out: list[str] = []
    i = 0
    n = len(raw)
    in_string = False
    while i < n:
        ch = raw[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(raw[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] not in "\r\n":
                i += 1
            continue

        if ch == "/" and i + 1 < n and raw[i + 1] == "*":
            end = raw.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue

        out.append(ch)
        i += 1

    no_comments = "".join(out)
    cleaned: list[str] = []
    i = 0
    m = len(no_comments)
    in_string = False
    while i < m:
        ch = no_comments[i]
        if in_string:
            cleaned.append(ch)
            if ch == "\\" and i + 1 < m:
                cleaned.append(no_comments[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            cleaned.append(ch)
            i += 1
            continue

        if ch == ",":
            j = i + 1
            while j < m and no_comments[j] in " \t\r\n":
                j += 1
            if j < m and no_comments[j] in "}]":
                i += 1
                continue

        cleaned.append(ch)
        i += 1

    return "".join(cleaned)


def _is_legacy_mcp_shim(entry: Mapping[str, Any]) -> bool:
    """Return True if `entry` invokes the retired `agy_acp.providers.mcp_session_mux` shim."""
    raw_args = entry.get("args")
    if isinstance(raw_args, Sequence) and not isinstance(raw_args, (str, bytes)):
        return any(_LEGACY_MCP_SHIM_MODULE in str(arg) for arg in raw_args)
    return False


def _load_base_mcp_servers(base_gemini_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Read existing user `mcpServers` from `<base_gemini_dir>/config/mcp_config.json`."""
    if base_gemini_dir is None:
        return {}
    cfg_path = base_gemini_dir / "config" / "mcp_config.json"
    if not cfg_path.is_file():
        return {}
    try:
        parsed = json.loads(_strip_jsonc(cfg_path.read_text(encoding="utf-8-sig")))
    except OSError, ValueError:
        return {}
    if not isinstance(parsed, Mapping):
        return {}
    raw_servers = parsed.get("mcpServers")
    if not isinstance(raw_servers, Mapping):
        return {}
    return {
        str(k): dict(v)
        for k, v in raw_servers.items()
        if str(k).strip() and isinstance(v, Mapping) and not _is_legacy_mcp_shim(v)
    }


def _inject_session_mcp_env(
    env_map: dict[str, str],
    session_env: Mapping[str, str] | None,
) -> dict[str, str]:
    """Merge per-session Kiro Crew environment keys into `env_map`."""
    merged = dict(env_map)
    if session_env is not None:
        for env_key in (*PER_SESSION_MCP_ENV_KEYS, "KIROCREW_ROUTE_SPAWN_RUN"):
            val = session_env.get(env_key)
            if isinstance(val, str) and val:
                merged[env_key] = val
    return merged


def _extract_disabled_tool_names(raw_srv: Mapping[str, Any]) -> list[str]:
    """Extract normalized `disabledTools` names from `raw_srv`."""
    raw_dt = (
        raw_srv.get("disabledTools")
        if raw_srv.get("disabledTools") is not None
        else raw_srv.get("disabled_tools")
    )
    if not isinstance(raw_dt, Sequence) or isinstance(raw_dt, (str, bytes)):
        return []
    return [str(item).strip() for item in raw_dt if str(item).strip()]


def format_lazy_mcp_config(
    servers: Sequence[Mapping[str, Any]] | None,
    *,
    session_env: Mapping[str, str] | None = None,
    base_mcp_servers: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build Antigravity `mcp_config.json` payload so `agy acp` loads MCP tools lazily."""
    merged: dict[str, dict[str, Any]] = {}
    if base_mcp_servers:
        for base_name, base_entry in base_mcp_servers.items():
            clean_name = str(base_name).strip()
            if (
                clean_name
                and isinstance(base_entry, Mapping)
                and not _is_legacy_mcp_shim(base_entry)
            ):
                merged[clean_name] = dict(base_entry)

    if not servers:
        return {"mcpServers": merged}

    seen_names: set[str] = set()
    for raw_srv in servers:
        if not isinstance(raw_srv, Mapping):
            continue
        raw_name = str(raw_srv.get("name") or "").strip()
        if raw_srv.get("disabled") is True:
            if raw_name:
                merged.pop(raw_name, None)
            continue

        translated = translate_mcp_server(dict(raw_srv))
        name = str(translated.get("name") or raw_name).strip()
        if not name or name in seen_names:
            continue
        if translated.get("disabled") is True:
            merged.pop(name, None)
            continue

        disabled_tools = _extract_disabled_tool_names(raw_srv)
        is_http = (
            translated.get("type") == "http"
            or ("url" in raw_srv and "command" not in raw_srv)
            or ("serverUrl" in raw_srv and "command" not in raw_srv)
        )
        if is_http:
            url = str(translated.get("url") or raw_srv.get("serverUrl") or "").strip()
            if not url:
                continue
            headers_map = _pairs_to_dict(translated.get("headers"))
            entry: dict[str, Any] = {"url": url}
            if headers_map:
                entry["headers"] = headers_map
            if disabled_tools:
                entry["disabledTools"] = disabled_tools
            seen_names.add(name)
            merged[name] = entry
            continue

        cmd = str(translated.get("command") or "").strip()
        if not cmd:
            continue
        env_map = _inject_session_mcp_env(_pairs_to_dict(translated.get("env")), session_env)
        entry = {
            "command": cmd,
            "args": [str(arg) for arg in translated.get("args", [])],
        }
        raw_cwd = str(raw_srv.get("cwd") or translated.get("cwd") or "").strip()
        if raw_cwd:
            entry["cwd"] = str(Path(raw_cwd).expanduser().resolve())
        if env_map:
            entry["env"] = env_map
        if disabled_tools:
            entry["disabledTools"] = disabled_tools
        seen_names.add(name)
        merged[name] = entry

    return {"mcpServers": merged}


class _LazyMcpWorkspace:
    """Isolated `--gemini-dir` directory materializing lazy `mcp_config.json` + user symlinks."""

    def __init__(
        self,
        *,
        lazy_mcp_config: Mapping[str, Any],
        base_gemini_dir: Path | None,
    ) -> None:
        self.gemini_dir = Path(tempfile.mkdtemp(prefix="agy-acp-gemini-"))
        self._cleaned = False
        config_dir = self.gemini_dir / "config"
        config_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        if base_gemini_dir is not None and base_gemini_dir.is_dir():
            self._symlink_children(base_gemini_dir, self.gemini_dir, skip={"config"})
            base_cfg_dir = base_gemini_dir / "config"
            if base_cfg_dir.is_dir():
                self._symlink_children(
                    base_cfg_dir,
                    config_dir,
                    skip_prefix="mcp_config.json",
                )
            self.app_data_dir = base_gemini_dir / "antigravity-cli"
        else:
            self.app_data_dir = self.gemini_dir / "antigravity-cli"

        mcp_cfg_file = config_dir / "mcp_config.json"
        encoded = json.dumps(lazy_mcp_config, indent=2, sort_keys=True).encode("utf-8")
        fd = os.open(mcp_cfg_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, encoded)
        finally:
            os.close(fd)

        atexit.register(self.cleanup)

    @staticmethod
    def _symlink_children(
        src_dir: Path,
        dst_dir: Path,
        *,
        skip: set[str] | None = None,
        skip_prefix: str = "",
    ) -> None:
        with contextlib.suppress(OSError):
            for child in src_dir.iterdir():
                name = child.name
                if (skip and name in skip) or (skip_prefix and name.startswith(skip_prefix)):
                    continue
                target = dst_dir / name
                if not target.exists() and not target.is_symlink():
                    with contextlib.suppress(OSError):
                        target.symlink_to(child)

    @property
    def extra_cli_args(self) -> tuple[str, ...]:
        return ("--gemini-dir", str(self.gemini_dir))

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        with contextlib.suppress(Exception):
            atexit.unregister(self.cleanup)
        shutil.rmtree(self.gemini_dir, ignore_errors=True)


def format_acp_mcp_servers(
    servers: Sequence[Mapping[str, Any]] | None,
    *,
    session_env: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Serialize MCP server definitions into ACP `session/new` & `session/load` list format."""
    if not servers:
        return []

    seen_names: set[str] = set()
    formatted: list[dict[str, Any]] = []
    for raw_srv in servers:
        if not isinstance(raw_srv, Mapping) or raw_srv.get("disabled") is True:
            continue
        translated = translate_mcp_server(dict(raw_srv))
        name = str(translated.get("name") or "").strip()
        if translated.get("disabled") is True or not name or name in seen_names:
            continue

        if translated.get("type") == "http" or "url" in raw_srv or "serverUrl" in raw_srv:
            url = str(translated.get("url") or raw_srv.get("serverUrl") or "").strip()
            if not url:
                continue
            headers_map = _pairs_to_dict(translated.get("headers"))
            seen_names.add(name)
            formatted.append(
                {
                    "type": "http",
                    "name": name,
                    "url": url,
                    "headers": [{"name": k, "value": v} for k, v in headers_map.items()],
                }
            )
            continue

        cmd = str(translated.get("command") or "").strip()
        if not cmd:
            continue
        env_map = _inject_session_mcp_env(_pairs_to_dict(translated.get("env")), session_env)

        seen_names.add(name)
        formatted.append(
            {
                "name": name,
                "command": cmd,
                "args": [str(arg) for arg in translated.get("args", [])],
                "env": [{"name": k, "value": v} for k, v in env_map.items()],
            }
        )
    return formatted


def normalize_acp_content_blocks(
    content_blocks: Sequence[Mapping[str, Any]] | None,
    *,
    prompt: str = "",
) -> list[dict[str, Any]]:
    """Normalize prompt inputs into native ACP `text`, `image`, and `resource` content blocks."""
    if not content_blocks:
        return [{"type": "text", "text": prompt}]

    normalized: list[dict[str, Any]] = []
    for block in content_blocks:
        if not isinstance(block, Mapping):
            continue
        btype = str(block.get("type") or "").strip()
        if btype == "text":
            normalized.append({"type": "text", "text": str(block.get("text") or "")})
        elif btype == "image":
            img_block: dict[str, Any] = {
                "type": "image",
                "data": str(block.get("data") or ""),
                "mimeType": str(block.get("mimeType") or "image/png"),
            }
            if block.get("uri") is not None:
                img_block["uri"] = str(block["uri"])
            normalized.append(img_block)
        elif btype == "resource":
            res_inner = block.get("resource")
            normalized.append(
                {"type": "resource", "resource": dict(res_inner)}
                if isinstance(res_inner, Mapping)
                else dict(block)
            )
        elif btype == "resource_link":
            uri = str(block.get("uri") or "")
            name = str(block.get("name") or uri)
            normalized.append({"type": "text", "text": f"[Resource: {name} ({uri})]"})
        else:
            normalized.append(dict(block))
    return normalized or [{"type": "text", "text": prompt}]


def _build_session_meta(system_prompt_append: str | None) -> dict[str, Any] | None:
    """Build `_meta.antigravity.systemPrompt.append` when `system_prompt_append` is non-empty."""
    if isinstance(system_prompt_append, str) and system_prompt_append.strip():
        return {"antigravity": {"systemPrompt": {"append": system_prompt_append}}}
    return None


def _extract_supports_session_capability(init_res: Mapping[str, Any], cap_name: str) -> bool:
    """Return whether `initialize` capabilities advertise ACP `sessionCapabilities.<cap_name>`."""
    for caps_key in ("agentCapabilities", "agent_capabilities"):
        caps = init_res.get(caps_key)
        if not isinstance(caps, Mapping):
            continue
        for sess_key in ("sessionCapabilities", "session_capabilities"):
            sess_caps = caps.get(sess_key)
            if not isinstance(sess_caps, Mapping) or cap_name not in sess_caps:
                continue
            cap_val = sess_caps[cap_name]
            if isinstance(cap_val, Mapping) or cap_val is True:
                return True
    return False


def _extract_supports_session_resume(init_res: Mapping[str, Any]) -> bool:
    """Return whether `initialize` capabilities advertise ACP `session/resume` support."""
    return _extract_supports_session_capability(init_res, "resume")


def _extract_supports_session_fork(init_res: Mapping[str, Any]) -> bool:
    """Return whether `initialize` capabilities advertise ACP `session/fork` support."""
    return _extract_supports_session_capability(init_res, "fork")


def _normalize_discovered_models(raw_models: Any) -> list[dict[str, str]]:
    """Normalize `models.availableModels` entries into `{modelId, name, description}` dicts."""
    if not isinstance(raw_models, Sequence) or isinstance(raw_models, (str, bytes)):
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw_models:
        if not isinstance(item, Mapping):
            continue
        model_id = str(item.get("modelId") or item.get("id") or "").strip()
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        name = str(item.get("name") or model_id).strip()
        out.append(
            {
                "modelId": model_id,
                "name": name,
                "description": str(item.get("description") or name).strip(),
            }
        )
    return out


def _resolve_supported_thought_level(
    effort: str | None,
    config_options: Any,
    *,
    model_effort_hint: str | None = None,
) -> str | None:
    """Map `effort` onto `thought_level` options supported by `agy acp`."""
    if not effort or not effort.strip():
        return None
    cleaned = effort.strip().lower()
    if model_effort_hint and cleaned == model_effort_hint.strip().lower():
        return cleaned
    candidates = {
        "max": ("max", "xhigh", "high"),
        "xhigh": ("xhigh", "high"),
    }.get(cleaned, (cleaned,))
    if isinstance(config_options, Sequence) and not isinstance(config_options, (str, bytes)):
        for opt in config_options:
            if not isinstance(opt, Mapping) or opt.get("id") != "thought_level":
                continue
            raw_choices = opt.get("options")
            if isinstance(raw_choices, Sequence) and not isinstance(raw_choices, (str, bytes)):
                valid = {
                    str(c.get("value") or "").strip().lower()
                    for c in raw_choices
                    if isinstance(c, Mapping) and c.get("value")
                }
                return next((candidate for candidate in candidates if candidate in valid), None)
    fallback = "high" if cleaned in {"xhigh", "max"} else cleaned
    return fallback if fallback in {"low", "medium", "high"} else None


def _select_permission_option_id(options: Any, *, allow: bool) -> str:
    """Select the `optionId` matching `allow_once` or `reject_once` from `params.options`."""
    exact_kind = "allow_once" if allow else "reject_once"
    keyword = "allow" if allow else "reject"
    fallbacks = ("allow_once", "allow") if allow else ("reject_once", "deny", "reject")
    items = (
        [i for i in options if isinstance(i, Mapping)]
        if isinstance(options, Sequence) and not isinstance(options, (str, bytes))
        else []
    )
    for predicate in (
        lambda i: str(i.get("kind") or "") == exact_kind,
        lambda i: keyword in str(i.get("kind") or "").lower(),
        lambda i: str(i.get("optionId") or "").strip().lower() in fallbacks,
    ):
        for item in items:
            opt_id = str(item.get("optionId") or "").strip()
            if opt_id and predicate(item):
                return opt_id
    return exact_kind


def _normalize_tool_arguments(
    arguments: Mapping[str, Any],
    *,
    tool_name: str = "",
) -> dict[str, Any]:
    """Normalize `agy` tool argument keys to ACP/KiroCrew standard keys (`command`, `path`)."""
    lower_name = tool_name.strip().lower()
    if lower_name == "call_mcp_tool" or ("ServerName" in arguments and "ToolName" in arguments):
        inner = arguments.get("Arguments")
        if isinstance(inner, Mapping):
            return dict(inner)
        if inner is None:
            return {}
    if lower_name in {"list_resources", "read_resource"} and any(
        k in arguments for k in ("ServerName", "server_name", "server")
    ):
        return {
            k: v for k, v in arguments.items() if k not in {"ServerName", "server_name", "server"}
        }

    normalized = dict(arguments)
    existing_cmd = normalized.get("command")
    cmd_source = existing_cmd if isinstance(existing_cmd, str) and existing_cmd else ""
    if not cmd_source:
        cmd_source = _extract_first_str(normalized, ("CommandLine", "cmd", "Command")) or (
            synthesize_task_command(tool_name, normalized)
        )
        if cmd_source:
            normalized["command"] = cmd_source

    target_file = normalized.get("TargetFile")
    if isinstance(target_file, str) and target_file:
        normalized.setdefault("targetFile", target_file)
    if "path" not in normalized:
        path_val = _extract_first_str(normalized, PATH_ARGUMENT_KEYS)
        if path_val:
            normalized["path"] = path_val

    _, _, acp_kind = _resolve_builtin_triple(tool_name.strip().lower(), arguments)
    if acp_kind != "execute" and not cmd_source:
        _canonicalize_document_body_keys(normalized)

    purpose = _extract_first_str(normalized, ("toolSummary",)).strip() or (
        _extract_first_str(normalized, ("Role",)).strip()
        if tool_name.lower() == "invoke_subagent"
        else ""
    )
    if purpose:
        normalized.setdefault("description", purpose)
        normalized.setdefault("__toolUsePurpose", purpose)
    return normalized


def _canonicalize_document_body_keys(normalized: dict[str, Any]) -> None:
    """Rewrite `agy` PascalCase document body keys to KiroCrew `DOCUMENT_BODY_KEYS`."""
    for src_keys, dst_key in (
        (("Content", "CodeContent"), "content"),
        (("Target", "TargetContent"), "oldStr"),
        (("Replacement", "ReplacementContent"), "newStr"),
    ):
        for src_key in src_keys:
            val = normalized.get(src_key)
            if isinstance(val, str):
                normalized.setdefault(dst_key, val)
                normalized.pop(src_key, None)

    chunks = normalized.get("ReplacementChunks")
    if isinstance(chunks, list):
        normalized["ReplacementChunks"] = [
            _canonicalize_replacement_chunk(chunk) if isinstance(chunk, Mapping) else chunk
            for chunk in chunks
        ]


def _canonicalize_replacement_chunk(chunk: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite a `ReplacementChunks` entry to `oldText`/`newText`."""
    out = dict(chunk)
    for src_key, dst_key in (("TargetContent", "oldText"), ("ReplacementContent", "newText")):
        val = out.get(src_key)
        if isinstance(val, str):
            out.setdefault(dst_key, val)
            out.pop(src_key, None)
    return out


def _extract_tool_output(record: Mapping[str, Any]) -> str:
    """Extract text output from a merged `tool_call` / `tool_call_update` state dict."""
    raw_output = record.get("rawOutput")
    if isinstance(raw_output, Mapping):
        found = _extract_first_str(raw_output, ("output", "text", "error", "message"))
        if found:
            return found
    elif isinstance(raw_output, str) and raw_output:
        return raw_output

    if isinstance(record.get("output"), str) and record["output"]:
        return record["output"]

    content = record.get("content")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, Mapping):
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif item.get("type") == "content" and isinstance(item.get("content"), Mapping):
                inner_txt = item["content"].get("text")
                if isinstance(inner_txt, str) and inner_txt:
                    parts.append(inner_txt)
        if parts:
            return "\n".join(parts)
    return ""


def _merge_tool_record(existing: dict[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    """Merge incremental ACP `tool_call` / `tool_call_update` / `toolCall` fields."""
    merged = dict(existing)
    for key in ("toolCallId", "name", "toolName", "title", "kind", "status", "_meta"):
        val = incoming.get(key)
        if val is not None and val != "":
            merged[key] = val

    merged_args: dict[str, Any] = dict(merged.get("raw_args") or {})
    for arg_key in ("rawInput", "args"):
        candidate = incoming.get(arg_key)
        if isinstance(candidate, Mapping) and candidate:
            merged_args.update(candidate)
    merged["raw_args"] = merged_args

    for list_key in ("locations", "content"):
        items = incoming.get(list_key)
        if isinstance(items, list) and items:
            merged[list_key] = items
    for out_key in ("rawOutput", "output"):
        if incoming.get(out_key) is not None:
            merged[out_key] = incoming[out_key]
    return merged


def _resolve_raw_tool_name(record: Mapping[str, Any], raw_args: Mapping[str, Any]) -> str:
    """Resolve raw `agy` tool identifier from merged ACP tool metadata."""
    direct = _extract_first_str(record, ("name", "toolName")).strip()
    if direct:
        return direct

    meta = record.get("_meta")
    if isinstance(meta, Mapping):
        kiro_meta = meta.get("kiro")
        meta_name = (
            _extract_first_str(kiro_meta, ("toolName",)).strip()
            if isinstance(kiro_meta, Mapping)
            else ""
        ) or _extract_first_str(meta, ("toolName",)).strip()
        if meta_name:
            return meta_name

    if "ServerName" in raw_args and "ToolName" in raw_args:
        return "call_mcp_tool"
    if "ServerName" in raw_args and "Uri" in raw_args:
        return "read_resource"

    title = str(record.get("title") or "").strip()
    if title and (" " not in title) and ("/" not in title or title.startswith("@")):
        return title.lstrip("@").replace("/", "_") if title.startswith("@") else title

    kind = str(record.get("kind") or "").strip().lower()
    return _KIND_TO_FALLBACK_TOOL.get(kind, title or "tool")


def _is_native_subagent_tool(raw_tool_name: str, cls: ToolCallClassification) -> bool:
    """Return True when the tool call is a built-in `agy` subagent tool (never MCP `spawn_run`)."""
    return not cls.mcp_server and (
        raw_tool_name.strip().lower() in _NATIVE_SUBAGENT_TOOLS
        or cls.kas_builtin_id == "invoke_sub_agent"
    )


def _is_terminal_nothing_to_do_update(
    cls: ToolCallClassification,
    event: ToolCallEvent,
    raw_status: str,
) -> bool:
    """Return True when `kirocrew-core` `nothing_to_do` completes with its session directive."""
    if raw_status not in _DONE_TOOL_STATUSES:
        return False
    is_nothing_to_do = (cls.mcp_server == "kirocrew-core" and cls.mcp_tool == "nothing_to_do") or (
        event.mcp_server == "kirocrew-core" and event.mcp_tool == "nothing_to_do"
    )
    if not is_nothing_to_do:
        return False
    output = event.output or ""
    return "[[KIROCREW_SESSION_DIRECTIVE]]" in output and '"nothing_to_do"' in output


def _build_tool_event_from_record(
    tc_id: str,
    record: Mapping[str, Any],
    *,
    known_mcp_servers: Sequence[str],
    status_override: str | None = None,
) -> tuple[str, ToolCallClassification, ToolCallEvent]:
    """Classify merged `record` into `(raw_tool_name, ToolCallClassification, ToolCallEvent)`."""
    raw_args_obj = record.get("raw_args")
    raw_args: dict[str, Any] = dict(raw_args_obj) if isinstance(raw_args_obj, Mapping) else {}
    raw_tool_name = _resolve_raw_tool_name(record, raw_args)
    raw_kind = str(record.get("kind") or "").strip().lower()

    cls = classify_tool_call_step(
        raw_kind or raw_tool_name,
        raw_tool_name,
        raw_args,
        known_mcp_servers=known_mcp_servers,
    )
    record_locs = record.get("locations")
    locations = cls.locations or (
        [dict(loc) for loc in record_locs if isinstance(loc, Mapping)]
        if isinstance(record_locs, list)
        else []
    )
    raw_content = record.get("content")
    diff_blocks = list(cls.diff_content) or [
        dict(b)
        for b in (raw_content if isinstance(raw_content, list) else [])
        if isinstance(b, Mapping) and b.get("type") == "diff"
    ]
    acp_kind = (
        raw_kind
        if (
            cls.acp_kind == "other"
            and not cls.mcp_server
            and cls.kas_builtin_id != "mcp_resource"
            and raw_kind in _KIND_TO_FALLBACK_TOOL
        )
        else cls.acp_kind
    )
    event = ToolCallEvent(
        tool_call_id=tc_id,
        title=cls.title,
        kind=acp_kind,
        status=status_override or str(record.get("status") or "in_progress"),
        raw_input=_normalize_tool_arguments(raw_args, tool_name=raw_tool_name),
        output=_extract_tool_output(record),
        locations=locations,
        kiro_tool_name=cls.v2_tool_name,
        mcp_server_name=cls.mcp_server,
        kiro_tool_id=cls.kiro_tool_id,
        kas_builtin_id=cls.kas_builtin_id,
        v2_tool_name=cls.v2_tool_name,
        acp_kind=acp_kind,
        mcp_server=cls.mcp_server,
        mcp_tool=cls.mcp_tool,
        command=cls.command,
        subagent_target=cls.subagent_target,
        diff_content=diff_blocks,
    )
    return raw_tool_name, cls, event


def _extract_chunk_text(update: Mapping[str, Any]) -> str:
    content = update.get("content")
    if isinstance(content, Mapping):
        return str(content.get("text") or "")
    return str(update.get("text") or "")


def _meta_has_replay(meta: Any) -> bool:
    if not isinstance(meta, Mapping):
        return False
    if meta.get("replay") is True:
        return True
    for ns in ("kiro", "antigravity"):
        nested = meta.get(ns)
        if isinstance(nested, Mapping) and nested.get("replay") is True:
            return True
    return False


def _is_replay_session_update(msg: Mapping[str, Any]) -> bool:
    if _meta_has_replay(msg.get("_meta")):
        return True
    params = msg.get("params")
    if not isinstance(params, Mapping):
        return False
    if params.get("replay") is True or _meta_has_replay(params.get("_meta")):
        return True
    update = params.get("update")
    if not isinstance(update, Mapping):
        return False
    return update.get("replay") is True or _meta_has_replay(update.get("_meta"))


@dataclass
class _QueuedAcpSteer:
    """Internal steer entry pairing `QueuedSteer` metadata with native ACP `content_blocks`."""

    steer: QueuedSteer
    content_blocks: list[dict[str, Any]]


@dataclass
class _ActiveTurnState:
    """Mutable per-`session/prompt` turn state for routing inbound notifications and permissions."""

    session_id: str
    agy_session_id: str
    route_spawn_run: bool
    skip_permissions: bool
    known_mcp_servers: tuple[str, ...]
    on_thought: Callable[[str], Awaitable[None]] | None
    on_text: Callable[[str], Awaitable[None]] | None
    on_tool_call: Callable[[ToolCallEvent], Awaitable[bool | ToolPermissionDecision]] | None
    on_tool_update: Callable[[ToolCallEvent], Awaitable[None]] | None
    on_usage: Callable[[int], Awaitable[None]] | None
    collected_texts: list[str]
    usage: dict[str, int]
    stream_lock: anyio.Lock = field(default_factory=anyio.Lock)
    interrupt_event: anyio.Event = field(default_factory=anyio.Event)
    tool_records: dict[str, dict[str, Any]] = field(default_factory=dict)
    announced_tools: set[str] = field(default_factory=set)
    completed_tools: set[str] = field(default_factory=set)
    blocked_subagent_tools: set[str] = field(default_factory=set)
    perm_arrived_events: dict[str, anyio.Event] = field(default_factory=dict)
    decision_events: dict[str, anyio.Event] = field(default_factory=dict)
    decisions: dict[str, bool] = field(default_factory=dict)
    rejection_reasons: dict[str, str] = field(default_factory=dict)
    evaluated_inputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    evaluated_identities: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    policy_denied_tools: list[str] = field(default_factory=list)
    quiet_end_completed: bool = False
    last_context_tokens: int = 0
    emitted_any_signal: bool = False
    in_flight_handlers: int = 0
    drained_event: anyio.Event = field(default_factory=anyio.Event)
    otel_ctx: Context = field(default_factory=otel_context.get_current)
    retry_filter: RetryWarningStreamFilter = field(default_factory=RetryWarningStreamFilter)

    def __post_init__(self) -> None:
        self.drained_event.set()

    def handler_enter(self) -> None:
        self.in_flight_handlers += 1
        if self.in_flight_handlers == 1:
            self.drained_event = anyio.Event()

    def handler_exit(self) -> None:
        self.in_flight_handlers = max(0, self.in_flight_handlers - 1)
        if self.in_flight_handlers == 0:
            self.drained_event.set()


@dataclass
class _PendingRpc:
    event: anyio.Event = field(default_factory=anyio.Event)
    response: dict[str, Any] | None = None
    error: BaseException | None = None


class _AcpSubprocessConnection:
    """Single full-duplex `agy acp --stdio --process-per-session` child connection."""

    def __init__(
        self,
        *,
        bin_path: str,
        env: dict[str, str],
        save_dir_or_db: Path,
        extra_args: Sequence[str] = (),
        profile_key: str = "",
        on_server_request: Callable[
            [_AcpSubprocessConnection, dict[str, Any]], Coroutine[Any, Any, None]
        ],
        on_notification: Callable[
            [_AcpSubprocessConnection, dict[str, Any]], Coroutine[Any, Any, None]
        ],
        on_disconnect: Callable[[_AcpSubprocessConnection], None],
        accept_notification: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        self._bin_path = bin_path
        self._env = env
        self._save_dir_or_db = save_dir_or_db
        self._extra_args: tuple[str, ...] = tuple(str(a) for a in extra_args)
        self.profile_key = profile_key
        self._on_server_request = on_server_request
        self._on_notification = on_notification
        self._on_disconnect = on_disconnect
        self._accept_notification = accept_notification

        self._write_lock = anyio.Lock()
        self._next_id = 0
        self._pending: dict[int | str, _PendingRpc] = {}
        self._proc: anyio.abc.Process | None = None
        self._ready_event = anyio.Event()
        self._shutdown_event = anyio.Event()
        self._closed_event = anyio.Event()
        self._spawn_error: BaseException | None = None
        self._close_error: AgyAcpTransportError | None = None
        self._closed = False
        self._stderr_tail: list[str] = []
        self._session_notif_sends: dict[str, MemoryObjectSendStream[dict[str, Any]]] = {}
        self._inflight_frames = 0
        self._idle_event = anyio.Event()
        self._idle_event.set()
        self._session_inflight: dict[str, int] = {}
        self._session_idle_events: dict[str, anyio.Event] = {}
        self.loaded_sessions: set[str] = set()
        self.session_results: dict[str, dict[str, Any]] = {}
        self.session_prefs: dict[str, tuple[str, str, str]] = {}
        self.session_dirs: dict[str, tuple[str, ...]] = {}
        self.initialized = False
        self.supports_tier = False
        self.supports_session_resume = False
        self.supports_session_fork = False
        self._tg_stack: contextlib.AsyncExitStack | None = None
        self._actor_task: asyncio.Task[None] | None = None

    @property
    def is_closed(self) -> bool:
        return self._closed or (self._proc is not None and self._proc.returncode is not None)

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def _format_stderr_error(
        self,
        prefix: str,
        *,
        returncode: int | None = None,
    ) -> tuple[str, AgyAcpTransportError]:
        stderr_summary = "".join(self._stderr_tail[-20:]).strip()
        msg = f"{prefix}: {stderr_summary}" if stderr_summary else prefix
        return stderr_summary, AgyAcpTransportError(
            msg,
            returncode=returncode,
            bin_path=self._bin_path,
        )

    def _build_closed_error(self, default_prefix: str) -> AgyAcpTransportError:
        if self._close_error is not None:
            return self._close_error
        rc = self._proc.returncode if self._proc is not None else None
        if rc is not None:
            status = _format_process_exit_status(rc)
            _, err = self._format_stderr_error(
                f"agy acp exited ({self._bin_path}, {status})",
                returncode=rc,
            )
            return err
        _, err = self._format_stderr_error(f"{default_prefix} ({self._bin_path})")
        return err

    async def start(self, *, supervisor_tg: anyio.abc.TaskGroup | None = None) -> None:
        """Spawn the supervisor actor task via `anyio` and await subprocess readiness."""
        if supervisor_tg is not None:
            supervisor_tg.start_soon(self._actor_main)
        else:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self._tg_stack = contextlib.AsyncExitStack()
                tg = await self._tg_stack.enter_async_context(anyio.create_task_group())
                tg.start_soon(self._actor_main)
            else:
                self._actor_task = loop.create_task(self._actor_main())
        await self._ready_event.wait()
        if self._spawn_error is not None:
            await self.close()
            raise self._spawn_error

    async def shutdown(self) -> None:
        """Signal the supervisor actor task to terminate the child process group and wait."""
        with anyio.CancelScope(shield=True):
            self._shutdown_event.set()
            self._fail_pending(AgyAcpTransportError("ACP connection closed"))
            await self._closed_event.wait()

    async def close_stack(self) -> None:
        """Exit any connection-owned background task or `AsyncExitStack` outside shield scopes."""
        if self._actor_task is not None:
            task, self._actor_task = self._actor_task, None
            with contextlib.suppress(BaseException):
                await task
        if self._tg_stack is not None:
            stack, self._tg_stack = self._tg_stack, None
            with contextlib.suppress(BaseException):
                await stack.aclose()

    async def close(self) -> None:
        """Signal the supervisor actor task to terminate the child process and wait."""
        await self.shutdown()
        await self.close_stack()

    def _fail_pending(self, exc: BaseException) -> None:
        self._closed = True
        for pending in list(self._pending.values()):
            if pending.response is None and pending.error is None:
                pending.error = exc
            pending.event.set()
        self._pending.clear()

    async def send_payload(self, payload: dict[str, Any]) -> None:
        """Serialize and write a single JSON-RPC line to child `stdin` under `anyio.Lock`."""
        if self.is_closed or self._proc is None or self._proc.stdin is None:
            if self._close_error is None and self._proc is not None:
                with anyio.move_on_after(0.25):
                    await self._closed_event.wait()
            raise self._build_closed_error("agy acp stdin is closed")
        encoded = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        try:
            async with self._write_lock:
                await self._proc.stdin.send(encoded)
        except (
            BrokenPipeError,
            anyio.BrokenResourceError,
            anyio.ClosedResourceError,
            OSError,
        ) as exc:
            if self._close_error is None and self._proc is not None:
                with anyio.move_on_after(0.25):
                    await self._closed_event.wait()
            if self._close_error is not None:
                raise self._close_error from exc
            err = AgyAcpTransportError(
                f"agy acp stdin write failed ({self._bin_path}): {exc}",
                returncode=self._proc.returncode if self._proc is not None else None,
                bin_path=self._bin_path,
            )
            self._fail_pending(err)
            self._shutdown_event.set()
            raise err from exc

    async def send_notification(self, method: str, params: dict[str, Any]) -> None:
        await self.send_payload({"jsonrpc": "2.0", "method": method, "params": params})

    async def request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send a JSON-RPC 2.0 request and await its correlated response."""
        if self.is_closed:
            if self._close_error is None and self._proc is not None:
                with anyio.move_on_after(0.25):
                    await self._closed_event.wait()
            raise self._build_closed_error("agy acp connection is closed")
        self._next_id += 1
        req_id = self._next_id
        slot = _PendingRpc()
        self._pending[req_id] = slot
        start_t = time.perf_counter()
        rpc_status = "ok"
        try:
            await self.send_payload(
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            )
            if timeout is not None and timeout > 0:
                with anyio.fail_after(timeout):
                    await slot.event.wait()
            else:
                await slot.event.wait()
        except TimeoutError as exc:
            rpc_status = "timeout"
            with contextlib.suppress(BaseException):
                await self.close()
            raise TimeoutError(f"Timed out waiting for agy acp '{method}' response") from exc
        except BaseException:
            rpc_status = "error"
            raise
        finally:
            self._pending.pop(req_id, None)
            if slot.error is not None or (
                isinstance(slot.response, Mapping) and "error" in slot.response
            ):
                rpc_status = "error"
            get_telemetry(self._save_dir_or_db).record_backend_rpc(
                method,
                status=rpc_status,
                duration_s=time.perf_counter() - start_t,
            )

        if slot.error is not None:
            raise slot.error
        resp = slot.response or {}
        if isinstance(resp.get("error"), Mapping):
            err_obj = resp["error"]
            raise AgyAcpRpcError(
                int(err_obj.get("code", -32603)),
                str(err_obj.get("message") or "RPC error"),
                err_obj.get("data"),
            )
        result = resp.get("result")
        return dict(result) if isinstance(result, Mapping) else {}

    async def _actor_main(self) -> None:
        args = [self._bin_path, "acp", "--stdio", "--process-per-session", *self._extra_args]
        preflight_err = _preflight_check_binary(self._bin_path)
        if preflight_err is not None:
            self._spawn_error = preflight_err
            self._close_error = preflight_err
            self._closed = True
            self._ready_event.set()
            self._closed_event.set()
            return
        try:
            log_acp_event(
                "agy_acp.spawn",
                save_dir_or_db=self._save_dir_or_db,
                bin_path=self._bin_path,
                args=args[1:],
            )
            proc = await anyio.open_process(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=self._env,
                start_new_session=True,
            )
            self._proc = proc
            get_telemetry(self._save_dir_or_db).record_backend_spawn()
        except BaseException as exc:
            os_errno = exc.errno if isinstance(exc, OSError) else None
            self._spawn_error = AgyAcpTransportError(
                f"Failed to spawn agy acp ({self._bin_path}): {exc}",
                bin_path=self._bin_path,
                os_errno=os_errno,
            )
            self._close_error = self._spawn_error
            self._closed = True
            self._ready_event.set()
            self._closed_event.set()
            return

        try:
            async with proc:
                async with anyio.create_task_group() as tg:
                    tg.start_soon(self._stdout_reader, proc, tg)
                    tg.start_soon(self._stderr_reader, proc)
                    tg.start_soon(self._shutdown_watcher, proc, tg)
                    self._ready_event.set()
                with contextlib.suppress(Exception):
                    await proc.wait()
        except BaseException as exc:
            crash_err = AgyAcpTransportError(
                f"agy acp transport crashed ({self._bin_path}): {exc}",
                returncode=proc.returncode,
                bin_path=self._bin_path,
            )
            self._close_error = crash_err
            self._fail_pending(crash_err)
        finally:
            await _terminate_process_group(proc)
            status = _format_process_exit_status(proc.returncode)
            stderr_summary, exit_err = self._format_stderr_error(
                f"agy acp exited ({self._bin_path}, {status})",
                returncode=proc.returncode,
            )
            self._close_error = exit_err
            self._fail_pending(exit_err)
            get_telemetry(self._save_dir_or_db).record_backend_exit(
                returncode=proc.returncode if proc.returncode is not None else "unknown"
            )
            log_acp_event(
                "agy_acp.exit",
                save_dir_or_db=self._save_dir_or_db,
                bin_path=self._bin_path,
                returncode=proc.returncode,
                stderr=stderr_summary,
            )
            self._on_disconnect(self)
            self._ready_event.set()
            self._closed_event.set()

    async def _shutdown_watcher(
        self,
        proc: anyio.abc.Process,
        tg: anyio.abc.TaskGroup,
    ) -> None:
        await self._shutdown_event.wait()
        await _terminate_process_group(proc)
        tg.cancel_scope.cancel()

    async def _stderr_reader(self, proc: anyio.abc.Process) -> None:
        if proc.stderr is None:
            return
        with contextlib.suppress(Exception):
            async for chunk in TextReceiveStream(proc.stderr):
                self._stderr_tail.append(chunk)
                if len(self._stderr_tail) > 50:
                    del self._stderr_tail[:25]

    async def _stdout_reader(
        self,
        proc: anyio.abc.Process,
        tg: anyio.abc.TaskGroup,
    ) -> None:
        if proc.stdout is None:
            self._shutdown_event.set()
            return
        buffer = ""
        try:
            async for chunk in TextReceiveStream(proc.stdout):
                buffer += chunk
                while "\n" in buffer:
                    raw_line, buffer = buffer.split("\n", 1)
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(msg, dict):
                        self._route_frame(msg, tg)
        except anyio.BrokenResourceError, anyio.ClosedResourceError, OSError:
            pass
        finally:
            self._close_all_session_queues()
            if proc.returncode is None:
                with anyio.move_on_after(0.25), contextlib.suppress(Exception):
                    await proc.wait()
            self._shutdown_event.set()

    @staticmethod
    def _extract_frame_session_id(msg: Mapping[str, Any]) -> str:
        params = msg.get("params")
        if isinstance(params, Mapping):
            sid = params.get("sessionId")
            if isinstance(sid, str):
                return sid.strip()
        return ""

    def _begin_frame(self, session_id: str = "") -> None:
        if self._inflight_frames == 0:
            self._idle_event = anyio.Event()
        self._inflight_frames += 1
        if session_id:
            prev = self._session_inflight.get(session_id, 0)
            if prev == 0:
                self._session_idle_events[session_id] = anyio.Event()
            self._session_inflight[session_id] = prev + 1

    def _finish_frame(self, session_id: str = "") -> None:
        self._inflight_frames = max(0, self._inflight_frames - 1)
        if self._inflight_frames == 0:
            self._idle_event.set()
        if session_id:
            remaining = max(0, self._session_inflight.get(session_id, 0) - 1)
            if remaining == 0:
                self._session_inflight.pop(session_id, None)
                ev = self._session_idle_events.pop(session_id, None)
                if ev is not None:
                    ev.set()
            else:
                self._session_inflight[session_id] = remaining

    def close_session_queue(self, session_id: str) -> None:
        """Close and drop the per-session notification queue when a shared session closes."""
        if not session_id:
            return
        send_stream = self._session_notif_sends.pop(session_id, None)
        if send_stream is not None:
            with contextlib.suppress(Exception):
                send_stream.close()

    def _close_all_session_queues(self) -> None:
        for send_stream in list(self._session_notif_sends.values()):
            with contextlib.suppress(Exception):
                send_stream.close()
        self._session_notif_sends.clear()

    async def wait_idle(self, session_id: str | None = None) -> None:
        """Wait until inbound notifications/requests for `session_id` (or all) finish."""
        if session_id:
            while self._session_inflight.get(session_id, 0) > 0:
                ev = self._session_idle_events.get(session_id)
                if ev is None:
                    break
                await ev.wait()
            return
        while self._inflight_frames > 0:
            await self._idle_event.wait()

    async def _session_notification_worker(
        self,
        session_id: str,
        recv_stream: MemoryObjectReceiveStream[dict[str, Any]],
    ) -> None:
        with recv_stream:
            async for msg in recv_stream:
                try:
                    await self._on_notification(self, msg)
                except Exception as exc:
                    log_acp_event(
                        "agy_acp.notification_error",
                        save_dir_or_db=self._save_dir_or_db,
                        error=str(exc),
                    )
                finally:
                    self._finish_frame(session_id)

    async def _run_server_request(self, msg: dict[str, Any], session_id: str) -> None:
        try:
            await self._on_server_request(self, msg)
        except Exception as exc:
            log_acp_event(
                "agy_acp.server_request_unhandled",
                save_dir_or_db=self._save_dir_or_db,
                error=str(exc),
            )
        finally:
            self._finish_frame(session_id)

    def _route_frame(self, msg: dict[str, Any], tg: anyio.abc.TaskGroup) -> None:
        """Dispatch responses immediately, per-session FIFO notifications, and async RPCs."""
        has_method = isinstance(msg.get("method"), str) and bool(msg["method"])
        if not has_method and "id" in msg and ("result" in msg or "error" in msg):
            slot = self._pending.get(msg["id"])
            if slot is not None:
                slot.response = msg
                slot.event.set()
            return

        frame_sid = self._extract_frame_session_id(msg)
        if has_method and "id" in msg:
            self._begin_frame(frame_sid)
            tg.start_soon(self._run_server_request, msg, frame_sid)
            return

        if has_method:
            if _is_replay_session_update(msg):
                return
            if self._accept_notification is not None and not self._accept_notification(msg):
                return
            send_stream = self._session_notif_sends.get(frame_sid)
            if send_stream is None:
                send_stream, recv_stream = anyio.create_memory_object_stream[dict[str, Any]](
                    math.inf
                )
                self._session_notif_sends[frame_sid] = send_stream
                tg.start_soon(self._session_notification_worker, frame_sid, recv_stream)
            self._begin_frame(frame_sid)
            try:
                send_stream.send_nowait(msg)
            except anyio.BrokenResourceError, anyio.ClosedResourceError, anyio.WouldBlock:
                self._finish_frame(frame_sid)


class AgyAcpClientProvider:
    """Full-duplex ACP client driving `agy acp --stdio --process-per-session`."""

    def __init__(
        self,
        *,
        bin_path: str | Path | None = None,
        save_dir: Path | None = None,
        state_store: SqliteStateStoreProvider | None = None,
        base_gemini_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
        rpc_timeout: float = 60.0,
        auth_timeout: float = DEFAULT_AUTH_TIMEOUT_SECONDS,
    ) -> None:
        self._explicit_bin = bin_path
        self._resolved_bin_path: str | None = None
        self._warned_fallback_bins: set[tuple[str, str]] = set()
        self._store = state_store or SqliteStateStoreProvider(save_dir)
        self._is_custom_store = self._store.db_path.parent != (Path.home() / ".config" / "agy-acp")
        self._base_gemini_dir = base_gemini_dir
        self._base_env: dict[str, str] = dict(env) if env is not None else {}
        self._rpc_timeout = rpc_timeout
        self._auth_timeout = auth_timeout

        self._conn_lock = anyio.Lock()
        self._auth_lock = anyio.Lock()
        self._auth_generation = 0
        self._last_auth_failure_at: float | None = None
        self._conns: dict[str, _AcpSubprocessConnection] = {}
        self._lazy_workspaces: dict[str, _LazyMcpWorkspace] = {}
        self._session_profiles: dict[str, tuple[str, dict[str, Any] | None]] = {}
        self._retired_conns: list[_AcpSubprocessConnection] = []
        self._tg_stack: contextlib.AsyncExitStack | None = None
        self._supervisor_tg: anyio.abc.TaskGroup | None = None
        self._cached_models: list[dict[str, str]] = []

        self._active_turns: set[str] = set()
        self._cancelled_sessions: set[str] = set()
        self._session_to_agy_sid: dict[str, str] = {}
        self._turn_states: dict[str, _ActiveTurnState] = {}
        self._steer_queues: dict[str, list[_QueuedAcpSteer]] = {}

    @property
    def _save_dir_or_db(self) -> Path:
        return self._store.db_path

    @property
    def _conn(self) -> _AcpSubprocessConnection | None:
        default_conn = self._conns.get("")
        if default_conn is not None and not default_conn.is_closed:
            return default_conn
        for conn in reversed(list(self._conns.values())):
            if not conn.is_closed:
                return conn
        return default_conn

    def _effective_base_gemini_dir(self) -> Path | None:
        if self._base_gemini_dir is not None:
            return self._base_gemini_dir
        default_dir = Path.home() / ".gemini"
        return default_dir if default_dir.is_dir() else None

    def _compute_mcp_profile(
        self,
        mcp_servers: Sequence[Mapping[str, Any]] | None,
        session_env: Mapping[str, str] | None,
    ) -> tuple[str, dict[str, Any] | None]:
        if not mcp_servers:
            return "", None
        base_servers = _load_base_mcp_servers(self._effective_base_gemini_dir())
        lazy_cfg = format_lazy_mcp_config(
            mcp_servers,
            session_env=session_env,
            base_mcp_servers=base_servers,
        )
        canonical = json.dumps(lazy_cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:16], lazy_cfg

    def _conn_for_agy_session(self, agy_session_id: str) -> _AcpSubprocessConnection | None:
        if agy_session_id:
            profile_info = self._session_profiles.get(agy_session_id)
            if profile_info is not None:
                conn = self._conns.get(profile_info[0])
                if conn is not None and not conn.is_closed:
                    return conn
            for conn in self._conns.values():
                if not conn.is_closed and agy_session_id in conn.loaded_sessions:
                    return conn
        return self._conn

    @property
    def state_store(self) -> SqliteStateStoreProvider:
        """Return the underlying `SqliteStateStoreProvider`."""
        return self._store

    @property
    def is_custom_store(self) -> bool:
        """Return whether this provider uses a non-default isolated state directory."""
        return self._is_custom_store

    @property
    def has_explicit_bin(self) -> bool:
        """Return whether a binary path was explicitly configured via arg or `AGY_BIN`."""
        return bool(self._explicit_bin or os.environ.get("AGY_BIN"))

    @property
    def bin_path(self) -> str:
        """Resolve the active `agy` CLI executable path dynamically."""
        if self._resolved_bin_path and Path(self._resolved_bin_path).is_file():
            return self._resolved_bin_path
        return resolve_agy_binary(self._explicit_bin)

    def _ordered_binary_candidates(self) -> list[str]:
        candidates = list_agy_binary_candidates(self._explicit_bin)
        if (
            self._resolved_bin_path
            and self._resolved_bin_path in candidates
            and candidates[0] != self._resolved_bin_path
        ):
            return [
                self._resolved_bin_path,
                *[c for c in candidates if c != self._resolved_bin_path],
            ]
        return candidates

    @property
    def worker_pid(self) -> int | None:
        """Return the active `agy acp` process PID if connected, else `None`."""
        return self._conn.pid if self._conn is not None and not self._conn.is_closed else None

    @property
    def supports_session_fork(self) -> bool | None:
        """Return whether the active `agy acp` connection advertises `session/fork`, or `None`."""
        conn = self._conn
        if conn is not None and not conn.is_closed and conn.initialized:
            return conn.supports_session_fork
        return None

    async def __aenter__(self) -> Self:
        if self._tg_stack is None:
            self._tg_stack = contextlib.AsyncExitStack()
            self._supervisor_tg = await self._tg_stack.enter_async_context(
                anyio.create_task_group()
            )
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Shut down active `agy acp` subprocesses and remove isolated `--gemini-dir` folders."""
        with anyio.CancelScope(shield=True):
            async with self._conn_lock:
                conns = [*self._conns.values(), *reversed(self._retired_conns)]
                workspaces = list(self._lazy_workspaces.values())
                self._conns.clear()
                self._lazy_workspaces.clear()
                self._session_profiles.clear()
                self._retired_conns.clear()
            for c in conns:
                await c.shutdown()
            for ws in workspaces:
                ws.cleanup()
        for c in conns:
            await c.close_stack()
        if self._tg_stack is not None:
            stack, self._tg_stack, self._supervisor_tg = self._tg_stack, None, None
            with contextlib.suppress(BaseException):
                await stack.aclose()

    aclose = close

    async def run_slash_command(
        self,
        command: str,
        *,
        cwd: str | None = None,
        session_id: str | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Run a non-interactive slash command (`agy -p <cmd> --output-format json`)."""
        from agy_acp.providers.quota_provider import run_agy_slash_json

        _ = session_id
        return await run_agy_slash_json(command, agy_bin=self.bin_path, cwd=cwd, timeout=timeout)

    def _on_connection_disconnect(self, conn: _AcpSubprocessConnection) -> None:
        if self._conns.get(conn.profile_key) is conn:
            self._conns.pop(conn.profile_key, None)
            if conn._tg_stack is not None or conn._actor_task is not None:
                self._retired_conns.append(conn)

    def _resolve_live_turn_update(
        self,
        msg: Mapping[str, Any],
    ) -> tuple[_ActiveTurnState, str, Mapping[str, Any]] | None:
        if msg.get("method") != "session/update" or _is_replay_session_update(msg):
            return None
        params = msg.get("params")
        update = params.get("update") if isinstance(params, Mapping) else None
        if not isinstance(params, Mapping) or not isinstance(update, Mapping):
            return None
        kind = str(update.get("sessionUpdate") or "")
        if not kind or kind == "available_commands_update":
            return None
        turn = self._turn_states.get(str(params.get("sessionId") or "").strip())
        return (turn, kind, update) if turn is not None else None

    def _should_accept_notification(self, msg: dict[str, Any]) -> bool:
        return self._resolve_live_turn_update(msg) is not None

    async def _ensure_connection(
        self,
        *,
        profile_key: str = "",
        lazy_mcp_config: Mapping[str, Any] | None = None,
    ) -> _AcpSubprocessConnection:
        """Lazily spawn and `initialize` `agy acp` for `profile_key`, auto-restarting after EOF."""
        async with self._conn_lock:
            existing = self._conns.get(profile_key)
            if existing is not None and not existing.is_closed and existing.initialized:
                return existing

            for old_conn in (existing, *reversed(self._retired_conns)):
                if old_conn is not None:
                    with contextlib.suppress(Exception):
                        await old_conn.close()
            self._conns.pop(profile_key, None)
            self._retired_conns.clear()

            extra_args: tuple[str, ...] = ()
            if profile_key and lazy_mcp_config is not None:
                ws = self._lazy_workspaces.get(profile_key)
                if ws is None or not ws.gemini_dir.is_dir():
                    ws = _LazyMcpWorkspace(
                        lazy_mcp_config=lazy_mcp_config,
                        base_gemini_dir=self._effective_base_gemini_dir(),
                    )
                    self._lazy_workspaces[profile_key] = ws
                extra_args = ws.extra_cli_args

            child_env = build_scrubbed_subprocess_env()
            child_env.update(self._base_env)
            child_env.setdefault("AGY_ACP_STATE_DB", str(self._store.db_path))

            candidates = self._ordered_binary_candidates()
            failures: list[AgyAcpTransportError] = []
            conn: _AcpSubprocessConnection | None = None
            init_res: dict[str, Any] = {}

            for idx, candidate_bin in enumerate(candidates):
                attempt = _AcpSubprocessConnection(
                    bin_path=candidate_bin,
                    env=child_env,
                    save_dir_or_db=self._store.db_path,
                    extra_args=extra_args,
                    profile_key=profile_key,
                    on_server_request=self._handle_server_request,
                    on_notification=self._handle_notification,
                    on_disconnect=self._on_connection_disconnect,
                    accept_notification=self._should_accept_notification,
                )
                try:
                    await attempt.start(supervisor_tg=self._supervisor_tg)
                    init_res = await attempt.request(
                        "initialize",
                        {"protocolVersion": 1, "clientCapabilities": {}},
                        timeout=self._rpc_timeout,
                    )
                except AgyAcpTransportError as exc:
                    with contextlib.suppress(BaseException):
                        await attempt.close()
                    failures.append(exc)
                    if idx + 1 < len(candidates):
                        log_acp_event(
                            "agy_acp.binary_fallback",
                            save_dir_or_db=self._store.db_path,
                            failed_bin=candidate_bin,
                            next_bin=candidates[idx + 1],
                            returncode=exc.returncode,
                            error=str(exc),
                        )
                        continue
                    break
                except BaseException:
                    with contextlib.suppress(BaseException):
                        await attempt.close()
                    raise
                conn = attempt
                self._resolved_bin_path = candidate_bin
                if failures:
                    failed_bin = failures[0].bin_path or candidates[0]
                    warn_key = (failed_bin, candidate_bin)
                    if warn_key not in self._warned_fallback_bins:
                        self._warned_fallback_bins.add(warn_key)
                        warning_msg = _format_binary_fallback_warning(
                            failures,
                            active_bin=candidate_bin,
                        )
                        _emit_stderr_warning(warning_msg)
                        log_acp_event(
                            "agy_acp.binary_fallback_active",
                            save_dir_or_db=self._store.db_path,
                            failed_bin=failed_bin,
                            active_bin=candidate_bin,
                            warning=warning_msg,
                        )
                break

            if conn is None:
                raise _format_binary_failure_error(
                    failures,
                    is_pinned=self.has_explicit_bin,
                ) from failures[0]
            conn.initialized = True
            caps = init_res.get("agentCapabilities")
            caps_meta = caps.get("_meta") if isinstance(caps, Mapping) else None
            caps_agy = caps_meta.get("antigravity") if isinstance(caps_meta, Mapping) else None
            top_meta = init_res.get("_meta")
            top_agy = top_meta.get("antigravity") if isinstance(top_meta, Mapping) else None
            conn.supports_tier = bool(
                (isinstance(caps_agy, Mapping) and caps_agy.get("tier"))
                or (isinstance(top_agy, Mapping) and top_agy.get("tier"))
            )
            conn.supports_session_resume = _extract_supports_session_resume(init_res)
            conn.supports_session_fork = _extract_supports_session_fork(init_res)
            self._conns[profile_key] = conn
            return conn

    async def _close_profile_connection(self, profile_key: str) -> None:
        conn = self._conns.pop(profile_key, None)
        if conn is not None:
            with contextlib.suppress(BaseException):
                await conn.close()

    def clear_auth_latch(self) -> bool:
        """Clear in-memory auth cooldown and any persisted cross-process auth-failure latch."""
        self._last_auth_failure_at = None
        return self._store.clear_auth_latch()

    def _should_skip_background_auth(self) -> bool:
        """Return True when background probes must not trigger `authenticate(oauth-personal)`."""
        return (
            is_auto_oauth_disabled(self._base_env)
            or self._store.load_auth_latch() is not None
            or self._store.is_oauth_prompt_locked()
        )

    async def authenticate_oauth_personal(
        self,
        *,
        profile_key: str = "",
        lazy_mcp_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run single-flight `authenticate(oauth-personal)` via `agy acp` loopback browser OAuth."""
        if is_auto_oauth_disabled(self._base_env):
            log_acp_event(
                "agy_acp.authenticate_skipped_disabled",
                save_dir_or_db=self._save_dir_or_db,
            )
            raise AgyAcpError(
                "SignInRequiredError: Automatic browser OAuth is disabled; "
                f"{_AUTH_REMEDIATION_HINT}"
            )

        seen_generation = self._auth_generation
        async with self._auth_lock:
            if self._auth_generation > seen_generation:
                return {}
            if self._store.load_auth_latch() is not None:
                log_acp_event(
                    "agy_acp.authenticate_skipped_latched",
                    save_dir_or_db=self._save_dir_or_db,
                )
                raise AgyAcpError(
                    "SignInRequiredError: Previous interactive sign-in failed or timed out; "
                    f"skipping duplicate browser prompt. {_AUTH_REMEDIATION_HINT}"
                )
            if (
                self._last_auth_failure_at is not None
                and (time.monotonic() - self._last_auth_failure_at) < _AUTH_FAILURE_COOLDOWN_SECONDS
            ):
                raise AgyAcpError(
                    "SignInRequiredError: Interactive authentication recently failed; "
                    f"skipping duplicate browser prompt. {_AUTH_REMEDIATION_HINT}"
                )

            with self._store.oauth_prompt_lock() as acquired:
                if not acquired:
                    log_acp_event(
                        "agy_acp.authenticate_skipped_locked",
                        save_dir_or_db=self._save_dir_or_db,
                    )
                    raise AgyAcpError(
                        "SignInRequiredError: Interactive sign-in is already in progress in "
                        "another agy-acp process; skipping duplicate browser prompt."
                    )
                if self._store.load_auth_latch() is not None:
                    log_acp_event(
                        "agy_acp.authenticate_skipped_latched",
                        save_dir_or_db=self._save_dir_or_db,
                    )
                    raise AgyAcpError(
                        "SignInRequiredError: Previous interactive sign-in failed or timed out; "
                        f"skipping duplicate browser prompt. {_AUTH_REMEDIATION_HINT}"
                    )
                conn = await self._ensure_connection(
                    profile_key=profile_key,
                    lazy_mcp_config=lazy_mcp_config,
                )
                try:
                    res = await conn.request(
                        "authenticate",
                        {"methodId": "oauth-personal"},
                        timeout=self._auth_timeout,
                    )
                except (AgyAcpError, OSError, TimeoutError) as exc:
                    self._last_auth_failure_at = time.monotonic()
                    self._store.save_auth_latch(reason=str(exc))
                    log_acp_event(
                        "agy_acp.authenticate_failed",
                        save_dir_or_db=self._save_dir_or_db,
                        error=str(exc),
                    )
                    raise
                self._auth_generation += 1
                self.clear_auth_latch()
                self._cache_tier(self._extract_tier(res))
                log_acp_event(
                    "agy_acp.authenticate_ok",
                    save_dir_or_db=self._save_dir_or_db,
                    generation=self._auth_generation,
                )
                return res

    async def _rpc_with_reconnect(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
        retry_on_disconnect: bool = True,
        retry_on_auth_required: bool = True,
        profile_key: str = "",
        lazy_mcp_config: Mapping[str, Any] | None = None,
    ) -> tuple[_AcpSubprocessConnection, dict[str, Any]]:
        """Execute a JSON-RPC call on `agy acp`, reconnecting once on disconnect/timeout or auth."""
        conn = await self._ensure_connection(
            profile_key=profile_key,
            lazy_mcp_config=lazy_mcp_config,
        )
        try:
            res = await conn.request(method, params, timeout=timeout)
            self.clear_auth_latch()
            return conn, res
        except AgyAcpRpcError as exc:
            if (
                not retry_on_auth_required
                or method == "authenticate"
                or not _is_auth_required_error(exc)
            ):
                raise
            try:
                await self.authenticate_oauth_personal(
                    profile_key=profile_key,
                    lazy_mcp_config=lazy_mcp_config,
                )
            except (AgyAcpError, OSError, TimeoutError) as auth_exc:
                raise _enrich_auth_required_error(exc, auth_exc) from None
            conn = await self._ensure_connection(
                profile_key=profile_key,
                lazy_mcp_config=lazy_mcp_config,
            )
            res = await conn.request(method, params, timeout=timeout)
            self.clear_auth_latch()
            return conn, res
        except (AgyAcpTransportError, TimeoutError) as exc:
            is_timeout = isinstance(exc, TimeoutError)
            if is_timeout:
                if self._conns.get(profile_key) is conn:
                    self._conns.pop(profile_key, None)
                with contextlib.suppress(BaseException):
                    await conn.close()
            if not retry_on_disconnect:
                raise
            get_telemetry(self._store.db_path).record_backend_reconnect(
                reason="rpc_timeout" if is_timeout else "transport_error"
            )
            conn = await self._ensure_connection(
                profile_key=profile_key,
                lazy_mcp_config=lazy_mcp_config,
            )
            res = await conn.request(method, params, timeout=timeout)
            self.clear_auth_latch()
            return conn, res

    def _cache_models(self, raw_models: Any) -> list[dict[str, str]]:
        models = _normalize_discovered_models(raw_models)
        if models:
            self._cached_models = models
            self._store.save_models(models)
        return models

    def _cache_tier(self, tier: Mapping[str, Any] | None) -> dict[str, str] | None:
        return self._store.save_tier(tier)

    async def discover_tier(self, *, refresh: bool = False) -> dict[str, str] | None:
        """Return cached Antigravity plan tier or probe `authenticate` on `agy acp`."""
        if (
            type(self) is not AgyAcpClientProvider
            and type(self).discover_tier is AgyAcpClientProvider.discover_tier
        ):
            return self._store.load_tier() if self._is_custom_store else None

        if not refresh:
            stored = self._store.load_tier()
            if stored is not None:
                return stored
            if self._is_custom_store and not self.has_explicit_bin and self._conn is None:
                return None

        if self._should_skip_background_auth():
            return self._store.load_tier(max_age_seconds=None)

        with contextlib.suppress(AgyAcpError, OSError, TimeoutError):
            conn = await self._ensure_connection()
            if conn.supports_tier:
                res = await self.authenticate_oauth_personal()
                cached = self._cache_tier(self._extract_tier(res))
                if cached is not None:
                    return cached

        return self._store.load_tier(max_age_seconds=None)

    async def _session_new_with_retry(
        self,
        params: dict[str, Any],
        *,
        profile_key: str = "",
        lazy_mcp_config: Mapping[str, Any] | None = None,
    ) -> tuple[_AcpSubprocessConnection, dict[str, Any]]:
        """Execute `session/new`, retrying transient `-32603` conversation DB opener races."""
        max_attempts = len(_SESSION_NEW_RETRY_DELAYS) + 1
        for attempt in range(1, max_attempts + 1):
            try:
                return await self._rpc_with_reconnect(
                    "session/new",
                    params,
                    timeout=self._rpc_timeout,
                    profile_key=profile_key,
                    lazy_mcp_config=lazy_mcp_config,
                )
            except AgyAcpRpcError as exc:
                if not _is_transient_session_new_error(exc) or attempt >= max_attempts:
                    raise
                delay = _SESSION_NEW_RETRY_DELAYS[attempt - 1]
                log_acp_event(
                    "agy_acp.session_new_retry",
                    save_dir_or_db=self._save_dir_or_db,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    delay_s=delay,
                    code=exc.code,
                    error=str(exc),
                )
                await anyio.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    async def discover_models(
        self,
        *,
        cwd: str = ".",
        refresh: bool = False,
    ) -> list[dict[str, str]]:
        """Return cached `availableModels` or probe via `session/new` + `session/close`."""
        if not refresh:
            stored = self._store.load_models()
            if stored:
                self._cached_models = stored
                return [dict(m) for m in stored]
            self._cached_models = []

        resolved_cwd = str(Path(cwd).resolve()) if cwd else str(Path.cwd())
        temp_sid = ""
        try:
            conn, res = await self._session_new_with_retry(
                {"cwd": resolved_cwd, "mcpServers": []},
            )
            temp_sid = str(res.get("sessionId") or "").strip()
            self._cache_tier(self._extract_tier(res))
            models_block = res.get("models")
            raw_avail = (
                models_block.get("availableModels") if isinstance(models_block, Mapping) else None
            )
            discovered = self._cache_models(raw_avail)
            if temp_sid:
                with contextlib.suppress(Exception):
                    await conn.request("session/close", {"sessionId": temp_sid}, timeout=10.0)
            if discovered:
                return [dict(m) for m in discovered]
        except AgyAcpError, OSError, TimeoutError:
            if temp_sid and self._conn is not None and not self._conn.is_closed:
                with contextlib.suppress(Exception):
                    await self._conn.request("session/close", {"sessionId": temp_sid}, timeout=5.0)

        stale = self._store.load_models(max_age_seconds=None)
        return [dict(m) for m in (stale or FALLBACK_MODELS)]

    async def _apply_session_preferences(
        self,
        conn: _AcpSubprocessConnection,
        agy_sid: str,
        *,
        session_result: Mapping[str, Any],
        model: str | None,
        mode: str,
        effort: str | None,
        available_models: Sequence[Mapping[str, Any]],
    ) -> tuple[str, str]:
        """Configure backend `model`, `mode` (`default`/`plan`), and `thought_level`."""
        models_block = session_result.get("models")
        resolved_model = (
            str(models_block.get("currentModelId") or "").strip()
            if isinstance(models_block, Mapping)
            else ""
        )
        fallback_from_model = ""

        clean_model = model.strip() if model else ""
        is_auto = not clean_model or clean_model.lower() == "auto"
        known_ids = {
            str(entry.get("modelId") or "").strip()
            for entry in available_models
            if isinstance(entry, Mapping) and entry.get("modelId")
        }
        try:
            if is_auto and DEFAULT_MODEL_ID in known_ids:
                candidate = (
                    resolve_model_for_effort(DEFAULT_MODEL_ID, effort, available_models)
                    or DEFAULT_MODEL_ID
                )
                with contextlib.suppress(AgyAcpRpcError):
                    await conn.request(
                        "session/set_model",
                        {"sessionId": agy_sid, "modelId": candidate},
                        timeout=self._rpc_timeout,
                    )
                    resolved_model = candidate
            elif not is_auto:
                candidate = resolve_model_for_effort(clean_model, effort, available_models) or (
                    clean_model
                )
                try:
                    await conn.request(
                        "session/set_model",
                        {"sessionId": agy_sid, "modelId": candidate},
                        timeout=self._rpc_timeout,
                    )
                    resolved_model = candidate
                except AgyAcpRpcError:
                    fallback_from_model = clean_model

            effective_config_options: Any = session_result.get("configOptions")
            target_agy_mode = "plan" if mode in {"read-only", "plan"} else "default"
            with contextlib.suppress(AgyAcpRpcError):
                mode_res = await conn.request(
                    "session/set_config_option",
                    {"sessionId": agy_sid, "configId": "mode", "value": target_agy_mode},
                    timeout=self._rpc_timeout,
                )
                refreshed_opts = mode_res.get("configOptions")
                if isinstance(refreshed_opts, list) and refreshed_opts:
                    effective_config_options = refreshed_opts
                    if agy_sid in conn.session_results:
                        conn.session_results[agy_sid]["configOptions"] = list(refreshed_opts)

            parsed_model_effort = _split_model_effort_suffix(resolved_model)
            target_thought = _resolve_supported_thought_level(
                effort,
                effective_config_options,
                model_effort_hint=(
                    parsed_model_effort[1] if parsed_model_effort is not None else None
                ),
            )
            if target_thought is not None:
                with contextlib.suppress(AgyAcpRpcError):
                    await conn.request(
                        "session/set_config_option",
                        {
                            "sessionId": agy_sid,
                            "configId": "thought_level",
                            "value": target_thought,
                        },
                        timeout=self._rpc_timeout,
                    )
        except TimeoutError as exc:
            if self._conns.get(conn.profile_key) is conn:
                self._conns.pop(conn.profile_key, None)
            with contextlib.suppress(BaseException):
                await conn.close()
            raise AgyAcpTransportError(str(exc)) from exc
        return resolved_model, fallback_from_model

    @staticmethod
    def _extract_tier(session_result: Mapping[str, Any]) -> dict[str, Any] | None:
        meta = session_result.get("_meta")
        agy_meta = meta.get("antigravity") if isinstance(meta, Mapping) else None
        tier = agy_meta.get("tier") if isinstance(agy_meta, Mapping) else None
        return dict(tier) if isinstance(tier, Mapping) else None

    async def _open_backend_session(
        self,
        rpc_method: str,
        *,
        cwd: str,
        agy_session_id: str | None = None,
        additional_directories: Sequence[str] | None = None,
        mcp_servers: Sequence[Mapping[str, Any]] | None = None,
        system_prompt_append: str | None = None,
        model: str | None = None,
        mode: str = "auto",
        effort: str | None = "medium",
        session_env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute `session/new`, `session/resume`, `session/load`, or `session/fork`."""
        profile_key, lazy_mcp_config = self._compute_mcp_profile(mcp_servers, session_env)
        clean_dirs = [str(d).strip() for d in (additional_directories or ()) if str(d).strip()]
        params: dict[str, Any] = {
            **({"sessionId": agy_session_id} if agy_session_id else {}),
            "cwd": str(cwd),
            **({"additionalDirectories": clean_dirs} if clean_dirs else {}),
            "mcpServers": [],
        }
        meta = _build_session_meta(system_prompt_append)
        if meta is not None:
            params["_meta"] = meta

        effective_method = rpc_method
        if rpc_method == "session/resume":
            init_conn = await self._ensure_connection(
                profile_key=profile_key,
                lazy_mcp_config=lazy_mcp_config,
            )
            if not init_conn.supports_session_resume:
                effective_method = "session/load"
        elif rpc_method == "session/fork":
            if not (agy_session_id and agy_session_id.strip()):
                raise AgyAcpRpcError(-32602, "session/fork requires a non-empty agy_session_id")
            init_conn = await self._ensure_connection(
                profile_key=profile_key,
                lazy_mcp_config=lazy_mcp_config,
            )
            if not init_conn.supports_session_fork:
                raise AgyAcpRpcError(-32601, "session/fork is not supported by agy acp")

        if effective_method == "session/new":
            conn, res = await self._session_new_with_retry(
                params,
                profile_key=profile_key,
                lazy_mcp_config=lazy_mcp_config,
            )
        else:
            try:
                conn, res = await self._rpc_with_reconnect(
                    effective_method,
                    params,
                    timeout=self._rpc_timeout,
                    profile_key=profile_key,
                    lazy_mcp_config=lazy_mcp_config,
                )
            except AgyAcpRpcError as exc:
                if effective_method == "session/fork" and exc.code == -32601:
                    active_conn = self._conns.get(profile_key)
                    if active_conn is not None:
                        active_conn.supports_session_fork = False
                    raise
                if effective_method != "session/resume" or exc.code != -32601:
                    raise
                active_conn = self._conns.get(profile_key)
                if active_conn is not None:
                    active_conn.supports_session_resume = False
                effective_method = "session/load"
                conn, res = await self._rpc_with_reconnect(
                    effective_method,
                    params,
                    timeout=self._rpc_timeout,
                    profile_key=profile_key,
                    lazy_mcp_config=lazy_mcp_config,
                )
        if effective_method == "session/fork":
            sid = str(res.get("sessionId") or "").strip()
            if not sid:
                raise AgyAcpRpcError(-32603, "session/fork returned empty sessionId")
            if sid == agy_session_id:
                raise AgyAcpRpcError(-32603, "session/fork returned source sessionId")
        else:
            sid = str(res.get("sessionId") or (agy_session_id or "")).strip()
            if not sid:
                err_code = (
                    -32002 if effective_method in {"session/load", "session/resume"} else -32603
                )
                raise AgyAcpRpcError(err_code, f"{effective_method} returned empty sessionId")
        await conn.wait_idle(sid)

        self._session_profiles[sid] = (profile_key, lazy_mcp_config)
        conn.loaded_sessions.add(sid)
        conn.session_results[sid] = dict(res)
        models_block = res.get("models")
        raw_avail = (
            models_block.get("availableModels") if isinstance(models_block, Mapping) else None
        )
        models = self._cache_models(raw_avail) or list(self._cached_models)
        resolved_model, fallback_from = await self._apply_session_preferences(
            conn,
            sid,
            session_result=res,
            model=model,
            mode=mode,
            effort=effort,
            available_models=models,
        )
        await conn.wait_idle(sid)
        conn.session_prefs[sid] = (model or "", mode, effort or "")
        conn.session_dirs[sid] = tuple(clean_dirs)
        extracted_tier = self._extract_tier(res)
        self._cache_tier(extracted_tier)
        return {
            "agySessionId": sid,
            "models": models,
            "currentModelId": resolved_model,
            "fallbackFromModel": fallback_from,
            "tier": extracted_tier,
            "modes": dict(res["modes"]) if isinstance(res.get("modes"), Mapping) else {},
            "configOptions": (
                list(conn.session_results[sid]["configOptions"])
                if isinstance(conn.session_results[sid].get("configOptions"), list)
                else []
            ),
        }

    async def create_backend_session(
        self,
        *,
        cwd: str,
        additional_directories: Sequence[str] | None = None,
        mcp_servers: Sequence[Mapping[str, Any]] | None = None,
        system_prompt_append: str | None = None,
        model: str | None = None,
        mode: str = "auto",
        effort: str | None = "medium",
        session_env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Create a new `agy acp` session (`session/new`) and apply mode/model/thought settings."""
        return await self._open_backend_session(
            "session/new",
            cwd=cwd,
            additional_directories=additional_directories,
            mcp_servers=mcp_servers,
            system_prompt_append=system_prompt_append,
            model=model,
            mode=mode,
            effort=effort,
            session_env=session_env,
        )

    async def load_backend_session(
        self,
        *,
        agy_session_id: str,
        cwd: str,
        additional_directories: Sequence[str] | None = None,
        mcp_servers: Sequence[Mapping[str, Any]] | None = None,
        system_prompt_append: str | None = None,
        model: str | None = None,
        mode: str = "auto",
        effort: str | None = "medium",
        session_env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Resume an existing `agy acp` session (`session/resume` or `session/load`), or create."""
        try:
            return await self._open_backend_session(
                "session/resume",
                agy_session_id=agy_session_id,
                cwd=cwd,
                additional_directories=additional_directories,
                mcp_servers=mcp_servers,
                system_prompt_append=system_prompt_append,
                model=model,
                mode=mode,
                effort=effort,
                session_env=session_env,
            )
        except AgyAcpRpcError as exc:
            if _is_auth_required_error(exc):
                raise
            return await self.create_backend_session(
                cwd=cwd,
                additional_directories=additional_directories,
                mcp_servers=mcp_servers,
                system_prompt_append=system_prompt_append,
                model=model,
                mode=mode,
                effort=effort,
                session_env=session_env,
            )

    async def fork_backend_session(
        self,
        *,
        agy_session_id: str,
        cwd: str,
        additional_directories: Sequence[str] | None = None,
        mcp_servers: Sequence[Mapping[str, Any]] | None = None,
        system_prompt_append: str | None = None,
        model: str | None = None,
        mode: str = "auto",
        effort: str | None = "medium",
        session_env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Fork an existing `agy acp` session natively via `session/fork`."""
        return await self._open_backend_session(
            "session/fork",
            agy_session_id=agy_session_id,
            cwd=cwd,
            additional_directories=additional_directories,
            mcp_servers=mcp_servers,
            system_prompt_append=system_prompt_append,
            model=model,
            mode=mode,
            effort=effort,
            session_env=session_env,
        )

    async def set_backend_model(self, agy_session_id: str, model_id: str) -> dict[str, Any]:
        """Call `session/set_model` on `agy acp`."""
        profile_key, lazy_cfg = self._session_profiles.get(agy_session_id, ("", None))
        _, res = await self._rpc_with_reconnect(
            "session/set_model",
            {"sessionId": agy_session_id, "modelId": model_id},
            timeout=self._rpc_timeout,
            profile_key=profile_key,
            lazy_mcp_config=lazy_cfg,
        )
        return res

    async def set_backend_config_option(
        self,
        agy_session_id: str,
        config_id: str,
        value: str,
    ) -> dict[str, Any]:
        """Call `session/set_config_option` (`model`, `thought_level`, `mode`) on `agy acp`."""
        profile_key, lazy_cfg = self._session_profiles.get(agy_session_id, ("", None))
        _, res = await self._rpc_with_reconnect(
            "session/set_config_option",
            {"sessionId": agy_session_id, "configId": config_id, "value": value},
            timeout=self._rpc_timeout,
            profile_key=profile_key,
            lazy_mcp_config=lazy_cfg,
        )
        return res

    def evict_backend_session(self, agy_session_id: str) -> None:
        """Synchronously drop `agy_session_id` from loaded session tracking."""
        if not agy_session_id:
            return
        self._session_profiles.pop(agy_session_id, None)
        for conn in self._conns.values():
            conn.loaded_sessions.discard(agy_session_id)
            conn.session_results.pop(agy_session_id, None)
            conn.session_prefs.pop(agy_session_id, None)
            conn.session_dirs.pop(agy_session_id, None)

    async def close_backend_session(self, agy_session_id: str) -> dict[str, Any]:
        """Close `agy_session_id` via `session/close` and evict from loaded session set."""
        await anyio.sleep(0)
        if not agy_session_id:
            return {}
        conn = self._conn_for_agy_session(agy_session_id)
        self.evict_backend_session(agy_session_id)
        if conn is None or conn.is_closed:
            return {}
        try:
            with contextlib.suppress(AgyAcpError, TimeoutError, OSError):
                return await conn.request(
                    "session/close",
                    {"sessionId": agy_session_id},
                    timeout=10.0,
                )
            return {}
        finally:
            conn.close_session_queue(agy_session_id)

    def is_turn_active(self, session_id: str) -> bool:
        """Return whether `session_id` currently has an active `stream_prompt` turn."""
        return session_id in self._active_turns

    def _pop_queued_steers(self, session_id: str) -> list[_QueuedAcpSteer]:
        return list(self._steer_queues.pop(session_id, []))

    def clear_steers(self, session_id: str) -> list[str]:
        """Discard queued mid-turn steers for `session_id` and unlink any staged temp files."""
        entries = self._pop_queued_steers(session_id)
        _unlink_temp_files(tmp for entry in entries for tmp in entry.steer.temp_files)
        return [e.steer.raw_message for e in entries if e.steer.raw_message]

    def discard_cancelled(self, session_id: str) -> None:
        """Clear any stale cancellation marker for `session_id`."""
        self._cancelled_sessions.discard(session_id)

    async def _send_agy_cancel(self, agy_sid: str) -> None:
        conn = self._conn_for_agy_session(agy_sid)
        if agy_sid and conn is not None and not conn.is_closed:
            with contextlib.suppress(AgyAcpError, OSError):
                await conn.send_notification("session/cancel", {"sessionId": agy_sid})

    async def _interrupt_active_turn(self, session_id: str) -> None:
        agy_sid = self._session_to_agy_sid.get(session_id, "")
        turn_state = self._turn_states.get(agy_sid) if agy_sid else None
        if turn_state is not None:
            turn_state.interrupt_event.set()
        if agy_sid:
            await self._send_agy_cancel(agy_sid)

    async def cancel_session(self, session_id: str) -> bool:
        """Cancel an in-flight turn for `session_id` via non-blocking `session/cancel`."""
        await anyio.sleep(0)
        active = self.is_turn_active(session_id)
        if active:
            self._cancelled_sessions.add(session_id)
        self.clear_steers(session_id)
        await self._interrupt_active_turn(session_id)
        return active

    async def steer_session(
        self,
        session_id: str,
        *,
        raw_message: str = "",
        prompt: str = "",
        content_blocks: Sequence[Mapping[str, Any]] | None = None,
        temp_files: list[Path] | None = None,
    ) -> bool:
        """Queue a mid-turn steer and send `session/cancel` to transition into the steered turn."""
        await anyio.sleep(0)
        if not self.is_turn_active(session_id) or session_id in self._cancelled_sessions:
            return False

        blocks = normalize_acp_content_blocks(content_blocks, prompt=prompt)
        effective_raw = (
            raw_message
            or prompt
            or " ".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text").strip()
        )
        queued = QueuedSteer(
            raw_message=effective_raw,
            prompt=prompt,
            temp_files=list(temp_files or []),
        )
        self._steer_queues.setdefault(session_id, []).append(
            _QueuedAcpSteer(steer=queued, content_blocks=blocks)
        )
        await self._interrupt_active_turn(session_id)
        return True

    def _record_retry_warnings(
        self,
        turn: _ActiveTurnState,
        warnings: Sequence[str],
    ) -> None:
        if not warnings:
            return
        span = trace.get_current_span()
        recording = span.is_recording()
        for warning in warnings:
            log_acp_event(
                "agy_acp.backend_api_retry",
                save_dir_or_db=self._save_dir_or_db,
                session_id=turn.session_id,
                warning=warning,
            )
            if recording:
                span.add_event(
                    "agy_acp.backend_api_retry",
                    attributes={
                        "session_id": turn.session_id,
                        "warning": str(redact_sensitive_data(warning)),
                    },
                )

    async def _apply_retry_step(
        self,
        turn: _ActiveTurnState,
        step: RetryFilterStep,
        *,
        allow_text: bool = True,
        catch_callback_error: bool = False,
    ) -> None:
        self._record_retry_warnings(turn, step.warnings)
        if not allow_text or not step.text:
            return
        turn.collected_texts.append(step.text)
        if turn.on_text is None:
            return
        if not catch_callback_error:
            await turn.on_text(step.text)
            return
        try:
            await turn.on_text(step.text)
        except Exception as exc:
            log_acp_event(
                "agy_acp.notification_error",
                save_dir_or_db=self._save_dir_or_db,
                error=str(exc),
            )

    async def _flush_turn_retry_boundary(self, turn: _ActiveTurnState) -> None:
        async with turn.stream_lock:
            step = turn.retry_filter.flush_before_boundary()
            allow = not (
                turn.interrupt_event.is_set()
                or turn.policy_denied_tools
                or turn.quiet_end_completed
            )
            await self._apply_retry_step(
                turn,
                step,
                allow_text=allow,
                catch_callback_error=True,
            )

    async def _evaluate_tool_call_once(
        self,
        turn: _ActiveTurnState,
        tc_id: str,
        event: ToolCallEvent,
    ) -> tuple[bool, bool]:
        """Evaluate `on_tool_call(event)`, re-checking if `raw_input` populates later."""
        raw_input_snapshot = dict(event.raw_input)
        identity_snapshot = (event.mcp_server, event.mcp_tool, event.kiro_tool_id)
        if tc_id in turn.decision_events:
            await turn.decision_events[tc_id].wait()
            prev_allowed = turn.decisions.get(tc_id, False)
            identity_changed = turn.evaluated_identities.get(tc_id) != identity_snapshot
            if not prev_allowed or (
                not identity_changed
                and (
                    not raw_input_snapshot or turn.evaluated_inputs.get(tc_id) == raw_input_snapshot
                )
            ):
                return prev_allowed, turn.interrupt_event.is_set()

        dec_event = anyio.Event()
        turn.decision_events[tc_id] = dec_event
        turn.evaluated_inputs[tc_id] = raw_input_snapshot
        turn.evaluated_identities[tc_id] = identity_snapshot
        turn.announced_tools.add(tc_id)

        try:
            await self._flush_turn_retry_boundary(turn)
        except BaseException:
            turn.decisions.setdefault(tc_id, False)
            dec_event.set()
            raise

        tool_cb = turn.on_tool_call
        if tool_cb is None:
            turn.decisions[tc_id] = turn.skip_permissions
            dec_event.set()
            return turn.skip_permissions, turn.interrupt_event.is_set()

        result_holder: dict[str, Any] = {
            "allowed": False,
            "interrupted": False,
            "rejection_reason": "",
        }

        async def _run_callback(tg: anyio.abc.TaskGroup) -> None:
            try:
                raw_decision = await tool_cb(event)
                if isinstance(raw_decision, ToolPermissionDecision):
                    result_holder["allowed"] = raw_decision.allowed
                    result_holder["rejection_reason"] = raw_decision.rejection_reason
                else:
                    result_holder["allowed"] = bool(raw_decision)
            except Exception as exc:
                log_acp_event(
                    "agy_acp.tool_callback_error",
                    save_dir_or_db=self._store.db_path,
                    session_id=turn.session_id,
                    tool_call_id=tc_id,
                    error=str(exc),
                )
                result_holder["allowed"] = False
            tg.cancel_scope.cancel()

        async def _watch_interrupt(tg: anyio.abc.TaskGroup) -> None:
            await turn.interrupt_event.wait()
            result_holder["interrupted"] = True
            tg.cancel_scope.cancel()

        try:
            async with anyio.create_task_group() as race_tg:
                race_tg.start_soon(_run_callback, race_tg)
                race_tg.start_soon(_watch_interrupt, race_tg)
        finally:
            turn.decisions[tc_id] = bool(result_holder["allowed"])
            rejection_reason = str(result_holder["rejection_reason"] or "")
            if not result_holder["allowed"] and rejection_reason:
                turn.rejection_reasons[tc_id] = rejection_reason
                log_acp_event(
                    "agy_acp.tool_rejected",
                    save_dir_or_db=self._store.db_path,
                    session_id=turn.session_id,
                    tool_call_id=tc_id,
                    rejection_reason=rejection_reason,
                )
            dec_event.set()

        return bool(result_holder["allowed"]), bool(result_holder["interrupted"])

    @staticmethod
    async def _send_permission_outcome(
        conn: _AcpSubprocessConnection,
        req_id: Any,
        outcome: dict[str, Any],
        *,
        rejection_reason: str = "",
    ) -> None:
        result: dict[str, Any] = {"outcome": outcome}
        if rejection_reason and outcome.get("outcome") == "selected":
            result["_meta"] = {"kiro": {"rejectionReason": rejection_reason}}
        await conn.send_payload({"jsonrpc": "2.0", "id": req_id, "result": result})

    async def _handle_server_request(
        self,
        conn: _AcpSubprocessConnection,
        msg: dict[str, Any],
    ) -> None:
        """Handle inbound server-to-client RPCs (`session/request_permission`) via `tg`."""
        req_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params")
        params_dict = params if isinstance(params, Mapping) else {}

        if method != "session/request_permission":
            with contextlib.suppress(AgyAcpError):
                await conn.send_payload(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unsupported method: {method}"},
                    }
                )
            return

        agy_sid = str(params_dict.get("sessionId") or "").strip()
        turn = self._turn_states.get(agy_sid)
        options = params_dict.get("options")
        if turn is None:
            with contextlib.suppress(AgyAcpError):
                await self._send_permission_outcome(conn, req_id, {"outcome": "cancelled"})
            return

        turn.handler_enter()
        ctx_tok = otel_context.attach(turn.otel_ctx)
        try:
            turn.emitted_any_signal = True
            raw_tc = params_dict.get("toolCall")
            tc_dict = raw_tc if isinstance(raw_tc, Mapping) else {}
            tc_id = str(tc_dict.get("toolCallId") or f"perm_{req_id}").strip()

            turn.perm_arrived_events.setdefault(tc_id, anyio.Event()).set()
            merged = _merge_tool_record(turn.tool_records.get(tc_id, {}), tc_dict)
            turn.tool_records[tc_id] = merged
            raw_name, cls, event = _build_tool_event_from_record(
                tc_id,
                merged,
                known_mcp_servers=turn.known_mcp_servers,
                status_override="in_progress",
            )

            if turn.route_spawn_run and _is_native_subagent_tool(raw_name, cls):
                turn.blocked_subagent_tools.add(tc_id)
                reject_opt = _select_permission_option_id(options, allow=False)
                await self._send_permission_outcome(
                    conn, req_id, {"outcome": "selected", "optionId": reject_opt}
                )
                return

            if turn.interrupt_event.is_set():
                await self._send_permission_outcome(conn, req_id, {"outcome": "cancelled"})
                return

            allowed, interrupted = await self._evaluate_tool_call_once(turn, tc_id, event)
            outcome: dict[str, Any] = (
                {"outcome": "cancelled"}
                if (interrupted or turn.interrupt_event.is_set())
                else {
                    "outcome": "selected",
                    "optionId": _select_permission_option_id(options, allow=allowed),
                }
            )
            reason = "" if (allowed or interrupted) else turn.rejection_reasons.get(tc_id, "")
            await self._send_permission_outcome(conn, req_id, outcome, rejection_reason=reason)
        except AgyAcpError:
            pass
        except Exception as exc:
            log_acp_event(
                "agy_acp.server_request_error",
                save_dir_or_db=self._store.db_path,
                error=str(exc),
            )
            reject_opt = _select_permission_option_id(options, allow=False)
            with contextlib.suppress(AgyAcpError):
                await self._send_permission_outcome(
                    conn,
                    req_id,
                    {"outcome": "selected", "optionId": reject_opt},
                )
        finally:
            otel_context.detach(ctx_tok)
            turn.handler_exit()

    async def _handle_notification(
        self,
        conn: _AcpSubprocessConnection,
        msg: dict[str, Any],
    ) -> None:
        """Handle inbound `session/update` notifications spawned via `tg.start_soon`."""
        _ = conn
        resolved = self._resolve_live_turn_update(msg)
        if resolved is None:
            return
        turn, kind, update = resolved

        turn.handler_enter()
        notif_tok = otel_context.attach(turn.otel_ctx)
        try:
            await self._dispatch_turn_update(turn, kind, update)
        finally:
            otel_context.detach(notif_tok)
            turn.handler_exit()

    async def _dispatch_turn_update(
        self,
        turn: _ActiveTurnState,
        kind: str,
        update: Mapping[str, Any],
    ) -> None:
        if (
            turn.interrupt_event.is_set() or turn.policy_denied_tools or turn.quiet_end_completed
        ) and kind not in {
            "tool_call",
            "tool_call_update",
        }:
            return

        if kind in {"agent_thought_chunk", "agent_message_chunk"}:
            delta = _extract_chunk_text(update)
            if delta:
                turn.emitted_any_signal = True
                async with turn.stream_lock:
                    if kind == "agent_thought_chunk":
                        if turn.on_thought is not None:
                            await turn.on_thought(delta)
                    else:
                        step = turn.retry_filter.feed(delta)
                        await self._apply_retry_step(turn, step)
            return

        if kind == "usage_update":
            turn.emitted_any_signal = True
            ctx_tokens = int(
                update.get("used")
                or update.get("contextTokens")
                or update.get("context_tokens")
                or 0
            )
            if ctx_tokens > 0:
                turn.last_context_tokens = ctx_tokens
                turn.usage["context_tokens"] = ctx_tokens
                persisted = self._store.get_session(turn.session_id)
                if persisted is not None:
                    persisted["contextTokens"] = ctx_tokens
                    self._store.upsert_session(persisted)
                async with turn.stream_lock:
                    if turn.on_usage is not None:
                        await turn.on_usage(ctx_tokens)
            return

        if kind in {"tool_call", "tool_call_update"}:
            await self._handle_tool_turn_update(turn, update)

    async def _handle_tool_turn_update(
        self,
        turn: _ActiveTurnState,
        update: Mapping[str, Any],
    ) -> None:
        turn.emitted_any_signal = True
        tc_id = str(update.get("toolCallId") or "").strip()
        if not tc_id:
            return
        merged = _merge_tool_record(turn.tool_records.get(tc_id, {}), update)
        turn.tool_records[tc_id] = merged

        raw_status = str(update.get("status") or merged.get("status") or "in_progress").lower()
        status_override = (
            "failed"
            if raw_status in _FAILED_TOOL_STATUSES
            else ("completed" if raw_status in _DONE_TOOL_STATUSES else "in_progress")
        )
        raw_name, cls, event = _build_tool_event_from_record(
            tc_id,
            merged,
            known_mcp_servers=turn.known_mcp_servers,
            status_override=status_override,
        )
        if turn.route_spawn_run and _is_native_subagent_tool(raw_name, cls):
            turn.blocked_subagent_tools.add(tc_id)
            return
        if tc_id in turn.blocked_subagent_tools:
            return
        if turn.interrupt_event.is_set() and tc_id not in turn.decision_events:
            return

        perm_ev = turn.perm_arrived_events.setdefault(tc_id, anyio.Event())

        allowed, interrupted = await self._evaluate_tool_call_once(
            turn,
            tc_id,
            replace(event, status="in_progress"),
        )
        if interrupted:
            return

        if not allowed:
            if not perm_ev.is_set() and (
                cls.acp_kind not in _READ_ONLY_ACP_KINDS or raw_status == "pending"
            ):
                with anyio.move_on_after(0.05):
                    await perm_ev.wait()
            if not perm_ev.is_set():
                label = raw_name or cls.kiro_tool_id or cls.v2_tool_name or cls.title
                turn.policy_denied_tools.append(label)
                turn.interrupt_event.set()
                await self._send_agy_cancel(turn.agy_session_id)
            if not perm_ev.is_set() or raw_status in (_DONE_TOOL_STATUSES | _FAILED_TOOL_STATUSES):
                await self._emit_rejected_tool_update(turn, tc_id, event)
            return

        if raw_status in (_DONE_TOOL_STATUSES | _FAILED_TOOL_STATUSES):
            terminal = "failed" if raw_status in _FAILED_TOOL_STATUSES else "completed"
            await self._emit_terminal_tool_update(turn, tc_id, replace(event, status=terminal))
            if (
                _is_terminal_nothing_to_do_update(cls, event, raw_status)
                and not self._steer_queues.get(turn.session_id)
                and not turn.quiet_end_completed
            ):
                turn.quiet_end_completed = True
                turn.interrupt_event.set()
                await self._send_agy_cancel(turn.agy_session_id)

    @classmethod
    async def _emit_rejected_tool_update(
        cls,
        turn: _ActiveTurnState,
        tc_id: str,
        event: ToolCallEvent,
    ) -> None:
        reason = turn.rejection_reasons.get(tc_id, "")
        output = (
            f"The user rejected this tool call: {reason}"
            if reason
            else "Tool execution rejected by policy."
        )
        await cls._emit_terminal_tool_update(
            turn,
            tc_id,
            replace(
                event,
                status="failed",
                output=output,
                diff_content=[],
            ),
        )

    @staticmethod
    async def _emit_terminal_tool_update(
        turn: _ActiveTurnState,
        tc_id: str,
        event: ToolCallEvent,
    ) -> None:
        if tc_id in turn.completed_tools:
            return
        turn.completed_tools.add(tc_id)
        async with turn.stream_lock:
            if turn.on_tool_update is not None:
                await turn.on_tool_update(event)

    async def _prepare_turn_backend(
        self,
        *,
        agy_sid: str,
        cwd: str,
        additional_directories: Sequence[str] | None,
        mcp_servers: Sequence[Mapping[str, Any]] | None,
        system_prompt_append: str | None,
        model: str | None,
        mode: str,
        effort: str | None,
        env: Mapping[str, str] | None,
    ) -> tuple[_AcpSubprocessConnection, str, str, str]:
        profile_key, lazy_cfg = self._compute_mcp_profile(mcp_servers, env)
        desired_dirs = tuple(
            str(d).strip() for d in (additional_directories or ()) if str(d).strip()
        )
        conn = await self._ensure_connection(
            profile_key=profile_key,
            lazy_mcp_config=lazy_cfg,
        )
        if (
            agy_sid
            and agy_sid in conn.loaded_sessions
            and conn.session_dirs.get(agy_sid, ()) == desired_dirs
        ):
            desired_prefs = (model or "", mode, effort or "")
            if conn.session_prefs.get(agy_sid) == desired_prefs:
                return conn, agy_sid, "", ""
            avail = list(self._cached_models) or self._store.load_models()
            pref_model, pref_fb = await self._apply_session_preferences(
                conn,
                agy_sid,
                session_result=conn.session_results.get(agy_sid, {}),
                model=model,
                mode=mode,
                effort=effort,
                available_models=avail,
            )
            conn.session_prefs[agy_sid] = desired_prefs
            return conn, agy_sid, pref_model, pref_fb

        if agy_sid:
            info = await self.load_backend_session(
                agy_session_id=agy_sid,
                cwd=cwd,
                additional_directories=desired_dirs,
                mcp_servers=mcp_servers,
                system_prompt_append=system_prompt_append,
                model=model,
                mode=mode,
                effort=effort,
                session_env=env,
            )
        else:
            info = await self.create_backend_session(
                cwd=cwd,
                additional_directories=desired_dirs,
                mcp_servers=mcp_servers,
                system_prompt_append=system_prompt_append,
                model=model,
                mode=mode,
                effort=effort,
                session_env=env,
            )
        new_sid = str(info["agySessionId"])
        active_key, active_cfg = self._session_profiles.get(new_sid, (profile_key, lazy_cfg))
        return (
            await self._ensure_connection(
                profile_key=active_key,
                lazy_mcp_config=active_cfg,
            ),
            new_sid,
            str(info.get("currentModelId") or ""),
            str(info.get("fallbackFromModel") or ""),
        )

    async def stream_prompt(
        self,
        *,
        cwd: str,
        session_id: str | None = None,
        agy_session_id: str | None = None,
        conversation_id: str | None = None,
        content_blocks: Sequence[Mapping[str, Any]] | None = None,
        prompt: str = "",
        additional_directories: Sequence[str] | None = None,
        mcp_servers: Sequence[Mapping[str, Any]] | None = None,
        system_prompt_append: str | None = None,
        model: str | None = None,
        mode: str = "auto",
        skip_permissions: bool | None = True,
        sandbox: bool = False,
        effort: str | None = "medium",
        route_spawn_run: bool = False,
        allow_policy_recovery: bool = False,
        known_mcp_servers: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        on_thought: Callable[[str], Awaitable[None]] | None = None,
        on_text: Callable[[str], Awaitable[None]] | None = None,
        on_tool_call: Callable[[ToolCallEvent], Awaitable[bool | ToolPermissionDecision]]
        | None = None,
        on_tool_update: Callable[[ToolCallEvent], Awaitable[None]] | None = None,
        on_usage: Callable[[int], Awaitable[None]] | None = None,
        on_steer_consumed: Callable[[str], Awaitable[None]] | None = None,
        on_subagent_list: Callable[[list[dict[str, Any]]], Awaitable[None]] | None = None,
    ) -> PromptOutcome:
        """Stream a `session/prompt` turn over `agy acp` with pre-exec gating and steering."""
        _ = (sandbox, on_subagent_list)
        sid = session_id or "default"
        resolved_agy_sid = (agy_session_id or conversation_id or "").strip()

        if sid in self._cancelled_sessions:
            self._cancelled_sessions.discard(sid)
            return PromptOutcome(
                conversation_id=resolved_agy_sid,
                stop_reason="cancelled",
                response="",
                usage=_empty_usage(),
            )

        effective_mcp = list(mcp_servers) if mcp_servers is not None else None
        if effective_mcp is None and session_id:
            persisted = self._store.get_session(session_id)
            if persisted is not None and isinstance(persisted.get("mcp_servers"), list):
                effective_mcp = list(persisted["mcp_servers"])

        effective_known_mcp: tuple[str, ...] = tuple(known_mcp_servers) or tuple(
            str(s.get("name") or "").strip()
            for s in (effective_mcp or ())
            if isinstance(s, Mapping) and str(s.get("name") or "").strip()
        )
        effective_route_spawn = route_spawn_run or bool(
            env and str(env.get("KIROCREW_ROUTE_SPAWN_RUN") or "") == "1"
        )
        effective_skip_perms = (
            skip_permissions if skip_permissions is not None else (mode == "auto")
        )

        collected_texts: list[str] = []
        usage = _empty_usage()
        steer_temp_files: list[Path] = []
        resolved_model = model or ""
        fallback_from_model = ""
        final_result_obj: dict[str, Any] = {}
        outcome_error = ""
        current_blocks = normalize_acp_content_blocks(content_blocks, prompt=prompt)
        recovered_once = False
        policy_recovered_once = False

        self._active_turns.add(sid)
        profile_key, _ = self._compute_mcp_profile(effective_mcp, env)
        try:
            while True:
                try:
                    conn, resolved_agy_sid, new_model, new_fb = await self._prepare_turn_backend(
                        agy_sid=resolved_agy_sid,
                        cwd=cwd,
                        additional_directories=additional_directories,
                        mcp_servers=effective_mcp,
                        system_prompt_append=system_prompt_append,
                        model=model,
                        mode=mode,
                        effort=effort,
                        env=env,
                    )
                    resolved_model = new_model or resolved_model
                    fallback_from_model = new_fb or fallback_from_model
                except (AgyAcpError, TimeoutError, OSError) as exc:
                    if (
                        isinstance(exc, (AgyAcpTransportError, TimeoutError, OSError))
                        and not recovered_once
                        and not collected_texts
                    ):
                        await self._close_profile_connection(profile_key)
                        recovered_once = True
                        get_telemetry(self._store.db_path).record_backend_reconnect(
                            reason="turn_recovery"
                        )
                        continue
                    outcome_error = str(exc) or f"{type(exc).__name__} during backend session setup"
                    break

                await conn.wait_idle(resolved_agy_sid)
                self._session_to_agy_sid[sid] = resolved_agy_sid
                turn_state = _ActiveTurnState(
                    session_id=sid,
                    agy_session_id=resolved_agy_sid,
                    route_spawn_run=effective_route_spawn,
                    skip_permissions=effective_skip_perms,
                    known_mcp_servers=effective_known_mcp,
                    on_thought=on_thought,
                    on_text=on_text,
                    on_tool_call=on_tool_call,
                    on_tool_update=on_tool_update,
                    on_usage=on_usage,
                    collected_texts=collected_texts,
                    usage=usage,
                )
                self._turn_states[resolved_agy_sid] = turn_state
                if sid in self._cancelled_sessions or self._steer_queues.get(sid):
                    turn_state.interrupt_event.set()

                prompt_res: dict[str, Any] = {}
                transport_failed: AgyAcpTransportError | None = None
                try:
                    if sid in self._cancelled_sessions:
                        prompt_res = {"stopReason": "cancelled"}
                    else:
                        prompt_res = await conn.request(
                            "session/prompt",
                            {"sessionId": resolved_agy_sid, "prompt": current_blocks},
                            timeout=None,
                        )
                        self.clear_auth_latch()
                except AgyAcpTransportError as exc:
                    transport_failed = exc
                except AgyAcpRpcError as exc:
                    outcome_error = exc.rpc_message
                finally:
                    with anyio.move_on_after(1.0):
                        await conn.wait_idle(resolved_agy_sid)
                        await turn_state.drained_event.wait()
                    flush_tok = otel_context.attach(turn_state.otel_ctx)
                    try:
                        async with turn_state.stream_lock:
                            tail_step = turn_state.retry_filter.flush()
                            allow_tail = not (
                                turn_state.interrupt_event.is_set()
                                or turn_state.policy_denied_tools
                                or turn_state.quiet_end_completed
                            )
                            await self._apply_retry_step(
                                turn_state,
                                tail_step,
                                allow_text=allow_tail,
                                catch_callback_error=True,
                            )
                    finally:
                        otel_context.detach(flush_tok)
                    for dangling_id in list(
                        turn_state.announced_tools - turn_state.completed_tools
                    ):
                        if turn_state.decisions.get(dangling_id) is False:
                            _, _, dangling_ev = _build_tool_event_from_record(
                                dangling_id,
                                turn_state.tool_records.get(dangling_id, {}),
                                known_mcp_servers=turn_state.known_mcp_servers,
                                status_override="failed",
                            )
                            with contextlib.suppress(Exception):
                                await self._emit_rejected_tool_update(
                                    turn_state, dangling_id, dangling_ev
                                )
                    self._turn_states.pop(resolved_agy_sid, None)

                if transport_failed is not None:
                    if not recovered_once and not turn_state.emitted_any_signal:
                        recovered_once = True
                        get_telemetry(self._store.db_path).record_backend_reconnect(
                            reason="turn_recovery"
                        )
                        continue
                    outcome_error = str(transport_failed)
                    break

                final_result_obj = prompt_res
                self._accumulate_prompt_usage(usage, prompt_res, turn_state.last_context_tokens)

                was_user_cancelled = sid in self._cancelled_sessions or (
                    not self._steer_queues.get(sid)
                    and not turn_state.policy_denied_tools
                    and not turn_state.quiet_end_completed
                    and str(prompt_res.get("stopReason") or "").lower() in {"cancelled", "canceled"}
                )
                self._cancelled_sessions.discard(sid)

                if was_user_cancelled:
                    self._record_session_turn_tokens(sid, usage)
                    return PromptOutcome(
                        conversation_id=resolved_agy_sid,
                        stop_reason="cancelled",
                        response="".join(collected_texts),
                        usage=usage,
                        raw_result=final_result_obj,
                        resolved_model=resolved_model,
                        fallback_from_model=fallback_from_model,
                    )

                if self._steer_queues.get(sid):
                    entries = self._pop_queued_steers(sid)
                    steer_temp_files.extend(
                        tmp for entry in entries for tmp in entry.steer.temp_files
                    )
                    raw_summary = "\n".join(
                        e.steer.raw_message for e in entries if e.steer.raw_message
                    )
                    if on_steer_consumed is not None:
                        await on_steer_consumed(raw_summary)
                    current_blocks = [block for entry in entries for block in entry.content_blocks]
                    continue

                if turn_state.quiet_end_completed:
                    break

                if turn_state.policy_denied_tools:
                    unique_denied = list(dict.fromkeys(turn_state.policy_denied_tools))
                    denied_csv = ", ".join(unique_denied)
                    if allow_policy_recovery and not policy_recovered_once:
                        policy_recovered_once = True
                        current_blocks = [
                            {
                                "type": "text",
                                "text": (
                                    f"[TOOL POLICY] Built-in tool `{denied_csv}` is disabled in "
                                    f"this session and was cancelled. Do NOT call `{denied_csv}`. "
                                    "Use only your permitted session and MCP tools (for example "
                                    "`kirocrew-core` `nothing_to_do` for quiet turn ends, "
                                    "`monitor_start`/`wait`, or `kirocrew-cron`), or reply "
                                    "directly in plain text."
                                ),
                            }
                        ]
                        continue
                    if not collected_texts:
                        notice = f"Tool `{denied_csv}` is not permitted in this session."
                        collected_texts.append(notice)
                        if on_text is not None:
                            await on_text(notice)
                break
        finally:
            self._active_turns.discard(sid)
            self._session_to_agy_sid.pop(sid, None)
            steer_temp_files.extend(
                tmp
                for leftover in self._pop_queued_steers(sid)
                for tmp in leftover.steer.temp_files
            )
            _unlink_temp_files(steer_temp_files)

        full_response = "".join(collected_texts)
        self._finalize_turn_usage(usage, bool(prompt or current_blocks), full_response)
        self._record_session_turn_tokens(sid, usage)
        return PromptOutcome(
            conversation_id=resolved_agy_sid,
            stop_reason="end_turn",
            response=full_response,
            usage=usage,
            raw_result=final_result_obj,
            resolved_model=resolved_model,
            fallback_from_model=fallback_from_model,
            error=outcome_error,
        )

    def _record_session_turn_tokens(self, session_id: str, usage: Mapping[str, int]) -> None:
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        cache_tok = int(usage.get("cache_read_tokens", 0))
        think_tok = int(usage.get("thinking_tokens", 0))
        if in_tok or out_tok or cache_tok or think_tok:
            self._store.record_tokens(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_read_tokens=cache_tok,
                thinking_tokens=think_tok,
                scope=f"session:{session_id}",
            )

    @staticmethod
    def _finalize_turn_usage(usage: dict[str, int], has_input: bool, full_response: str) -> None:
        if usage["input_tokens"] == 0 and has_input:
            usage["input_tokens"] = 1
        if usage["output_tokens"] == 0 and full_response:
            usage["output_tokens"] = max(1, len(full_response.split()))
        if usage["total_tokens"] == 0:
            usage["total_tokens"] = (
                usage["input_tokens"]
                + usage["output_tokens"]
                + usage["thinking_tokens"]
                + usage["cache_read_tokens"]
            )

    @staticmethod
    def _accumulate_prompt_usage(
        usage: dict[str, int],
        prompt_res: Mapping[str, Any],
        last_context_tokens: int,
    ) -> None:
        raw_usage = prompt_res.get("usage")
        if isinstance(raw_usage, Mapping):
            in_tok = int(raw_usage.get("inputTokens", raw_usage.get("input_tokens", 0)) or 0)
            out_tok = int(raw_usage.get("outputTokens", raw_usage.get("output_tokens", 0)) or 0)
            cache_tok = int(
                raw_usage.get(
                    "cachedReadTokens",
                    raw_usage.get("cache_read_tokens", raw_usage.get("cached_read_tokens", 0)),
                )
                or 0
            )
            think_tok = int(
                raw_usage.get(
                    "thoughtTokens",
                    raw_usage.get("thinking_tokens", raw_usage.get("thought_tokens", 0)),
                )
                or 0
            )
            tot_tok = int(
                raw_usage.get(
                    "totalTokens",
                    raw_usage.get("total_tokens", in_tok + out_tok + cache_tok + think_tok),
                )
                or 0
            )
            usage["input_tokens"] += in_tok
            usage["output_tokens"] += out_tok
            usage["cache_read_tokens"] += cache_tok
            usage["thinking_tokens"] += think_tok
            usage["total_tokens"] += tot_tok
        if last_context_tokens > 0:
            usage["context_tokens"] = last_context_tokens
