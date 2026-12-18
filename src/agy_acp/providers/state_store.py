"""SQLite persistent state store for sessions, conversation steps, models cache, and tokens."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import sqlite3
import threading
import time
from collections.abc import Generator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

MODELS_CACHE_TTL_SECONDS: float = 86_400.0
TIER_CACHE_TTL_SECONDS: float = 86_400.0
QUOTA_SNAPSHOT_TTL_SECONDS: float = 7 * 86_400.0
DEFAULT_SESSION_MODEL_ID: str = "gemini-4-neon-medium"
_ACCOUNT_TIER_KV_KEY: str = "account_tier"
_QUOTA_GROUPS_KV_KEY: str = "quota_groups"
_QUOTA_CREDITS_KV_KEY: str = "quota_credits"
_QUOTA_BURN_STATE_KV_KEY: str = "quota_burn_state"
_OAUTH_INTERACTIVE_LATCH_KV_KEY: str = "oauth_interactive_latch"
_OAUTH_PROMPT_LOCK_FILENAME: str = "oauth_prompt.lock"
_FALSY_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})
_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALLBACK_LOCK_GUARD = threading.Lock()
_FALLBACK_HELD_LOCKS: set[Path] = set()


def is_auto_oauth_disabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when automatic browser OAuth prompts are disabled via env vars."""
    auto_auth = (
        env.get("AGY_ACP_AUTO_AUTH")
        if env is not None and "AGY_ACP_AUTO_AUTH" in env
        else os.environ.get("AGY_ACP_AUTO_AUTH")
    )
    if auto_auth is not None and str(auto_auth).strip().lower() in _FALSY_ENV_VALUES:
        return True
    no_browser = (
        env.get("AGY_ACP_NO_BROWSER_AUTH")
        if env is not None and "AGY_ACP_NO_BROWSER_AUTH" in env
        else os.environ.get("AGY_ACP_NO_BROWSER_AUTH")
    )
    return no_browser is not None and str(no_browser).strip().lower() in _TRUTHY_ENV_VALUES


def _try_acquire_file_lock(lock_path: Path) -> tuple[bool, int | None]:
    """Attempt a non-blocking exclusive OS lock on `lock_path`; return `(acquired, fd)`."""
    if fcntl is not None:
        lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                return False, None
            raise
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        return True, fd
    if msvcrt is not None:  # pragma: no cover - Windows fallback
        locking_fn = getattr(msvcrt, "locking", None)
        lk_nblck = getattr(msvcrt, "LK_NBLCK", None)
        if callable(locking_fn) and lk_nblck is not None:
            lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                locking_fn(fd, lk_nblck, 1)
            except OSError:
                os.close(fd)
                return False, None
            return True, fd
    resolved = lock_path.resolve()  # pragma: no cover - non-POSIX/non-Windows fallback
    with _FALLBACK_LOCK_GUARD:
        if resolved in _FALLBACK_HELD_LOCKS:
            return False, None
        _FALLBACK_HELD_LOCKS.add(resolved)
    return True, None


def _release_file_lock(fd: int | None, lock_path: Path) -> None:
    """Release an OS lock acquired via `_try_acquire_file_lock`."""
    if fcntl is not None:
        if fd is not None:
            try:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                with contextlib.suppress(OSError):
                    os.close(fd)
        return
    if msvcrt is not None:  # pragma: no cover - Windows fallback
        locking_fn = getattr(msvcrt, "locking", None)
        lk_unlck = getattr(msvcrt, "LK_UNLCK", None)
        if fd is not None:
            try:
                if callable(locking_fn) and lk_unlck is not None:
                    with contextlib.suppress(OSError):
                        os.lseek(fd, 0, os.SEEK_SET)
                        locking_fn(fd, lk_unlck, 1)
            finally:
                with contextlib.suppress(OSError):
                    os.close(fd)
        return
    resolved = lock_path.resolve()  # pragma: no cover - non-POSIX/non-Windows fallback
    with _FALLBACK_LOCK_GUARD:
        _FALLBACK_HELD_LOCKS.discard(resolved)


def _is_cache_timestamp_expired(raw_updated_at: Any, *, max_age_seconds: float) -> bool:
    """Return whether an ISO-8601 `updated_at` timestamp is older than `max_age_seconds`."""
    if not raw_updated_at:
        return True
    try:
        parsed = datetime.fromisoformat(str(raw_updated_at))
    except ValueError:
        return True
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return (datetime.now(UTC) - parsed).total_seconds() > max_age_seconds


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    agy_conversation_id TEXT,
    cwd TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'auto',
    model TEXT NOT NULL DEFAULT 'gemini-4-neon-medium',
    reasoning_effort TEXT NOT NULL DEFAULT 'medium',
    cancelled INTEGER NOT NULL DEFAULT 0,
    last_step_idx INTEGER NOT NULL DEFAULT -1,
    context_tokens INTEGER NOT NULL DEFAULT 0,
    title TEXT,
    mcp_servers_json TEXT NOT NULL DEFAULT '[]',
    custom_agents_json TEXT NOT NULL DEFAULT '[]',
    meta_json TEXT NOT NULL DEFAULT '{}',
    auth_config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_cwd ON sessions(cwd);
CREATE INDEX IF NOT EXISTS idx_sessions_updated_at ON sessions(updated_at DESC);

CREATE TABLE IF NOT EXISTS session_turns (
    session_id TEXT NOT NULL,
    turn_idx INTEGER NOT NULL,
    user_message_id TEXT NOT NULL,
    prompt_blocks_json TEXT NOT NULL DEFAULT '[]',
    assistant_text TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    PRIMARY KEY (session_id, turn_idx),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_session_turns_session_idx
    ON session_turns(session_id, turn_idx ASC);

CREATE TABLE IF NOT EXISTS steps (
    session_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    step_type TEXT NOT NULL,
    status TEXT NOT NULL,
    data TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (session_id, idx),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_steps_session_idx ON steps(session_id, idx ASC);

CREATE TABLE IF NOT EXISTS models_cache (
    model_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    sort_order INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS token_ledger (
    scope TEXT PRIMARY KEY,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cached_read_tokens INTEGER NOT NULL DEFAULT 0,
    thinking_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kv_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def resolve_state_db_path(save_dir_or_db: Path | str | None = None) -> Path:
    """Resolve the SQLite database path from `save_dir_or_db`, `$AGY_ACP_STATE_DB`, or default."""
    if save_dir_or_db is not None:
        candidate = Path(save_dir_or_db)
        if candidate.suffix in {".db", ".sqlite", ".sqlite3"}:
            return candidate
        return candidate / "state.db"

    env_db = os.environ.get("AGY_ACP_STATE_DB")
    if env_db:
        return Path(env_db)

    return Path.home() / ".config" / "agy-acp" / "state.db"


def _record_sqlite_duration(db_path: Path, operation: str, duration_s: float) -> None:
    if not operation:
        return
    from agy_acp.providers.telemetry import get_telemetry

    get_telemetry(db_path).record_sqlite_operation(operation, duration_s=duration_s)


class SqliteStateStoreProvider:
    """Manages SQLite persistence for sessions, steps, discovered models, and token usage."""

    def __init__(self, save_dir_or_db: Path | str | None = None) -> None:
        self._db_path = resolve_state_db_path(save_dir_or_db)
        self._ensure_initialized()

    @property
    def db_path(self) -> Path:
        """Return the resolved SQLite database file path."""
        return self._db_path

    def _ensure_initialized(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(OSError):
            self._db_path.parent.chmod(0o700)
        if not self._db_path.exists():
            fd = os.open(self._db_path, os.O_WRONLY | os.O_CREAT, 0o600)
            os.close(fd)
        self._db_path.chmod(0o600)
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN context_tokens INTEGER NOT NULL DEFAULT 0"
                )
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN custom_agents_json TEXT NOT NULL DEFAULT '[]'"
                )

    @contextlib.contextmanager
    def _connect(self, operation: str = "sqlite") -> Generator[sqlite3.Connection]:
        start_t = time.perf_counter()
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
            _record_sqlite_duration(self._db_path, operation, time.perf_counter() - start_t)

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> dict[str, Any]:
        auth_cfg: dict[str, Any] = json.loads(row["auth_config_json"] or "{}")
        mcp_servers: list[dict[str, Any]] = json.loads(row["mcp_servers_json"] or "[]")
        raw_wire = auth_cfg.get("_wire_mcp_servers")
        wire_mcp_servers = raw_wire if isinstance(raw_wire, list) else list(mcp_servers)
        row_keys = row.keys()
        custom_agents: list[dict[str, Any]] = (
            json.loads(row["custom_agents_json"] or "[]")
            if "custom_agents_json" in row_keys
            else []
        )
        raw_additional_dirs = auth_cfg.get("_additional_directories", [])
        additional_directories = (
            [str(d) for d in raw_additional_dirs if str(d).strip()]
            if isinstance(raw_additional_dirs, list)
            else []
        )
        raw_context_paths = auth_cfg.get("_context_paths", [])
        context_paths = (
            [str(p) for p in raw_context_paths] if isinstance(raw_context_paths, list) else []
        )
        raw_knowledge_entries = auth_cfg.get("_knowledge_entries", [])
        knowledge_entries = (
            [dict(e) if isinstance(e, dict) else e for e in raw_knowledge_entries]
            if isinstance(raw_knowledge_entries, list)
            else []
        )
        return {
            "sessionId": str(row["session_id"]),
            "agyConversationId": row["agy_conversation_id"],
            "cwd": str(row["cwd"]),
            "additionalDirectories": additional_directories,
            "mode": str(row["mode"]),
            "agent": auth_cfg.get("_agent"),
            "agentPrompt": auth_cfg.get("_agent_prompt"),
            "agentTools": auth_cfg.get("_agent_tools"),
            "agentExcludedTools": auth_cfg.get("_agent_excluded_tools", []),
            "agentAllowedTools": auth_cfg.get("_agent_allowed_tools", []),
            "agentPermissions": auth_cfg.get("_agent_permissions"),
            "agentReadOnly": bool(auth_cfg.get("_agent_read_only", False)),
            "switchedModel": auth_cfg.get("_switched_model"),
            "modelPinnedByUser": bool(auth_cfg.get("_model_pinned_by_user", False)),
            "compactedSummary": auth_cfg.get("_compacted_summary"),
            "reinjectAgentPrompt": bool(auth_cfg.get("_reinject_agent_prompt", False)),
            "policyPromptVersion": int(auth_cfg.get("_policy_prompt_version") or 0),
            "contextPaths": context_paths,
            "knowledgeEntries": knowledge_entries,
            "model": str(row["model"]),
            "reasoning_effort": str(row["reasoning_effort"]),
            "cancelled": bool(row["cancelled"]),
            "lastStepIdx": int(row["last_step_idx"]),
            "contextTokens": int(row["context_tokens"]) if "context_tokens" in row_keys else 0,
            "title": row["title"],
            "mcp_servers": mcp_servers,
            "wire_mcp_servers": wire_mcp_servers,
            "custom_agents": custom_agents,
            "meta": json.loads(row["meta_json"] or "{}"),
            "auth_config": auth_cfg,
            "createdAt": str(row["created_at"]),
            "updatedAt": str(row["updated_at"]),
        }

    def upsert_session(self, state: dict[str, Any]) -> dict[str, Any]:
        """Insert or update a session row in SQLite and return the normalized session dict."""
        now = datetime.now(UTC).isoformat()
        sid = str(state["sessionId"])
        existing = self.get_session(sid) or {}

        agy_conv_id = state.get("agyConversationId", existing.get("agyConversationId"))
        cwd = str(state.get("cwd", existing.get("cwd", "")))
        mode = str(state.get("mode", existing.get("mode", "auto")))
        model = str(state.get("model", existing.get("model", DEFAULT_SESSION_MODEL_ID)))
        effort = str(state.get("reasoning_effort", existing.get("reasoning_effort", "medium")))
        cancelled = int(bool(state.get("cancelled", existing.get("cancelled", False))))
        last_step_idx = int(state.get("lastStepIdx", existing.get("lastStepIdx", -1)))
        context_tokens = int(state.get("contextTokens", existing.get("contextTokens", 0)))
        title = state.get("title", existing.get("title"))
        mcp_servers = state.get("mcp_servers", existing.get("mcp_servers", []))
        if "custom_agents" in state:
            custom_agents = state["custom_agents"]
        elif "customAgents" in state:
            custom_agents = state["customAgents"]
        else:
            custom_agents = existing.get("custom_agents", [])
        meta = state.get("meta", existing.get("meta", {}))
        auth_config = dict(state.get("auth_config", existing.get("auth_config", {})))
        if "agent" in state:
            if state["agent"]:
                auth_config["_agent"] = str(state["agent"])
            else:
                auth_config.pop("_agent", None)
        if "agentPrompt" in state:
            if state["agentPrompt"]:
                auth_config["_agent_prompt"] = str(state["agentPrompt"])
            else:
                auth_config.pop("_agent_prompt", None)
        if "agentTools" in state:
            if isinstance(state["agentTools"], list):
                auth_config["_agent_tools"] = list(state["agentTools"])
            else:
                auth_config.pop("_agent_tools", None)
        if "agentExcludedTools" in state:
            if isinstance(state["agentExcludedTools"], list) and state["agentExcludedTools"]:
                auth_config["_agent_excluded_tools"] = list(state["agentExcludedTools"])
            else:
                auth_config.pop("_agent_excluded_tools", None)
        if "agentAllowedTools" in state:
            if isinstance(state["agentAllowedTools"], list) and state["agentAllowedTools"]:
                auth_config["_agent_allowed_tools"] = list(state["agentAllowedTools"])
            else:
                auth_config.pop("_agent_allowed_tools", None)
        if "agentPermissions" in state:
            if isinstance(state["agentPermissions"], (dict, list)):
                auth_config["_agent_permissions"] = state["agentPermissions"]
            else:
                auth_config.pop("_agent_permissions", None)
        if "agentReadOnly" in state:
            if state["agentReadOnly"]:
                auth_config["_agent_read_only"] = True
            else:
                auth_config.pop("_agent_read_only", None)
        if "wire_mcp_servers" in state and isinstance(state["wire_mcp_servers"], list):
            auth_config["_wire_mcp_servers"] = list(state["wire_mcp_servers"])
        if "switchedModel" in state:
            if state["switchedModel"]:
                auth_config["_switched_model"] = str(state["switchedModel"])
            else:
                auth_config.pop("_switched_model", None)
        if "modelPinnedByUser" in state:
            if state["modelPinnedByUser"]:
                auth_config["_model_pinned_by_user"] = True
            else:
                auth_config.pop("_model_pinned_by_user", None)
        if "compactedSummary" in state:
            if state["compactedSummary"]:
                auth_config["_compacted_summary"] = str(state["compactedSummary"])
            else:
                auth_config.pop("_compacted_summary", None)
        if "reinjectAgentPrompt" in state:
            if state["reinjectAgentPrompt"]:
                auth_config["_reinject_agent_prompt"] = True
            else:
                auth_config.pop("_reinject_agent_prompt", None)
        if "policyPromptVersion" in state:
            policy_ver = int(state["policyPromptVersion"] or 0)
            if policy_ver > 0:
                auth_config["_policy_prompt_version"] = policy_ver
            else:
                auth_config.pop("_policy_prompt_version", None)
        if "additionalDirectories" in state:
            if isinstance(state["additionalDirectories"], list) and state["additionalDirectories"]:
                auth_config["_additional_directories"] = [
                    str(d) for d in state["additionalDirectories"] if str(d).strip()
                ]
            else:
                auth_config.pop("_additional_directories", None)
        if "contextPaths" in state:
            if isinstance(state["contextPaths"], list) and state["contextPaths"]:
                auth_config["_context_paths"] = [str(p) for p in state["contextPaths"]]
            else:
                auth_config.pop("_context_paths", None)
        if "knowledgeEntries" in state:
            if isinstance(state["knowledgeEntries"], list) and state["knowledgeEntries"]:
                auth_config["_knowledge_entries"] = list(state["knowledgeEntries"])
            else:
                auth_config.pop("_knowledge_entries", None)
        created_at = str(existing.get("createdAt") or now)

        with self._connect("upsert_session") as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, agy_conversation_id, cwd, mode, model, reasoning_effort,
                    cancelled, last_step_idx, context_tokens, title, mcp_servers_json,
                    custom_agents_json, meta_json, auth_config_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    agy_conversation_id = excluded.agy_conversation_id,
                    cwd = excluded.cwd,
                    mode = excluded.mode,
                    model = excluded.model,
                    reasoning_effort = excluded.reasoning_effort,
                    cancelled = excluded.cancelled,
                    last_step_idx = excluded.last_step_idx,
                    context_tokens = excluded.context_tokens,
                    title = excluded.title,
                    mcp_servers_json = excluded.mcp_servers_json,
                    custom_agents_json = excluded.custom_agents_json,
                    meta_json = excluded.meta_json,
                    auth_config_json = excluded.auth_config_json,
                    updated_at = excluded.updated_at
                """,
                (
                    sid,
                    agy_conv_id,
                    cwd,
                    mode,
                    model,
                    effort,
                    cancelled,
                    last_step_idx,
                    context_tokens,
                    title,
                    json.dumps(mcp_servers),
                    json.dumps(custom_agents),
                    json.dumps(meta),
                    json.dumps(auth_config),
                    created_at,
                    now,
                ),
            )
        loaded = self.get_session(sid)
        assert loaded is not None
        return loaded

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Fetch a single session by `session_id` from SQLite."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_session(row)

    def list_sessions(self, *, cwd: str | None = None) -> list[dict[str, Any]]:
        """Return persisted sessions ordered by `updated_at DESC`, optionally filtered by `cwd`."""
        with self._connect() as conn:
            if cwd is not None:
                rows = conn.execute(
                    "SELECT * FROM sessions WHERE cwd = ? ORDER BY updated_at DESC",
                    (cwd,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sessions ORDER BY updated_at DESC",
                ).fetchall()
        return [self._row_to_session(row) for row in rows]

    def delete_session(self, session_id: str) -> bool:
        """Delete `session_id` (and cascading steps/turns) from SQLite. Returns True if existed."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            return cur.rowcount > 0

    def append_session_turn(
        self,
        *,
        session_id: str,
        user_message_id: str,
        prompt_blocks: list[dict[str, Any]],
        assistant_text: str,
        turn_idx: int | None = None,
    ) -> int:
        """Append or upsert a completed turn in `session_turns` for `session/load` replay."""
        now = datetime.now(UTC).isoformat()
        blocks_json = json.dumps(prompt_blocks)
        with self._connect() as conn:
            if turn_idx is None:
                row = conn.execute(
                    "SELECT COALESCE(MAX(turn_idx), -1) + 1 AS next_idx "
                    "FROM session_turns WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                resolved_idx = int(row["next_idx"]) if row is not None else 0
            else:
                resolved_idx = int(turn_idx)
            conn.execute(
                """
                INSERT INTO session_turns (
                    session_id, turn_idx, user_message_id, prompt_blocks_json,
                    assistant_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, turn_idx) DO UPDATE SET
                    user_message_id = excluded.user_message_id,
                    prompt_blocks_json = excluded.prompt_blocks_json,
                    assistant_text = excluded.assistant_text,
                    created_at = excluded.created_at
                """,
                (session_id, resolved_idx, user_message_id, blocks_json, assistant_text, now),
            )
        return resolved_idx

    def get_session_turns(self, session_id: str) -> list[dict[str, Any]]:
        """Return persisted turns for `session_id` ordered by `turn_idx ASC`."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, turn_idx, user_message_id, prompt_blocks_json,
                       assistant_text, created_at
                FROM session_turns
                WHERE session_id = ?
                ORDER BY turn_idx ASC
                """,
                (session_id,),
            ).fetchall()
        return [
            {
                "session_id": str(row["session_id"]),
                "turn_idx": int(row["turn_idx"]),
                "user_message_id": str(row["user_message_id"]),
                "prompt_blocks": json.loads(row["prompt_blocks_json"] or "[]"),
                "assistant_text": str(row["assistant_text"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def clear_session_turns(self, session_id: str) -> int:
        """Delete all `session_turns` rows for `session_id` without removing the session."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM session_turns WHERE session_id = ?",
                (session_id,),
            )
            return cur.rowcount

    def revert_turns_from_message_id(self, session_id: str, message_id: str) -> int:
        """Delete all turns for `session_id` starting at the earliest turn matching `message_id`."""
        if not session_id or not message_id:
            return 0
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT MIN(turn_idx) AS target_idx
                FROM session_turns
                WHERE session_id = ? AND user_message_id = ?
                """,
                (session_id, message_id),
            ).fetchone()
            if row is None or row["target_idx"] is None:
                return 0
            target_idx = int(row["target_idx"])
            cur = conn.execute(
                "DELETE FROM session_turns WHERE session_id = ? AND turn_idx >= ?",
                (session_id, target_idx),
            )
            return cur.rowcount

    def upsert_step(
        self,
        *,
        session_id: str,
        idx: int,
        step_type: str,
        status: str,
        data: dict[str, Any] | str,
    ) -> None:
        """Persist or update a conversation step row in SQLite."""
        now = datetime.now(UTC).isoformat()
        serialized = data if isinstance(data, str) else json.dumps(data)
        step_ctx = 0
        if isinstance(data, dict) and isinstance(data.get("usage"), dict):
            usage_obj = data["usage"]
            step_ctx = (
                int(usage_obj.get("input_tokens", 0))
                + int(usage_obj.get("cache_read_tokens", 0))
                + int(usage_obj.get("output_tokens", 0))
            )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO steps (session_id, idx, step_type, status, data, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, idx) DO UPDATE SET
                    step_type = excluded.step_type,
                    status = excluded.status,
                    data = excluded.data,
                    updated_at = excluded.updated_at
                """,
                (session_id, idx, step_type, status, serialized, now),
            )
            if step_ctx > 0:
                conn.execute(
                    """
                    UPDATE sessions
                    SET last_step_idx = MAX(last_step_idx, ?),
                        context_tokens = ?,
                        updated_at = ?
                    WHERE session_id = ?
                    """,
                    (idx, step_ctx, now, session_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE sessions
                    SET last_step_idx = MAX(last_step_idx, ?), updated_at = ?
                    WHERE session_id = ?
                    """,
                    (idx, now, session_id),
                )

    def get_steps_since(self, session_id: str, *, after_idx: int = -1) -> list[dict[str, Any]]:
        """Query `steps` for `session_id` with `idx > after_idx` ordered by `idx ASC`."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT idx, step_type, status, data, updated_at
                FROM steps
                WHERE session_id = ? AND idx > ?
                ORDER BY idx ASC
                """,
                (session_id, after_idx),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            raw_data = row["data"]
            try:
                parsed_data = json.loads(raw_data)
            except json.JSONDecodeError:
                parsed_data = {"raw": raw_data}
            result.append(
                {
                    "idx": int(row["idx"]),
                    "step_type": str(row["step_type"]),
                    "status": str(row["status"]),
                    "data": parsed_data,
                    "updated_at": str(row["updated_at"]),
                }
            )
        return result

    def save_models(self, models: list[dict[str, str]]) -> None:
        """Replace cached models in the SQLite `models_cache` table."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM models_cache")
            for idx, m in enumerate(models):
                model_id = str(m.get("modelId") or m.get("id", ""))
                if not model_id:
                    continue
                name = str(m.get("name", model_id))
                desc = str(m.get("description", name))
                conn.execute(
                    """
                    INSERT INTO models_cache (model_id, name, description, sort_order, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (model_id, name, desc, idx, now),
                )

    def load_models(
        self,
        *,
        max_age_seconds: float | None = MODELS_CACHE_TTL_SECONDS,
    ) -> list[dict[str, str]]:
        """Load cached models from `models_cache` when within `max_age_seconds`."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT model_id, name, description, updated_at
                FROM models_cache
                ORDER BY sort_order ASC
                """
            ).fetchall()
        if not rows:
            return []
        if max_age_seconds is not None and _is_cache_timestamp_expired(
            rows[0]["updated_at"],
            max_age_seconds=max_age_seconds,
        ):
            return []
        return [
            {
                "modelId": str(r["model_id"]),
                "name": str(r["name"]),
                "description": str(r["description"]),
            }
            for r in rows
        ]

    def record_tokens(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_read_tokens: int = 0,
        thinking_tokens: int = 0,
        scope: str = "global",
    ) -> dict[str, int]:
        """Atomically increment cumulative token counts in SQLite `token_ledger`."""
        now = datetime.now(UTC).isoformat()
        added_total = input_tokens + output_tokens + cached_read_tokens + thinking_tokens
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO token_ledger (
                    scope, input_tokens, output_tokens, cached_read_tokens,
                    thinking_tokens, total_tokens, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope) DO UPDATE SET
                    input_tokens = token_ledger.input_tokens + excluded.input_tokens,
                    output_tokens = token_ledger.output_tokens + excluded.output_tokens,
                    cached_read_tokens = (
                        token_ledger.cached_read_tokens + excluded.cached_read_tokens
                    ),
                    thinking_tokens = token_ledger.thinking_tokens + excluded.thinking_tokens,
                    total_tokens = token_ledger.total_tokens + excluded.total_tokens,
                    updated_at = excluded.updated_at
                """,
                (
                    scope,
                    input_tokens,
                    output_tokens,
                    cached_read_tokens,
                    thinking_tokens,
                    added_total,
                    now,
                ),
            )
        return self.get_token_ledger(scope=scope)

    def count_sessions_silent(self) -> int:
        """Return persisted session count without emitting `sqlite.duration` metrics."""
        with self._connect("") as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM sessions").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def get_token_ledger(
        self,
        *,
        scope: str = "global",
        record_metric: bool = True,
    ) -> dict[str, int]:
        """Return cumulative token ledger for `scope` from SQLite."""
        with self._connect("get_token_ledger" if record_metric else "") as conn:
            row = conn.execute(
                """
                SELECT input_tokens, output_tokens, cached_read_tokens,
                       thinking_tokens, total_tokens
                FROM token_ledger
                WHERE scope = ?
                """,
                (scope,),
            ).fetchone()
        if row is None:
            return {
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_read_tokens": 0,
                "thinking_tokens": 0,
                "total_tokens": 0,
            }
        return {
            "input_tokens": int(row["input_tokens"]),
            "output_tokens": int(row["output_tokens"]),
            "cached_read_tokens": int(row["cached_read_tokens"]),
            "thinking_tokens": int(row["thinking_tokens"]),
            "total_tokens": int(row["total_tokens"]),
        }

    def set_kv(self, key: str, value: Any) -> None:
        """Persist a JSON-serializable value in `kv_state`."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_state (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), now),
            )

    def get_kv(self, key: str) -> Any:
        """Retrieve a JSON value from `kv_state`, or `None` if absent."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM kv_state WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["value_json"])

    def delete_kv(self, key: str) -> bool:
        """Delete `key` from `kv_state` if present; return True if a row was removed."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM kv_state WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return False
            cur = conn.execute("DELETE FROM kv_state WHERE key = ?", (key,))
            return cur.rowcount > 0

    @property
    def oauth_prompt_lock_path(self) -> Path:
        """Return the cross-process lock file path guarding interactive OAuth browser prompts."""
        return self._db_path.parent / _OAUTH_PROMPT_LOCK_FILENAME

    @contextlib.contextmanager
    def oauth_prompt_lock(self) -> Generator[bool]:
        """Acquire a non-blocking cross-process lock for interactive OAuth prompts."""
        lock_path = self.oauth_prompt_lock_path
        acquired, fd = _try_acquire_file_lock(lock_path)
        try:
            yield acquired
        finally:
            if acquired:
                _release_file_lock(fd, lock_path)

    def is_oauth_prompt_locked(self) -> bool:
        """Return True if another process or client currently holds `oauth_prompt.lock`."""
        if not self.oauth_prompt_lock_path.exists():
            return False
        with self.oauth_prompt_lock() as acquired:
            return not acquired

    def save_auth_latch(
        self,
        *,
        reason: str,
        pid: int | None = None,
    ) -> dict[str, Any]:
        """Persist a cross-process auth-failure latch in `kv_state`."""
        payload: dict[str, Any] = {
            "failed_at": datetime.now(UTC).isoformat(),
            "reason": str(reason).strip(),
            "pid": int(pid) if pid is not None else os.getpid(),
        }
        self.set_kv(_OAUTH_INTERACTIVE_LATCH_KV_KEY, payload)
        return payload

    def load_auth_latch(self) -> dict[str, Any] | None:
        """Return the persisted cross-process auth-failure latch if active, else `None`."""
        raw = self.get_kv(_OAUTH_INTERACTIVE_LATCH_KV_KEY)
        if not isinstance(raw, Mapping):
            return None
        return dict(raw)

    def clear_auth_latch(self) -> bool:
        """Clear any persisted cross-process auth-failure latch from `kv_state`."""
        return self.delete_kv(_OAUTH_INTERACTIVE_LATCH_KV_KEY)

    def save_tier(self, tier: Mapping[str, Any] | None) -> dict[str, str] | None:
        """Persist normalized Antigravity plan tier metadata in `kv_state`."""
        if not isinstance(tier, Mapping):
            return None
        tier_id = str(tier.get("id") or "").strip()
        if not tier_id:
            return None
        normalized = {
            "id": tier_id,
            "name": str(tier.get("name") or "").strip(),
            "upgradeUri": str(tier.get("upgradeUri") or "").strip(),
        }
        self.set_kv(
            _ACCOUNT_TIER_KV_KEY,
            {
                **normalized,
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )
        return normalized

    def load_tier(
        self,
        *,
        max_age_seconds: float | None = TIER_CACHE_TTL_SECONDS,
    ) -> dict[str, str] | None:
        """Load cached Antigravity plan tier from `kv_state` when within `max_age_seconds`."""
        raw = self.get_kv(_ACCOUNT_TIER_KV_KEY)
        if not isinstance(raw, Mapping):
            return None
        tier_id = str(raw.get("id") or "").strip()
        if not tier_id:
            return None
        if max_age_seconds is not None and _is_cache_timestamp_expired(
            raw.get("updated_at"),
            max_age_seconds=max_age_seconds,
        ):
            return None
        return {
            "id": tier_id,
            "name": str(raw.get("name") or "").strip(),
            "upgradeUri": str(raw.get("upgradeUri") or "").strip(),
        }

    def save_quota_groups(
        self,
        groups: Sequence[Mapping[str, Any]] | None,
    ) -> list[dict[str, Any]] | None:
        """Persist non-empty Antigravity quota groups in `kv_state` for offline/wake fallback."""
        if not groups:
            return None
        normalized_groups: list[dict[str, Any]] = []
        bucket_count = 0
        for entry in groups:
            if not isinstance(entry, Mapping):
                continue
            raw_buckets = entry.get("buckets")
            if isinstance(raw_buckets, list):
                buckets = [dict(b) for b in raw_buckets if isinstance(b, Mapping)]
                bucket_count += len(buckets)
                group_name = str(entry.get("group") or entry.get("name") or "")
                normalized_groups.append({"group": group_name, "buckets": buckets})
            elif "remaining_fraction" in entry:
                bucket_count += 1
                normalized_groups.append(dict(entry))
        if bucket_count == 0:
            return None
        self.set_kv(
            _QUOTA_GROUPS_KV_KEY,
            {
                "groups": normalized_groups,
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )
        return normalized_groups

    def load_quota_groups(
        self,
        *,
        max_age_seconds: float | None = QUOTA_SNAPSHOT_TTL_SECONDS,
    ) -> list[dict[str, Any]] | None:
        """Load cached Antigravity quota groups when non-empty and within `max_age_seconds`."""
        raw = self.get_kv(_QUOTA_GROUPS_KV_KEY)
        if not isinstance(raw, Mapping):
            return None
        groups = raw.get("groups")
        if not isinstance(groups, list) or not groups:
            return None
        if max_age_seconds is not None and _is_cache_timestamp_expired(
            raw.get("updated_at"),
            max_age_seconds=max_age_seconds,
        ):
            return None
        return [dict(g) for g in groups if isinstance(g, Mapping)]

    def save_credits(
        self,
        credits: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Persist G1 remaining credit balance in `kv_state` for offline/wake fallback."""
        if not isinstance(credits, Mapping) or "remaining_credits" not in credits:
            return None
        normalized: dict[str, Any] = {
            "remaining_credits": int(credits.get("remaining_credits", 0)),
            "upgrade_uri": credits.get("upgrade_uri"),
        }
        self.set_kv(
            _QUOTA_CREDITS_KV_KEY,
            {
                **normalized,
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )
        return normalized

    def load_credits(
        self,
        *,
        max_age_seconds: float | None = QUOTA_SNAPSHOT_TTL_SECONDS,
    ) -> dict[str, Any] | None:
        """Load cached G1 credits when present and within `max_age_seconds`."""
        raw = self.get_kv(_QUOTA_CREDITS_KV_KEY)
        if not isinstance(raw, Mapping) or "remaining_credits" not in raw:
            return None
        if max_age_seconds is not None and _is_cache_timestamp_expired(
            raw.get("updated_at"),
            max_age_seconds=max_age_seconds,
        ):
            return None
        return {
            "remaining_credits": int(raw.get("remaining_credits", 0)),
            "upgrade_uri": raw.get("upgrade_uri"),
        }

    def save_quota_burn_state(self, burn_state: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """Persist non-resetting quota burn baselines and 5h/7d ratio accumulators in `kv_state`."""
        if not isinstance(burn_state, Mapping):
            return None
        payload = {
            "baselines": dict(burn_state.get("baselines", {}))
            if isinstance(burn_state.get("baselines"), Mapping)
            else {},
            "ratios": dict(burn_state.get("ratios", {}))
            if isinstance(burn_state.get("ratios"), Mapping)
            else {},
            "last_models": dict(burn_state.get("last_models", {}))
            if isinstance(burn_state.get("last_models"), Mapping)
            else {},
            "updated_at": datetime.now(UTC).isoformat(),
        }
        self.set_kv(_QUOTA_BURN_STATE_KV_KEY, payload)
        return payload

    def load_quota_burn_state(self) -> dict[str, Any] | None:
        """Load persisted quota burn baselines and empirical 5h/7d capacity ratios."""
        raw = self.get_kv(_QUOTA_BURN_STATE_KV_KEY)
        if not isinstance(raw, Mapping):
            return None
        return dict(raw)
