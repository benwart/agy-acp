"""Unit tests for QuotaProvider and QuotaTracker 5h/7d buckets, credits, and KiroCrew formatting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agy_acp.logic.quota_tracker import QuotaTracker
from agy_acp.providers.quota_provider import QuotaProvider


class _StubSlashRunner:
    """Test double returning `/usage` and `/credits` JSON payloads via `run_slash_command`."""

    async def run_slash_command(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float = 30.0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        _ = (cwd, timeout, session_id)
        if command.lstrip("/") == "usage":
            return {
                "conversation_id": "",
                "status": "SUCCESS",
                "command": {
                    "name": "usage",
                    "data": {
                        "groups": [
                            {
                                "name": "Gemini Models",
                                "buckets": [
                                    {
                                        "id": "gemini-5h",
                                        "name": "Five Hour Limit Remaining",
                                        "window": "5h",
                                        "remaining_fraction": 0.95,
                                        "reset_time": "2026-10-24T07:52:04Z",
                                    },
                                    {
                                        "id": "gemini-weekly",
                                        "name": "Weekly Limit Remaining",
                                        "window": "weekly",
                                        "remaining_fraction": 0.39,
                                        "reset_time": "2026-10-24T12:34:28Z",
                                    },
                                ],
                            },
                            {
                                "name": "Claude and GPT models",
                                "buckets": [
                                    {
                                        "id": "claude-gpt-5h",
                                        "name": "Five Hour Limit Remaining",
                                        "window": "5h",
                                        "remaining_fraction": 0.80,
                                        "reset_time": "2026-10-24T07:52:04Z",
                                    },
                                    {
                                        "id": "claude-gpt-weekly",
                                        "name": "Weekly Limit Remaining",
                                        "window": "weekly",
                                        "remaining_fraction": 0.72,
                                        "reset_time": "2026-10-24T12:34:28Z",
                                    },
                                ],
                            },
                        ]
                    },
                },
            }
        if command.lstrip("/") == "credits":
            return {
                "conversation_id": "",
                "status": "SUCCESS",
                "command": {
                    "name": "credits",
                    "data": {
                        "remaining_credits": 1000,
                        "upgrade_uri": "https://one.google.com/ai",
                    },
                },
            }
        raise ValueError(f"Unexpected command: {command}")


def _make_tracker() -> QuotaTracker:
    return QuotaTracker(provider=QuotaProvider(cli_provider=_StubSlashRunner()))


async def test_five_hour_bucket_calculation() -> None:
    """Verify QuotaTracker.get_five_hour_quota returns 5h bucket structure."""
    tracker = _make_tracker()
    res = await tracker.get_five_hour_quota()
    assert res["window"] == "5h"
    assert len(res["buckets"]) >= 2
    first = res["buckets"][0]
    assert first["id"] == "gemini-5h"
    assert first["group"] == "Gemini Models"
    assert first["window"] == "5h"
    assert first["remaining_fraction"] == 0.95
    assert first["remaining_percent"] == 95.0
    assert first["used_percent"] == 5.0
    assert "reset_time" in first

    filtered = await tracker.get_five_hour_quota(group="Gemini Models")
    assert len(filtered["buckets"]) == 1
    assert filtered["buckets"][0]["group"] == "Gemini Models"


async def test_seven_day_bucket_calculation() -> None:
    """Verify QuotaTracker.get_seven_day_quota returns 7d bucket structure."""
    tracker = _make_tracker()
    res = await tracker.get_seven_day_quota()
    assert res["window"] == "7d"
    assert len(res["buckets"]) >= 2
    first = res["buckets"][0]
    assert first["id"] == "gemini-weekly"
    assert first["group"] == "Gemini Models"
    assert first["window"] == "7d"
    assert first["remaining_fraction"] == 0.39
    assert first["remaining_percent"] == 39.0
    assert first["used_percent"] == 61.0
    assert "reset_time" in first

    filtered = await tracker.get_seven_day_quota(group="Gemini Models")
    assert len(filtered["buckets"]) == 1
    assert filtered["buckets"][0]["group"] == "Gemini Models"


async def test_combined_quota_and_token_ledger() -> None:
    """Verify QuotaTracker.get_unified_status and get_credits_and_tokens."""
    tracker = _make_tracker()
    tracker.record_token_usage(
        input_tokens=120,
        output_tokens=30,
        cached_read_tokens=40,
        thinking_tokens=10,
    )
    credits_and_tokens = await tracker.get_credits_and_tokens()
    assert credits_and_tokens["remaining_credits"] == 1000
    assert credits_and_tokens["upgrade_uri"] == "https://one.google.com/ai"
    assert credits_and_tokens["token_usage"] == {
        "input_tokens": 120,
        "output_tokens": 30,
        "cached_read_tokens": 40,
        "thinking_tokens": 10,
        "total_tokens": 200,
    }

    status = await tracker.get_unified_status()
    assert "five_hour" in status
    assert "seven_day" in status
    assert "credits" in status
    assert status["token_usage"]["total_tokens"] == 200


async def test_format_kirocrew_usage_and_slash_response() -> None:
    """Verify QuotaTracker builds KiroCrew wire notifications and slash command Markdown."""
    tracker = _make_tracker()
    updates = await tracker.build_kirocrew_wire_updates(
        session_id="s" * 36,
        model_id="gemini-3.8-flash",
        input_tokens=1000,
        output_tokens=250,
    )
    assert len(updates) == 2
    assert updates[0]["method"] == "session/update"
    assert updates[0]["params"]["update"]["sessionUpdate"] == "usage_update"
    assert updates[0]["params"]["update"]["used"] == 0
    assert updates[0]["params"]["update"]["size"] == 1000000
    assert updates[1]["method"] == "_kiro.dev/metadata"
    assert updates[1]["params"]["modelId"] == "gemini-3.8-flash"
    assert updates[1]["params"]["meteringUsage"] == [
        {"unit": "credit", "unitPlural": "credits", "value": 0.0}
    ]
    assert "five_hour" in updates[1]["params"]["_meta"]["quota"]
    assert "seven_day" in updates[1]["params"]["_meta"]["quota"]

    class _DroppingQuotaProvider(QuotaProvider):
        def __init__(self) -> None:
            super().__init__()
            self.fractions = [0.95, 0.94]

        async def fetch_quota_groups(self) -> list[dict[str, Any]]:
            frac = self.fractions.pop(0) if self.fractions else 0.94
            return [
                {
                    "group": "Gemini Models",
                    "buckets": [
                        {
                            "id": "gemini-5h",
                            "group": "Gemini Models",
                            "name": "Five Hour Limit Remaining",
                            "window": "5h",
                            "remaining_fraction": frac,
                            "reset_time": "2026-10-24T07:52:04Z",
                        }
                    ],
                }
            ]

        async def fetch_credits(self) -> dict[str, Any]:
            return {"remaining_credits": 0, "upgrade_uri": "https://one.google.com/ai"}

    dropping_tracker = QuotaTracker(provider=_DroppingQuotaProvider())
    first_turn = await dropping_tracker.build_kirocrew_wire_updates(
        session_id="sess-metering",
        model_id="gemini-3.8-flash",
        input_tokens=100,
        output_tokens=50,
    )
    second_turn = await dropping_tracker.build_kirocrew_wire_updates(
        session_id="sess-metering",
        model_id="gemini-3.8-flash",
        input_tokens=100,
        output_tokens=50,
    )
    assert first_turn[1]["params"]["meteringUsage"] == [
        {"unit": "credit", "unitPlural": "credits", "value": 0.0}
    ]
    assert second_turn[1]["params"]["meteringUsage"] == [
        {"unit": "credit", "unitPlural": "credits", "value": 2.0}
    ]

    md = await tracker.format_slash_command_response("/quota")
    assert "5h" in md and "Five Hour" in md
    assert "7d" in md and "Weekly" in md
    assert "1250" in md

    class _ExhaustedQuotaProvider(QuotaProvider):
        async def fetch_quota_groups(self) -> list[dict[str, Any]]:
            return [
                {
                    "group": "Gemini Models",
                    "buckets": [
                        {
                            "id": "gemini-5h",
                            "group": "Gemini Models",
                            "name": "Five Hour Limit Remaining",
                            "window": "5h",
                            "remaining_fraction": 0.0,
                            "reset_time": "2026-10-24T07:52:04Z",
                        }
                    ],
                }
            ]

        async def fetch_credits(self) -> dict[str, Any]:
            return {"remaining_credits": 0, "upgrade_uri": "https://antigravity.google/g1-upgrade"}

    exhausted_tracker = QuotaTracker(provider=_ExhaustedQuotaProvider())
    exhausted_updates = await exhausted_tracker.build_kirocrew_wire_updates(
        session_id="s" * 36,
        model_id="gemini-3.8-flash",
        input_tokens=10,
        output_tokens=5,
    )
    assert len(exhausted_updates) == 3
    assert exhausted_updates[2]["method"] == "_kiro.dev/error/rate_limit"


async def test_rich_status_progress_bars_colors_grouping_and_trend() -> None:
    """Verify Rich quota status renders thin colored bars, 7d->5h grouping, and fixed trend."""
    from datetime import UTC, datetime
    from io import StringIO

    from rich.console import Console

    from agy_acp.commands.quota.status import (
        TREND_FIXED_WIDTH,
        build_quota_status_renderables,
        format_over_under_trend,
        format_reset_time,
        render_rich_quota_status,
        resolve_quota_bar_style,
    )

    # 1. Color rules: Gemini blue (red < 5%), other green (orange1 < 5%)
    assert resolve_quota_bar_style("Gemini Models", 95.0) == "blue"
    assert resolve_quota_bar_style("Gemini Models", 5.0) == "blue"
    assert resolve_quota_bar_style("Gemini Models", 4.9) == "red"
    assert resolve_quota_bar_style("Claude and GPT models", 80.0) == "green"
    assert resolve_quota_bar_style("Claude and GPT models", 5.0) == "green"
    assert resolve_quota_bar_style("Claude and GPT models", 4.9) == "orange1"

    # 2. Fixed-width over/under trend calculation relative to remaining time % of window
    now = datetime(2026, 10, 24, 12, 0, 0, tzinfo=UTC)
    assert format_reset_time("2026-10-28T21:41:00Z", now=now) == "in 4d 9h 41m"
    assert format_reset_time("2026-10-27T12:00:00Z", now=now) == "in 3d"
    assert format_reset_time("2026-10-24T14:30:00Z", now=now) == "in 2h 30m"
    assert format_reset_time("2026-10-24T12:00:45Z", now=now) == "in 45s"
    assert format_reset_time("2026-10-24T11:59:00Z", now=now) == "now"
    # 2.5 hours left in a 5h window => 50% time remaining
    reset_5h_half = "2026-10-24T14:30:00Z"
    over_str, over_style = format_over_under_trend(
        remaining_percent=75.0,
        window="5h",
        reset_time=reset_5h_half,
        now=now,
    )
    under_str, under_style = format_over_under_trend(
        remaining_percent=30.0,
        window="5h",
        reset_time=reset_5h_half,
        now=now,
    )
    even_str, _ = format_over_under_trend(
        remaining_percent=50.0,
        window="5h",
        reset_time=reset_5h_half,
        now=now,
    )
    assert len(over_str) == TREND_FIXED_WIDTH
    assert len(under_str) == TREND_FIXED_WIDTH
    assert len(even_str) == TREND_FIXED_WIDTH
    assert "OVER" in over_str and "+25.0%" in over_str
    assert "UNDER" in under_str and "-20.0%" in under_str
    assert over_style != under_style

    # 3. Grouping (Gemini then Claude/GPT), ordering (7d then 5h), and per-bucket low-quota color
    status_data = {
        "five_hour": {
            "window": "5h",
            "buckets": [
                {
                    "id": "gemini-5h",
                    "group": "Gemini Models",
                    "name": "Five Hour Limit Remaining",
                    "window": "5h",
                    "remaining_fraction": 0.03,
                    "remaining_percent": 3.0,
                    "used_percent": 97.0,
                    "reset_time": reset_5h_half,
                },
                {
                    "id": "3p-5h",
                    "group": "Claude and GPT models",
                    "name": "Five Hour Limit Remaining",
                    "window": "5h",
                    "remaining_fraction": 0.80,
                    "remaining_percent": 80.0,
                    "used_percent": 20.0,
                    "reset_time": reset_5h_half,
                },
            ],
        },
        "seven_day": {
            "window": "7d",
            "buckets": [
                {
                    "id": "gemini-weekly",
                    "group": "Gemini Models",
                    "name": "Weekly Limit Remaining",
                    "window": "7d",
                    "remaining_fraction": 0.90,
                    "remaining_percent": 90.0,
                    "used_percent": 10.0,
                    "reset_time": "2026-10-27T12:00:00Z",
                },
                {
                    "id": "3p-weekly",
                    "group": "Claude and GPT models",
                    "name": "Weekly Limit Remaining",
                    "window": "7d",
                    "remaining_fraction": 0.04,
                    "remaining_percent": 4.0,
                    "used_percent": 96.0,
                    "reset_time": "2026-10-27T12:00:00Z",
                },
            ],
        },
        "credits": {"remaining_credits": 500, "upgrade_uri": "https://one.google.com/ai"},
        "token_usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cached_read_tokens": 0,
            "thinking_tokens": 0,
            "total_tokens": 15,
        },
    }

    rows_meta = build_quota_status_renderables(status_data, now=now)
    assert [r["id"] for r in rows_meta] == [
        "gemini-weekly",
        "gemini-5h",
        "3p-weekly",
        "3p-5h",
    ]
    assert [r["bar"].complete_style for r in rows_meta] == [
        "blue",
        "red",
        "orange1",
        "green",
    ]

    buf = StringIO()
    console = Console(file=buf, width=120, force_terminal=True, color_system="truecolor")
    render_rich_quota_status(status_data, console=console, now=now)
    rendered = buf.getvalue()

    assert "━" in rendered
    gemini_pos = rendered.index("Gemini Models")
    claude_pos = rendered.index("Claude and GPT models")
    assert gemini_pos < claude_pos

    # Within Gemini group, Weekly (7d) appears before Five Hour (5h)
    gemini_weekly_pos = rendered.index("Weekly Limit Remaining", gemini_pos)
    gemini_5h_pos = rendered.index("Five Hour Limit Remaining", gemini_pos)
    assert gemini_weekly_pos < gemini_5h_pos < claude_pos

    # On each quota line, thin bar '━' precedes trend ('OVER'/'UNDER'), which precedes name
    for line in rendered.splitlines():
        if "Weekly Limit Remaining" in line or "Five Hour Limit Remaining" in line:
            bar_idx = line.index("━")
            trend_idx = line.index("OVER") if "OVER" in line else line.index("UNDER")
            name_idx = (
                line.index("Weekly Limit Remaining")
                if "Weekly Limit Remaining" in line
                else line.index("Five Hour Limit Remaining")
            )
            assert bar_idx < trend_idx < name_idx

    # Reset strings must be human-readable durations rather than raw ISO timestamps
    assert "resets in 3d" in rendered
    assert "resets in 2h 30m" in rendered
    assert "2026-10-27T12:00:00Z" not in rendered
    assert "2026-10-24T14:30:00Z" not in rendered


async def test_kiro_credit_conversion_picks_min_of_7d_and_5h_with_matching_reset() -> None:
    """Verify Option 1 credit conversion (7d=1000, 5h=200) picks min credits and its reset_time."""
    tracker = _make_tracker()

    # In _StubSlashRunner for Gemini:
    # 5h: 0.95 * 200 = 190.0 credits (resets 2026-10-24T07:52:04Z)
    # 7d: 0.39 * 1000 = 390.0 credits (resets 2026-10-24T12:34:28Z)
    # G1 overage: 1000 credits
    # Bottleneck is 5h (190.0 < 390.0) -> quota_credits=190.0, reset_time=5h reset_time
    five_hour = await tracker.get_five_hour_quota()
    seven_day = await tracker.get_seven_day_quota()
    eff_5h = tracker.calculate_effective_kiro_credits(
        five_hour["buckets"],
        seven_day["buckets"],
        model_id="gemini-3.7-pro",
        g1_overage_credits=0,
    )
    assert eff_5h["five_hour_credits"] == 190.0
    assert eff_5h["seven_day_credits"] == 390.0
    assert eff_5h["bottleneck_window"] == "5h"
    assert eff_5h["quota_credits"] == 190.0
    assert eff_5h["effective_credits"] == 190.0
    assert eff_5h["reset_time"] == "2026-10-24T07:52:04Z"

    # Now test when 7d is the bottleneck: 7d = 0.05 * 1000 = 50.0 vs 5h = 0.80 * 200 = 160.0
    eff_7d = tracker.calculate_effective_kiro_credits(
        [
            {
                "id": "gemini-5h",
                "group": "Gemini Models",
                "name": "Five Hour Limit Remaining",
                "window": "5h",
                "remaining_fraction": 0.80,
                "remaining_credits": 160.0,
                "credit_capacity": 200.0,
                "reset_time": "2026-10-24T14:30:00Z",
            }
        ],
        [
            {
                "id": "gemini-weekly",
                "group": "Gemini Models",
                "name": "Weekly Limit Remaining",
                "window": "7d",
                "remaining_fraction": 0.05,
                "remaining_credits": 50.0,
                "credit_capacity": 1000.0,
                "reset_time": "2026-10-27T12:00:00Z",
            }
        ],
        model_id="gemini-3.7-pro",
        g1_overage_credits=25,
    )
    assert eff_7d["five_hour_credits"] == 160.0
    assert eff_7d["seven_day_credits"] == 50.0
    assert eff_7d["bottleneck_window"] == "7d"
    assert eff_7d["quota_credits"] == 50.0
    assert eff_7d["effective_credits"] == 75.0
    assert eff_7d["reset_time"] == "2026-10-27T12:00:00Z"

    # Verify _kiro.dev/metadata wire payload includes creditsResetTime and converted credits
    updates = await tracker.build_kirocrew_wire_updates(
        session_id="s" * 36,
        model_id="gemini-3.7-pro",
        input_tokens=100,
        output_tokens=50,
    )
    meta_params = updates[1]["params"]
    assert meta_params["credits"] == 1190.0  # 190.0 quota_credits + 1000 G1 overage in stub
    assert meta_params["quotaCredits"] == 190.0
    assert meta_params["creditsBottleneckWindow"] == "5h"
    assert meta_params["creditsResetTime"] == "2026-10-24T07:52:04Z"


async def test_context_usage_reflects_active_session_context_not_global_ledger_and_compacts(
    tmp_path: Any,
) -> None:
    """Verify wire context usage uses current session context_tokens, not global lifetime total."""
    from agy_acp.providers.state_store import SqliteStateStoreProvider

    store = SqliteStateStoreProvider(tmp_path / "state.db")
    # Seed 8.13M global historical tokens from prior sessions/tool loops
    store.record_tokens(
        input_tokens=911_566,
        output_tokens=36_221,
        cached_read_tokens=7_167_559,
        thinking_tokens=15_532,
    )
    tracker = QuotaTracker(
        provider=QuotaProvider(cli_provider=_StubSlashRunner()),
        state_store=store,
    )

    # Short session turn with multi-step billed tokens vs actual active context window (24,311)
    updates = await tracker.build_kirocrew_wire_updates(
        session_id="session-short-1",
        model_id="gemini-4-argon-medium",
        input_tokens=148_431,
        output_tokens=6_399,
        cached_read_tokens=1_277_177,
        thinking_tokens=500,
        context_tokens=24_311,
    )
    usage_update = updates[0]["params"]["update"]
    meta_params = updates[1]["params"]
    assert usage_update["used"] == 24_311
    assert meta_params["contextUsagePercentage"] == 2.4311

    # Subsequent /compact turn shrinks active context window to 3,200 tokens
    compact_updates = await tracker.build_kirocrew_wire_updates(
        session_id="session-short-1",
        model_id="gemini-4-argon-medium",
        input_tokens=10,
        output_tokens=50,
        context_tokens=3_200,
    )
    assert compact_updates[0]["params"]["update"]["used"] == 3_200
    assert compact_updates[1]["params"]["contextUsagePercentage"] == 0.32


async def test_slash_command_renders_local_reset_time_and_countdown() -> None:
    """Verify /usage formats UTC reset_time into local wall-clock time plus countdown."""
    from datetime import UTC, datetime
    from zoneinfo import ZoneInfo

    from agy_acp.logic.quota_tracker import format_local_reset_date, format_local_reset_time

    pacific = ZoneInfo("America/Los_Angeles")
    now = datetime(2026, 11, 4, 3, 21, 14, tzinfo=UTC)

    # Arrange / Act / Assert for evening PST crossing UTC midnight (2026-11-04T06:21:14Z -> Nov 3)
    formatted = format_local_reset_time(
        "2026-11-04T06:21:14Z",
        now=now,
        local_tz=pacific,
    )
    assert formatted == "2026-11-03 10:21 PM PST (in 3h)"
    assert format_local_reset_date("2026-11-04T06:21:14Z", local_tz=pacific) == "2026-11-03"
    assert format_local_reset_time("", now=now, local_tz=pacific) == "unknown"
    assert (
        format_local_reset_time("not-a-timestamp", now=now, local_tz=pacific) == "not-a-timestamp"
    )

    # Arrange / Act / Assert for QuotaTracker.format_slash_command_response("/usage")
    tracker = _make_tracker()
    oct_now = datetime(2026, 10, 24, 5, 22, 4, tzinfo=UTC)
    md = await tracker.format_slash_command_response(
        "/usage",
        now=oct_now,
        local_tz=pacific,
    )
    assert "2026-10-24 12:52 AM PDT (in 2h 30m)" in md
    assert "2026-10-24 5:34 AM PDT (in 7h 12m)" in md
    assert "2026-10-24T07:52:04Z" not in md
    assert "2026-10-24T12:34:28Z" not in md


async def test_turn_telemetry_dataclass_delta_credits_and_rate_limit() -> None:
    """Verify frozen TurnTelemetry encapsulates context, credit deltas, metadata, and rate limit."""
    from dataclasses import FrozenInstanceError

    import pytest

    from agy_acp.logic.quota_tracker import TurnTelemetry

    fractions = [0.95, 0.85, 0.0]

    class _DynamicQuotaProvider(QuotaProvider):
        def __init__(self) -> None:
            super().__init__(cli_provider=_StubSlashRunner())
            self._idx = 0

        async def fetch_quota_groups(self) -> list[dict[str, Any]]:
            frac = fractions[min(self._idx, len(fractions) - 1)]
            return [
                {
                    "group": "Gemini Models",
                    "buckets": [
                        {
                            "id": "gemini-5h",
                            "name": "Five Hour Limit Remaining",
                            "window": "5h",
                            "remaining_fraction": frac,
                            "reset_time": "2026-10-24T07:52:04Z",
                        },
                        {
                            "id": "gemini-weekly",
                            "name": "Weekly Limit Remaining",
                            "window": "weekly",
                            "remaining_fraction": 0.50,
                            "reset_time": "2026-10-27T12:00:00Z",
                        },
                    ],
                }
            ]

        async def fetch_credits(self) -> dict[str, Any]:
            return {"remaining_credits": 0, "upgrade_uri": "https://one.google.com/ai"}

    dyn_provider = _DynamicQuotaProvider()
    tracker = QuotaTracker(provider=dyn_provider)

    # Turn 1: baseline effective_credits = 190.0 -> delta_credits = 0.0
    t1 = await tracker.build_turn_telemetry(
        session_id="sess-telemetry-1",
        model_id="gemini-3.1-pro-high",
        input_tokens=1_200,
        output_tokens=300,
        cached_read_tokens=500,
        thinking_tokens=100,
        context_tokens=25_000,
    )
    assert isinstance(t1, TurnTelemetry)
    with pytest.raises(FrozenInstanceError):
        t1.delta_credits = 99.0  # ty: ignore[invalid-assignment]

    assert t1.session_id == "sess-telemetry-1"
    assert t1.model_id == "gemini-3.1-pro-high"
    assert t1.input_tokens == 1_200
    assert t1.output_tokens == 300
    assert t1.cached_read_tokens == 500
    assert t1.thinking_tokens == 100
    assert t1.context_tokens == 25_000
    assert t1.context_window == QuotaTracker.CONTEXT_WINDOW_SIZE
    assert t1.context_usage_pct == 2.5
    assert t1.delta_credits == 0.0
    assert t1.metering_usage == [{"unit": "credit", "unitPlural": "credits", "value": 0.0}]
    assert t1.metadata_params["sessionId"] == "sess-telemetry-1"
    assert t1.metadata_params["contextUsagePercentage"] == 2.5
    assert t1.metadata_params["credits"] == 190.0
    assert t1.usage_update_notification["params"]["update"]["used"] == 25_000
    assert t1.rate_limit_message is None
    assert t1.rate_limit_params is None

    # Turn 2: remaining_fraction drops 0.95 -> 0.85 (190.0 -> 170.0) -> delta_credits = 20.0
    dyn_provider._idx = 1
    t2 = await tracker.build_turn_telemetry(
        session_id="sess-telemetry-1",
        model_id="gemini-3.1-pro-high",
        input_tokens=800,
        output_tokens=200,
        context_tokens=30_000,
    )
    assert t2.delta_credits == 20.0
    assert t2.metering_usage == [{"unit": "credit", "unitPlural": "credits", "value": 20.0}]
    assert t2.metadata_params["meteringUsage"] == t2.metering_usage
    assert t2.context_usage_pct == 3.0
    assert t2.rate_limit_message is None

    # Turn 3: remaining_fraction drops to 0.0 -> rate_limit_message & rate_limit_params populated
    # Omitting context_tokens preserves last measured session occupancy (30_000), never turn sum.
    dyn_provider._idx = 2
    t3 = await tracker.build_turn_telemetry(
        session_id="sess-telemetry-1",
        model_id="gemini-3.1-pro-high",
        input_tokens=500,
        output_tokens=100,
    )
    assert t3.context_tokens == 30_000
    assert t3.delta_credits == 170.0
    assert t3.rate_limit_message == "Quota limit reached for one or more rolling windows."
    assert t3.rate_limit_params is not None
    assert t3.rate_limit_params["message"] == t3.rate_limit_message
    assert t3.rate_limit_params["resetTime"] == "2026-10-24T07:52:04Z"
    assert len(t3.rate_limit_params["exhaustedBuckets"]) == 1

    # Unmeasured multi-step session without context_tokens reports 0 rather than >100% turn sum.
    t4 = await tracker.build_turn_telemetry(
        session_id="sess-unmeasured",
        model_id="gemini-3.1-pro-high",
        input_tokens=391_156,
        output_tokens=22_121,
        cached_read_tokens=2_086_676,
    )
    assert t4.context_tokens == 0
    assert t4.context_usage_pct == 0.0


async def test_seed_session_baseline_single_usage_fetch_and_evict_session(tmp_path: Any) -> None:
    """Verify single /usage fetch per turn, Turn-1 delta via seed_session_baseline, and eviction."""
    from agy_acp.providers.state_store import SqliteStateStoreProvider

    class _CountingQuotaProvider(QuotaProvider):
        def __init__(self, fractions: list[float]) -> None:
            super().__init__()
            self._fractions = list(fractions)
            self.usage_calls = 0
            self.credits_calls = 0

        async def fetch_quota_groups(self) -> list[dict[str, Any]]:
            self.usage_calls += 1
            idx = min(self.usage_calls - 1, len(self._fractions) - 1)
            frac = self._fractions[idx]
            return [
                {
                    "group": "Gemini Models",
                    "buckets": [
                        {
                            "id": "gemini-5h",
                            "group": "Gemini Models",
                            "name": "Five Hour Limit Remaining",
                            "window": "5h",
                            "remaining_fraction": frac,
                            "reset_time": "2026-10-24T07:52:04Z",
                        },
                        {
                            "id": "gemini-weekly",
                            "group": "Gemini Models",
                            "name": "Weekly Limit Remaining",
                            "window": "weekly",
                            "remaining_fraction": 0.80,
                            "reset_time": "2026-10-27T12:00:00Z",
                        },
                    ],
                }
            ]

        async def fetch_credits(self) -> dict[str, Any]:
            self.credits_calls += 1
            return {"remaining_credits": 0, "upgrade_uri": "https://one.google.com/ai"}

    # Pre-turn baseline = 0.95 (190.0 credits), post-Turn-1 = 0.94 (188.0 credits) -> delta = 2.0
    provider = _CountingQuotaProvider([0.95, 0.94, 0.90])
    state_dir = tmp_path / "private_state_dir"
    store = SqliteStateStoreProvider(state_dir / "state.db")
    assert (state_dir.stat().st_mode & 0o777) == 0o700
    assert ((state_dir / "state.db").stat().st_mode & 0o777) == 0o600

    tracker = QuotaTracker(provider=provider, state_store=store)

    await tracker.seed_session_baseline("sess-turn1", model_id="gemini-3.7-pro")
    assert provider.usage_calls == 1
    assert provider.credits_calls == 1

    # Second seed call for same session is a no-op
    await tracker.seed_session_baseline("sess-turn1", model_id="gemini-3.7-pro")
    assert provider.usage_calls == 1
    assert provider.credits_calls == 1

    t1 = await tracker.build_turn_telemetry(
        session_id="sess-turn1",
        model_id="gemini-3.7-pro",
        input_tokens=400,
        output_tokens=100,
        context_tokens=500,
    )
    # build_turn_telemetry must fetch /usage only ONCE (total usage_calls: 1 + 1 = 2)
    assert provider.usage_calls == 2
    assert provider.credits_calls == 2
    assert t1.delta_credits == 2.0
    assert t1.metering_usage == [{"unit": "credit", "unitPlural": "credits", "value": 2.0}]
    assert tracker.get_session_context_tokens("sess-turn1") == 500

    # Evicting deleted session clears in-memory tracking
    tracker.evict_session("sess-turn1")
    assert "sess-turn1" not in tracker._session_context_tokens
    assert "sess-turn1" not in tracker._last_session_effective_credits


async def test_run_agy_slash_json_and_quota_provider_decoupled_from_acp_client(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    """Verify `run_agy_slash_json` and `QuotaProvider()` work without importing `agy_acp_client`."""
    import ast
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import pytest

    import agy_acp.providers.quota_provider as qp_mod
    from agy_acp.providers.quota_provider import QuotaProvider, run_agy_slash_json

    # 1. Static check: quota_provider.py must NOT import AgyAcpClientProvider or agy_acp_client
    source = Path(qp_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules = [
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    ] + [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    assert not any("agy_acp_client" in mod for mod in imported_modules)

    # 2. Verify run_agy_slash_json builds flags, parses JSON / NDJSON, and raises on error
    fake_bin = tmp_path / "fake-agy"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    captured_calls: list[list[str]] = []

    async def _fake_run_process(args: list[str], **kwargs: Any) -> Any:
        _ = kwargs
        captured_calls.append(list(args))
        cmd_arg = args[-1]
        if cmd_arg == "/usage":
            payload = {
                "status": "SUCCESS",
                "command": {
                    "name": "usage",
                    "data": {
                        "groups": [
                            {
                                "name": "Gemini Models",
                                "buckets": [
                                    {
                                        "id": "gemini-5h",
                                        "name": "Five Hour Limit Remaining",
                                        "window": "5h",
                                        "remaining_fraction": 0.75,
                                        "reset_time": "2026-11-12T00:00:00Z",
                                    }
                                ],
                            }
                        ]
                    },
                },
            }
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(payload).encode("utf-8"),
                stderr=b"",
            )
        if cmd_arg == "/credits":
            ndjson = "banner line\n" + json.dumps(
                {
                    "result": {
                        "status": "SUCCESS",
                        "command": {
                            "name": "credits",
                            "data": {
                                "remaining_credits": 420,
                                "upgrade_uri": "https://one.google.com/ai",
                            },
                        },
                    }
                }
            )
            return SimpleNamespace(returncode=0, stdout=ndjson.encode("utf-8"), stderr=b"")
        return SimpleNamespace(returncode=2, stdout=b"", stderr=b"boom error")

    monkeypatch.setattr(qp_mod.anyio, "run_process", _fake_run_process)

    usage_res = await run_agy_slash_json("usage", agy_bin=fake_bin, cwd=str(tmp_path))
    assert usage_res["command"]["name"] == "usage"
    assert captured_calls[0] == [
        str(fake_bin),
        "--add-dir",
        str(tmp_path),
        "--output-format",
        "json",
        "-p",
        "/usage",
    ]

    with pytest.raises(RuntimeError, match="exited with code 2: boom error"):
        await run_agy_slash_json("/bad", agy_bin=fake_bin)

    # 3. QuotaProvider() with no cli_provider uses run_agy_slash_json directly
    monkeypatch.setenv("AGY_BIN", str(fake_bin))
    standalone_provider = QuotaProvider()
    groups = await standalone_provider.fetch_quota_groups()
    assert len(groups) == 1
    assert groups[0]["buckets"][0]["remaining_fraction"] == 0.75
    credits_info = await standalone_provider.fetch_credits()
    assert credits_info == {
        "remaining_credits": 420,
        "upgrade_uri": "https://one.google.com/ai",
    }

    # 4. Duck-typed cli_provider (not inheriting AgyAcpClientProvider) still works
    class _DuckCli:
        async def run_slash_command(self, command: str) -> dict[str, Any]:
            return {
                "command": {
                    "name": command.lstrip("/"),
                    "data": {"remaining_credits": 77, "upgrade_uri": None},
                }
            }

    duck_provider = QuotaProvider(cli_provider=_DuckCli())
    assert await duck_provider.fetch_credits() == {
        "remaining_credits": 77,
        "upgrade_uri": None,
    }


def test_state_store_save_and_load_tier_with_ttl(tmp_path: Any) -> None:
    """Verify `SqliteStateStoreProvider` persists account tier with TTL and stale fallback."""
    from datetime import timedelta

    from agy_acp.providers.state_store import TIER_CACHE_TTL_SECONDS, SqliteStateStoreProvider

    store = SqliteStateStoreProvider(tmp_path / "state.db")
    assert store.load_tier() is None

    store.save_tier({"id": "g1-ultra-tier", "name": "Google AI Ultra", "upgradeUri": ""})
    loaded = store.load_tier()
    assert loaded == {
        "id": "g1-ultra-tier",
        "name": "Google AI Ultra",
        "upgradeUri": "",
    }

    # Ignoring empty/invalid tier payloads preserves prior valid cache
    store.save_tier({})
    assert store.load_tier() == loaded

    # Expire cached timestamp beyond TIER_CACHE_TTL_SECONDS using deterministic clock
    from freezegun import freeze_time

    with freeze_time("2026-11-15T12:00:00Z") as frozen_clock:
        store.save_tier(loaded)
        frozen_clock.tick(timedelta(seconds=TIER_CACHE_TTL_SECONDS + 60))
        assert store.load_tier() is None
        assert store.load_tier(max_age_seconds=None) == loaded


def test_resolve_plan_credit_spec_all_tiers_and_fallback() -> None:
    """Verify tier-to-credit capacity table across Free, Plus, Pro, Ultra 5x, and Ultra 20x."""
    from agy_acp.logic.quota_tracker import resolve_plan_credit_spec

    ultra_20x = resolve_plan_credit_spec({"id": "g1-ultra-tier", "name": "Google AI Ultra"})
    assert ultra_20x.tier_id == "g1-ultra-tier"
    assert ultra_20x.weekly_capacity == 4_000.0
    assert ultra_20x.five_hour_capacity == 800.0

    enum_style = resolve_plan_credit_spec("G1_ULTRA_TIER")
    assert enum_style.weekly_capacity == 4_000.0
    assert enum_style.five_hour_capacity == 800.0

    ultra_5x = resolve_plan_credit_spec({"id": "g1-ultra-lite-tier", "name": "Google AI Ultra"})
    assert ultra_5x.weekly_capacity == 1_000.0
    assert ultra_5x.five_hour_capacity == 200.0

    pro = resolve_plan_credit_spec("g1-pro-tier")
    assert pro.weekly_capacity == 200.0
    assert pro.five_hour_capacity == 40.0

    plus = resolve_plan_credit_spec("g1-plus-tier")
    assert plus.weekly_capacity == 100.0
    assert plus.five_hour_capacity == 20.0

    free = resolve_plan_credit_spec("free-tier")
    assert free.weekly_capacity == 40.0
    assert free.five_hour_capacity == 8.0

    fallback_none = resolve_plan_credit_spec(None)
    assert fallback_none.weekly_capacity == 1_000.0
    assert fallback_none.five_hour_capacity == 200.0

    fallback_unknown = resolve_plan_credit_spec({"id": "mystery-enterprise-tier"})
    assert fallback_unknown.weekly_capacity == 1_000.0
    assert fallback_unknown.five_hour_capacity == 200.0


async def test_quota_tracker_scales_credits_and_deltas_by_ultra_20x_tier(tmp_path: Any) -> None:
    """Verify `g1-ultra-tier` scales 7d/5h capacities to 4000/800 across status and wire."""
    from agy_acp.providers.state_store import SqliteStateStoreProvider

    class _UltraDroppingProvider(QuotaProvider):
        def __init__(self) -> None:
            super().__init__(cli_provider=_StubSlashRunner())
            self.fractions = [0.95, 0.94]
            self.tier_calls = 0

        async def fetch_quota_groups(self) -> list[dict[str, Any]]:
            frac = self.fractions.pop(0) if self.fractions else 0.94
            return [
                {
                    "group": "Gemini Models",
                    "buckets": [
                        {
                            "id": "gemini-5h",
                            "group": "Gemini Models",
                            "name": "Five Hour Limit Remaining",
                            "window": "5h",
                            "remaining_fraction": frac,
                            "reset_time": "2026-10-24T07:52:04Z",
                        },
                        {
                            "id": "gemini-weekly",
                            "group": "Gemini Models",
                            "name": "Weekly Limit Remaining",
                            "window": "weekly",
                            "remaining_fraction": 0.39,
                            "reset_time": "2026-10-24T12:34:28Z",
                        },
                    ],
                }
            ]

        async def fetch_credits(self) -> dict[str, Any]:
            return {"remaining_credits": 0, "upgrade_uri": ""}

        async def fetch_tier(self) -> dict[str, str] | None:
            self.tier_calls += 1
            return {"id": "g1-ultra-tier", "name": "Google AI Ultra", "upgradeUri": ""}

    store = SqliteStateStoreProvider(tmp_path / "state.db")
    provider = _UltraDroppingProvider()
    tracker = QuotaTracker(provider=provider, state_store=store)

    # First call resolves tier via provider.fetch_tier() and persists to state_store
    await tracker.seed_session_baseline("sess-ultra", model_id="gemini-3.7-pro")
    assert provider.tier_calls == 1
    assert store.load_tier() == {
        "id": "g1-ultra-tier",
        "name": "Google AI Ultra",
        "upgradeUri": "",
    }
    # 0.95 * 800 = 760.0 vs 0.39 * 4000 = 1560.0 -> 5h bottleneck = 760.0
    assert tracker._last_session_effective_credits["sess-ultra"] == 760.0

    # Turn 1 drops 0.95 -> 0.94 (760.0 -> 752.0 => delta_credits = 8.0, zero extra fetch_tier calls)
    telemetry = await tracker.build_turn_telemetry(
        session_id="sess-ultra",
        model_id="gemini-3.7-pro",
        input_tokens=500,
        output_tokens=100,
        context_tokens=600,
    )
    assert provider.tier_calls == 1
    assert telemetry.delta_credits == 8.0
    assert telemetry.metadata_params["credits"] == 752.0
    assert telemetry.metadata_params["quotaCredits"] == 752.0
    assert telemetry.metadata_params["creditsCapacity"] == 800.0
    assert telemetry.metadata_params["creditsBottleneckWindow"] == "5h"
    assert telemetry.metadata_params["planTierId"] == "g1-ultra-tier"
    assert telemetry.metadata_params["planTierName"] == "Google AI Ultra"
    kiro_meta = telemetry.metadata_params["_meta"]["quota"]["kiro_credits"]
    assert kiro_meta["five_hour_credits"] == 752.0
    assert kiro_meta["seven_day_credits"] == 1_560.0
    assert kiro_meta["tier_id"] == "g1-ultra-tier"

    # Slash command Markdown includes plan tier & scaled Kiro credits
    md = await tracker.format_slash_command_response("/usage")
    assert "Google AI Ultra" in md
    assert "752.0 / 800" in md

    # Updating state_store tier mid-process immediately switches capacities without restart
    store.save_tier({"id": "g1-pro-tier", "name": "Google AI Pro", "upgradeUri": ""})
    status = await tracker.get_unified_status(group="Gemini Models")
    assert status["five_hour"]["buckets"][0]["credit_capacity"] == 40.0
    assert status["seven_day"]["buckets"][0]["credit_capacity"] == 200.0
    assert status["credits"]["kiro_credits"]["credit_capacity"] == 40.0


async def test_run_agy_acp_tier_json_and_quota_provider_fetch_tier(tmp_path: Any) -> None:
    """Verify `run_agy_acp_tier_json` probes `agy acp` without importing `agy_acp_client`."""
    import stat

    from agy_acp.providers.quota_provider import QuotaProvider, run_agy_acp_tier_json

    fake_acp = tmp_path / "fake-agy-tier"
    fake_acp.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    msg = json.loads(line)\n"
        "    mid = msg.get('id')\n"
        "    method = msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        caps = {'_meta': {'antigravity': {'tier': True}}}\n"
        "        res = {'jsonrpc': '2.0', 'id': mid, 'result': {\n"
        "            'protocolVersion': 1, 'agentCapabilities': caps\n"
        "        }}\n"
        "        sys.stdout.write(json.dumps(res) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    elif method == 'authenticate':\n"
        "        sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':mid,'result':{\n"
        "            '_meta': {'antigravity': {'tier': {\n"
        "                'id': 'g1-ultra-tier',\n"
        "                'name': 'Google AI Ultra',\n"
        "                'upgradeUri': '',\n"
        "            }}}\n"
        "        }}) + '\\n')\n"
        "        sys.stdout.flush()\n",
        encoding="utf-8",
    )
    fake_acp.chmod(fake_acp.stat().st_mode | stat.S_IEXEC)

    tier = await run_agy_acp_tier_json(agy_bin=fake_acp)
    assert tier == {
        "id": "g1-ultra-tier",
        "name": "Google AI Ultra",
        "upgradeUri": "",
    }

    standalone = QuotaProvider(agy_bin=fake_acp)
    assert await standalone.fetch_tier() == tier

    class _DuckWithTier:
        async def discover_tier(self) -> dict[str, str]:
            return {"id": "g1-pro-tier", "name": "Google AI Pro", "upgradeUri": ""}

    assert await QuotaProvider(cli_provider=_DuckWithTier()).fetch_tier() == {
        "id": "g1-pro-tier",
        "name": "Google AI Pro",
        "upgradeUri": "",
    }


async def test_quota_tracker_falls_back_to_sqlite_snapshot_after_wake_failure(
    tmp_path: Any,
) -> None:
    """Verify `QuotaTracker` serves persisted SQLite quota/credits when post-wake fetches fail."""
    import pytest

    from agy_acp.providers.state_store import SqliteStateStoreProvider

    class _WakeOfflineProvider(QuotaProvider):
        async def fetch_quota_groups(self) -> list[dict[str, Any]]:
            raise RuntimeError("agy command '/usage' exited with code 1: network unreachable")

        async def fetch_credits(self) -> dict[str, Any]:
            raise TimeoutError("timed out waiting for /credits after sleep")

    class _EmptyWakeProvider(QuotaProvider):
        async def fetch_quota_groups(self) -> list[dict[str, Any]]:
            return []

        async def fetch_credits(self) -> dict[str, Any]:
            return {"remaining_credits": 1000, "upgrade_uri": "https://one.google.com/ai"}

    cold_store = SqliteStateStoreProvider(tmp_path / "cold.db")
    cold_tracker = QuotaTracker(provider=_WakeOfflineProvider(), state_store=cold_store)
    with pytest.raises(RuntimeError, match="network unreachable"):
        await cold_tracker.get_unified_status()

    # Seed SQLite snapshot via a healthy pre-sleep QuotaTracker instance
    warm_store = SqliteStateStoreProvider(tmp_path / "warm.db")
    warm_Store_tier = {"id": "g1-ultra-tier", "name": "Google AI Ultra", "upgradeUri": ""}
    warm_store.save_tier(warm_Store_tier)
    healthy_tracker = QuotaTracker(
        provider=QuotaProvider(cli_provider=_StubSlashRunner()),
        state_store=warm_store,
    )
    baseline = await healthy_tracker.get_unified_status()
    assert baseline["credits"]["kiro_credits"]["quota_credits"] == 760.0
    assert baseline["credits"]["remaining_credits"] == 1000

    # Simulate a fresh subprocess after wake-from-sleep while Wi-Fi is still reconnecting
    wake_tracker = QuotaTracker(provider=_WakeOfflineProvider(), state_store=warm_store)
    wake_status = await wake_tracker.get_unified_status()
    assert wake_status["five_hour"] == baseline["five_hour"]
    assert wake_status["seven_day"] == baseline["seven_day"]
    assert wake_status["credits"] == baseline["credits"]

    five_h = await wake_tracker.get_five_hour_quota(group="Gemini Models")
    assert len(five_h["buckets"]) == 1
    assert five_h["buckets"][0]["remaining_fraction"] == 0.95

    seven_d = await wake_tracker.get_seven_day_quota(group="Gemini Models")
    assert len(seven_d["buckets"]) == 1
    assert seven_d["buckets"][0]["remaining_fraction"] == 0.39

    credits_snap = await wake_tracker.get_credits_and_tokens(group="Gemini Models")
    assert credits_snap["remaining_credits"] == 1000
    assert credits_snap["kiro_credits"]["effective_credits"] == 1760.0

    telemetry = await wake_tracker.build_turn_telemetry(
        session_id="sess-after-wake",
        model_id="gemini-3.7-pro",
        input_tokens=100,
        output_tokens=25,
        context_tokens=500,
    )
    assert telemetry.metadata_params["credits"] == 1760.0
    assert telemetry.metadata_params["quotaCredits"] == 760.0

    md = await wake_tracker.format_slash_command_response("/usage")
    assert "95.0%" in md
    assert "1760.0 / 1800" in md

    # Degraded wake returning empty groups (exit 0) also preserves cached buckets instead of 0%
    empty_wake_tracker = QuotaTracker(provider=_EmptyWakeProvider(), state_store=warm_store)
    empty_wake_status = await empty_wake_tracker.get_unified_status()
    assert empty_wake_status["credits"]["kiro_credits"]["quota_credits"] == 760.0


async def test_nonblocking_turn_telemetry_conserves_background_credit_deltas(
    tmp_path: Any,
) -> None:
    """Verify `allow_network=False` never calls provider I/O and conserves background deltas."""
    import anyio

    from agy_acp.providers.state_store import SqliteStateStoreProvider

    class _CountingProvider(QuotaProvider):
        def __init__(self) -> None:
            super().__init__()
            self.usage_calls = 0
            self.credits_calls = 0
            self.tier_calls = 0
            self.fractions = [0.95, 0.94, 0.91]

        async def fetch_quota_groups(self) -> list[dict[str, Any]]:
            self.usage_calls += 1
            await anyio.sleep(0.01)
            frac = self.fractions.pop(0) if self.fractions else 0.91
            return [
                {
                    "group": "Gemini Models",
                    "buckets": [
                        {
                            "id": "gemini-5h",
                            "group": "Gemini Models",
                            "name": "Five Hour Limit Remaining",
                            "window": "5h",
                            "remaining_fraction": frac,
                            "reset_time": "2026-10-24T07:52:04Z",
                        },
                        {
                            "id": "gemini-weekly",
                            "group": "Gemini Models",
                            "name": "Weekly Limit Remaining",
                            "window": "weekly",
                            "remaining_fraction": 0.90,
                            "reset_time": "2026-10-24T12:34:28Z",
                        },
                    ],
                }
            ]

        async def fetch_credits(self) -> dict[str, Any]:
            self.credits_calls += 1
            await anyio.sleep(0.01)
            return {"remaining_credits": 0, "upgrade_uri": "https://one.google.com/ai"}

        async def fetch_tier(self) -> dict[str, str] | None:
            self.tier_calls += 1
            return {"id": "g1-ultra-tier", "name": "Google AI Ultra", "upgradeUri": ""}

    store = SqliteStateStoreProvider(tmp_path / "nonblocking.db")
    provider = _CountingProvider()
    tracker = QuotaTracker(provider=provider, state_store=store)

    # 1. Cold cache: non-blocking seed & telemetry make ZERO provider calls and don't poison 0.0
    assert tracker.seed_session_baseline_from_cache("sess-nb", model_id="gemini-3.7-pro") is False
    cold_tel = await tracker.build_turn_telemetry(
        session_id="sess-nb",
        model_id="gemini-3.7-pro",
        input_tokens=50,
        output_tokens=10,
        context_tokens=500,
        allow_network=False,
    )
    assert provider.usage_calls == 0
    assert provider.credits_calls == 0
    assert provider.tier_calls == 0
    assert cold_tel.delta_credits == 0.0
    assert "sess-nb" not in tracker._last_session_effective_credits

    # 2. Background refresh warms SQLite & seeds unseeded session (0.95 * 800 = 760.0)
    ok = await tracker.refresh_snapshot(seed_session_ids=("sess-nb",), model_id="gemini-3.7-pro")
    assert ok is True
    assert provider.usage_calls == 1
    assert provider.credits_calls == 1
    assert provider.tier_calls == 1
    assert tracker._last_session_effective_credits["sess-nb"] == 760.0

    # 3. Subsequent background refresh (0.94 * 800 = 752.0) updates cache WITHOUT overwriting 760.0
    async with anyio.create_task_group() as tg:
        tg.start_soon(tracker.refresh_snapshot)
        tg.start_soon(tracker.refresh_snapshot)
    assert tracker._last_session_effective_credits["sess-nb"] == 760.0

    # 4. Next non-blocking turn telemetry reads cached 752.0 (or 728.0 if trailing ran) with 0 I/O!
    calls_before = (provider.usage_calls, provider.credits_calls, provider.tier_calls)
    warm_tel = await tracker.build_turn_telemetry(
        session_id="sess-nb",
        model_id="gemini-3.7-pro",
        input_tokens=120,
        output_tokens=40,
        context_tokens=1200,
        allow_network=False,
    )
    assert (provider.usage_calls, provider.credits_calls, provider.tier_calls) == calls_before
    expected_now = float(warm_tel.metadata_params["credits"])
    assert expected_now in {752.0, 728.0}
    assert warm_tel.delta_credits == round(760.0 - expected_now, 4)
    assert warm_tel.metadata_params["planTierId"] == "g1-ultra-tier"
    assert tracker._last_session_effective_credits["sess-nb"] == expected_now


async def test_run_agy_slash_json_isolates_home_and_cleans_up_temp_dir(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    """Verify `run_agy_slash_json` isolates `HOME/.gemini/antigravity-cli` and cleans up."""
    import stat
    from pathlib import Path

    import pytest

    from agy_acp.providers.quota_provider import run_agy_slash_json

    fake_home = tmp_path / "real-home"
    (fake_home / "Library").mkdir(parents=True)
    (fake_home / ".config").mkdir(parents=True)
    (fake_home / ".gemini" / "config").mkdir(parents=True)
    (fake_home / ".gemini" / "GEMINI.md").write_text("# user rules\n", encoding="utf-8")
    (fake_home / ".gemini" / "antigravity-cli" / "conversations").mkdir(parents=True)
    real_db = fake_home / ".gemini" / "antigravity-cli" / "conversations" / "keep.db"
    real_db.write_text("do-not-touch", encoding="utf-8")
    (fake_home / ".gemini" / "antigravity").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))

    record_file = tmp_path / "slash_homes.txt"
    fake_bin = tmp_path / "fake-agy-home-check"
    fake_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "home = Path(os.environ['HOME'])\n"
        f"with open({str(record_file)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(str(home) + '\\n')\n"
        "if sys.argv[-1] == '/fail':\n"
        "    sys.stderr.write('simulated error\\n')\n"
        "    sys.exit(3)\n"
        "gemini = home / '.gemini'\n"
        "print(json.dumps({\n"
        "    'home': str(home),\n"
        "    'has_library': (home / 'Library').is_symlink(),\n"
        "    'has_config_dir': (home / '.config').is_symlink(),\n"
        "    'has_gemini_config': (gemini / 'config').is_symlink(),\n"
        "    'has_gemini_md': (gemini / 'GEMINI.md').is_symlink(),\n"
        "    'has_antigravity_cli': (gemini / 'antigravity-cli').exists()\n"
        "        or (gemini / 'antigravity-cli').is_symlink(),\n"
        "    'has_antigravity': (gemini / 'antigravity').exists()\n"
        "        or (gemini / 'antigravity').is_symlink(),\n"
        "}))\n",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    res = await run_agy_slash_json("/usage", agy_bin=fake_bin, cwd=str(tmp_path))
    assert res["home"] != str(fake_home)
    assert res["has_library"] is True
    assert res["has_config_dir"] is True
    assert res["has_gemini_config"] is True
    assert res["has_gemini_md"] is True
    assert res["has_antigravity_cli"] is False
    assert res["has_antigravity"] is False
    assert not Path(res["home"]).exists()
    assert real_db.read_text(encoding="utf-8") == "do-not-touch"

    with pytest.raises(RuntimeError, match="exited with code 3: simulated error"):
        await run_agy_slash_json("/fail", agy_bin=fake_bin)

    recorded_homes = [
        line.strip()
        for line in record_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(recorded_homes) == 2
    for isolated in recorded_homes:
        assert not Path(isolated).exists()


async def test_run_agy_acp_tier_json_isolates_gemini_dir_and_cleans_up(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    """Verify `run_agy_acp_tier_json` passes isolated `--gemini-dir` and cleans up on exit."""
    import stat
    from pathlib import Path

    from agy_acp.providers.quota_provider import run_agy_acp_tier_json

    fake_home = tmp_path / "real-home"
    (fake_home / ".gemini" / "config").mkdir(parents=True)
    (fake_home / ".gemini" / "antigravity-cli" / "conversations").mkdir(parents=True)
    (fake_home / ".gemini" / "antigravity").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))

    record_file = tmp_path / "tier_gemini_dirs.txt"
    fake_acp = tmp_path / "fake-agy-tier-isolated"
    fake_acp.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        "idx = argv.index('--gemini-dir')\n"
        "gdir = Path(argv[idx + 1])\n"
        "assert (gdir / 'config').is_symlink()\n"
        "assert not (gdir / 'antigravity-cli').exists()\n"
        "assert not (gdir / 'antigravity-cli').is_symlink()\n"
        "assert not (gdir / 'antigravity').exists()\n"
        "assert not (gdir / 'antigravity').is_symlink()\n"
        f"with open({str(record_file)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(str(gdir) + '\\n')\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    msg = json.loads(line)\n"
        "    mid = msg.get('id')\n"
        "    method = msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        res = {'jsonrpc': '2.0', 'id': mid, 'result': {\n"
        "            'protocolVersion': 1,\n"
        "            'agentCapabilities': {'_meta': {'antigravity': {'tier': True}}},\n"
        "        }}\n"
        "        sys.stdout.write(json.dumps(res) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    elif method == 'authenticate':\n"
        "        res = {'jsonrpc': '2.0', 'id': mid, 'result': {\n"
        "            '_meta': {'antigravity': {'tier': {\n"
        "                'id': 'g1-ultra-tier', 'name': 'Google AI Ultra', 'upgradeUri': '',\n"
        "            }}}\n"
        "        }}\n"
        "        sys.stdout.write(json.dumps(res) + '\\n')\n"
        "        sys.stdout.flush()\n",
        encoding="utf-8",
    )
    fake_acp.chmod(fake_acp.stat().st_mode | stat.S_IEXEC)

    tier = await run_agy_acp_tier_json(agy_bin=fake_acp)
    assert tier == {"id": "g1-ultra-tier", "name": "Google AI Ultra", "upgradeUri": ""}
    recorded = [
        line.strip()
        for line in record_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(recorded) == 1
    assert not Path(recorded[0]).exists()

    # Error path (missing binary / non-zero exit) also cleans up its temp dir
    failing_acp = tmp_path / "fake-agy-tier-fail"
    failing_acp.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "idx = sys.argv.index('--gemini-dir')\n"
        f"with open({str(record_file)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(sys.argv[idx + 1] + '\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    failing_acp.chmod(failing_acp.stat().st_mode | stat.S_IEXEC)
    assert await run_agy_acp_tier_json(agy_bin=failing_acp) is None
    recorded_after = [
        line.strip()
        for line in record_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(recorded_after) == 2
    assert not Path(recorded_after[1]).exists()


async def test_quota_and_tier_probes_suppress_interactive_browser_popups(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    """Verify quota/tier probes set `SSH_CONNECTION` so `agy` skips background browser OAuth."""
    import json
    import stat

    from agy_acp.providers.quota_provider import run_agy_acp_tier_json, run_agy_slash_json

    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    env_record = tmp_path / "probe-env.jsonl"

    fake_agy = tmp_path / "fake-agy-probe-env"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        f"with open({str(env_record)!r}, 'a', encoding='utf-8') as fh:\n"
        "    rec = {'argv': sys.argv[1:], 'ssh': os.environ.get('SSH_CONNECTION')}\n"
        "    fh.write(json.dumps(rec) + '\\n')\n"
        "if 'acp' in sys.argv:\n"
        "    for line in sys.stdin:\n"
        "        if not line.strip(): continue\n"
        "        msg = json.loads(line)\n"
        "        mid = msg.get('id')\n"
        "        method = msg.get('method')\n"
        "        if method == 'initialize':\n"
        "            res = {'jsonrpc': '2.0', 'id': mid, 'result': {\n"
        "                'protocolVersion': 1,\n"
        "                'agentCapabilities': {'_meta': {'antigravity': {'tier': True}}},\n"
        "            }}\n"
        "            sys.stdout.write(json.dumps(res) + '\\n')\n"
        "            sys.stdout.flush()\n"
        "        elif method == 'authenticate':\n"
        "            res = {'jsonrpc': '2.0', 'id': mid, 'result': {\n"
        "                '_meta': {'antigravity': {'tier': {\n"
        "                    'id': 'g1-ultra-tier', 'name': 'Google AI Ultra', 'upgradeUri': '',\n"
        "                }}}\n"
        "            }}\n"
        "            sys.stdout.write(json.dumps(res) + '\\n')\n"
        "            sys.stdout.flush()\n"
        "else:\n"
        "    out = {'status': 'SUCCESS', 'command': {'name': 'usage', 'data': {'groups': []}}}\n"
        "    print(json.dumps(out))\n",
        encoding="utf-8",
    )
    fake_agy.chmod(fake_agy.stat().st_mode | stat.S_IEXEC)

    await run_agy_slash_json("/usage", agy_bin=fake_agy)
    tier = await run_agy_acp_tier_json(agy_bin=fake_agy)
    assert tier == {"id": "g1-ultra-tier", "name": "Google AI Ultra", "upgradeUri": ""}

    records = [
        json.loads(line)
        for line in env_record.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 2
    assert records[0]["ssh"] == "agy-acp-noninteractive"
    assert records[1]["ssh"] == "agy-acp-noninteractive"


async def test_run_agy_acp_tier_json_skips_authenticate_when_latched_locked_or_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `quota_provider` skips `agy acp` tier auth when latched, locked, or opted out."""
    import stat

    from agy_acp.providers.quota_provider import QuotaProvider, run_agy_acp_tier_json
    from agy_acp.providers.state_store import SqliteStateStoreProvider

    invoked_marker = tmp_path / "tier_probe_invoked"
    fake_agy = tmp_path / "fake-agy-tier-guard"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        f"open({str(invoked_marker)!r}, 'a', encoding='utf-8').write('called\\n')\n",
        encoding="utf-8",
    )
    fake_agy.chmod(fake_agy.stat().st_mode | stat.S_IEXEC)

    store = SqliteStateStoreProvider(tmp_path / "quota-auth-guard.db")
    monkeypatch.setenv("AGY_ACP_STATE_DB", str(store.db_path))

    # 1. Persistent auth latch active
    store.save_auth_latch(reason="timed out")
    assert await run_agy_acp_tier_json(agy_bin=fake_agy) is None
    assert await QuotaProvider(agy_bin=fake_agy, state_store=store).fetch_tier() is None
    store.clear_auth_latch()

    # 2. Cross-process oauth_prompt.lock held
    with store.oauth_prompt_lock() as acquired:
        assert acquired is True
        assert await run_agy_acp_tier_json(agy_bin=fake_agy, state_store=store) is None

    # 3. Opt-out env vars
    monkeypatch.setenv("AGY_ACP_AUTO_AUTH", "0")
    assert await run_agy_acp_tier_json(agy_bin=fake_agy, state_store=store) is None
    monkeypatch.delenv("AGY_ACP_AUTO_AUTH", raising=False)

    monkeypatch.setenv("AGY_ACP_NO_BROWSER_AUTH", "1")
    assert await run_agy_acp_tier_json(agy_bin=fake_agy, state_store=store) is None

    assert not invoked_marker.exists()
