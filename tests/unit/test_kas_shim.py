"""Unit tests for `agy-acp kas-shim` logic and CLI commands."""

from __future__ import annotations

import json
import os
import plistlib
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agy_acp.cli import app
from agy_acp.logic.kas_shim import (
    ACP_SERVER_FILENAME,
    INSTALL_RECORD_NAME,
    LAUNCH_AGENT_LABEL,
    LAUNCH_AGENT_PLIST_NAME,
    LAUNCHER_FILENAME,
    MANAGED_BY_VALUE,
    KasShimError,
    build_launcher_script,
    detect_kas_pin_version,
    get_kas_shim_status,
    install_kas_shim,
    uninstall_kas_shim,
    validate_version,
)


def _create_fake_kirocrew_app(base: Path, pin: str = "0.66.179-node22.23.4") -> Path:
    app_dir = base / "KiroCrew.app"
    kas_pin = (
        app_dir
        / "Contents"
        / "Resources"
        / "backend-dist"
        / "kirocrew-backend"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "kiro_crew"
        / "acp"
        / "kas_pin.py"
    )
    kas_pin.parent.mkdir(parents=True, exist_ok=True)
    kas_pin.write_text(f'KAS_PIN_VERSION = "{pin}"\n', encoding="utf-8")
    (app_dir / "Contents" / "Info.plist").write_text("<plist/>", encoding="utf-8")
    return app_dir


def test_validate_version_accepts_valid_pins_and_rejects_traversal() -> None:
    """Valid KAS pin strings pass; slashes, path traversal, and bad chars are rejected."""
    assert validate_version("0.66.179-node22.23.4") == "0.66.179-node22.23.4"
    assert validate_version("0.66.179-node22.23.4-al2") == "0.66.179-node22.23.4-al2"
    assert validate_version("1.0.0_rc1") == "1.0.0_rc1"

    for bad in (
        "",
        "   ",
        "../escape",
        "0.66..179",
        "0.66/179",
        "0.66\\179",
        ".hidden",
        "-leading-dash",
        "0.66.179;rm -rf /",
        "a" * 65,
    ):
        with pytest.raises(KasShimError):
            validate_version(bad)


def test_detect_kas_pin_version_reads_from_kirocrew_app(tmp_path: Path) -> None:
    """Auto-detection reads KAS_PIN_VERSION from KiroCrew.app without importing it."""
    fake_app = _create_fake_kirocrew_app(tmp_path, pin="0.66.199-node22.24.0")
    assert detect_kas_pin_version(fake_app) == "0.66.199-node22.24.0"

    missing_app = tmp_path / "Missing.app"
    with pytest.raises(KasShimError, match="kas_pin.py"):
        detect_kas_pin_version(missing_app)


def test_install_creates_valid_shim_and_is_idempotent(tmp_path: Path) -> None:
    """Installing creates install.json, acp-server.js, and executable launcher.sh."""
    root = tmp_path / "engines" / "kas"
    fake_bin = tmp_path / "bin" / "agy-acp"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    res = install_kas_shim(
        version="0.66.179-node22.23.4",
        root=root,
        agy_acp_bin=str(fake_bin),
    )

    assert res.version == "0.66.179-node22.23.4"
    assert res.shim_dir == root / "0.66.179-node22.23.4"
    assert res.install_json == res.shim_dir / INSTALL_RECORD_NAME
    assert res.launcher == res.shim_dir / LAUNCHER_FILENAME
    assert res.acp_server == res.shim_dir / ACP_SERVER_FILENAME

    record = json.loads(res.install_json.read_text(encoding="utf-8"))
    assert record == {
        "acp_server": ACP_SERVER_FILENAME,
        "node_bin": LAUNCHER_FILENAME,
        "node_version": "",
        "managed_by": MANAGED_BY_VALUE,
    }
    assert res.acp_server.is_file()
    launcher_mode = stat.S_IMODE(res.launcher.stat().st_mode)
    assert launcher_mode == 0o755

    # No leftover temp files from atomic writes
    assert sorted(p.name for p in res.shim_dir.iterdir()) == [
        ACP_SERVER_FILENAME,
        INSTALL_RECORD_NAME,
        LAUNCHER_FILENAME,
    ]

    # Re-installing over an existing agy-acp-managed shim is idempotent without --force
    res2 = install_kas_shim(
        version="0.66.179-node22.23.4",
        root=root,
        agy_acp_bin=str(fake_bin),
    )
    assert res2.shim_dir == res.shim_dir


def test_install_protects_unmanaged_bundle_unless_forced(tmp_path: Path) -> None:
    """Refuses to overwrite a non-agy-acp bundle unless force=True."""
    root = tmp_path / "engines" / "kas"
    pin = "0.66.179-node22.23.4"
    existing = root / pin
    existing.mkdir(parents=True)
    (existing / INSTALL_RECORD_NAME).write_text(
        json.dumps({"acp_server": "bundle/acp.js", "node_bin": "node/bin/node"}),
        encoding="utf-8",
    )

    with pytest.raises(KasShimError, match="--force"):
        install_kas_shim(version=pin, root=root, agy_acp_bin="/usr/local/bin/agy-acp")

    res = install_kas_shim(
        version=pin,
        root=root,
        agy_acp_bin="/usr/local/bin/agy-acp",
        force=True,
    )
    record = json.loads(res.install_json.read_text(encoding="utf-8"))
    assert record["managed_by"] == MANAGED_BY_VALUE


def test_launcher_handles_prewarm_require_and_kas_bundle_argv(tmp_path: Path) -> None:
    """launcher.sh exits 0 on --require/--require=... and execs agy-acp acp --agent-engine kas."""
    # Fake agy-acp binary with a space in its path to test shlex.quote safety
    bin_dir = tmp_path / "dir with space"
    bin_dir.mkdir()
    fake_agy = bin_dir / "agy-acp"
    marker = tmp_path / "invoked.json"
    fake_agy.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"open({str(marker)!r}, 'w').write(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    fake_agy.chmod(0o755)

    root = tmp_path / "engines" / "kas"
    res = install_kas_shim(
        version="0.66.179-node22.23.4",
        root=root,
        agy_acp_bin=str(fake_agy),
    )

    # 1. Prewarm with --require <bootstrap> exits 0 immediately without invoking agy-acp
    prewarm1 = subprocess.run(
        [
            str(res.launcher),
            "--require",
            "/tmp/bootstrap.js",
            "--experimental-wasm-modules",
            str(res.acp_server),
        ],
        input=b"",
        capture_output=True,
        check=False,
    )
    assert prewarm1.returncode == 0
    assert not marker.exists()

    # 2. Prewarm with --require=<bootstrap> exits 0 immediately without invoking agy-acp
    prewarm2 = subprocess.run(
        [
            str(res.launcher),
            "--require=/tmp/bootstrap.js",
            str(res.acp_server),
        ],
        input=b"",
        capture_output=True,
        check=False,
    )
    assert prewarm2.returncode == 0
    assert not marker.exists()

    # 3. Exact KiroCrew build_kas_bundle_argv forwards to `agy-acp acp --agent-engine kas`
    run = subprocess.run(
        [
            str(res.launcher),
            "--experimental-wasm-modules",
            str(res.acp_server),
            "--transport=stdio",
            "--auth=acp-callback",
            "--cloud-config-endpoint=https://prod.us-east-1.cloud-config.kiro.dev",
        ],
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr.decode("utf-8", errors="replace")
    assert json.loads(marker.read_text(encoding="utf-8")) == [
        "acp",
        "--agent-engine",
        "kas",
    ]


def test_build_launcher_script_quotes_special_chars() -> None:
    """build_launcher_script safely quotes shell metacharacters in agy-acp path."""
    script = build_launcher_script("/tmp/a'b c/agy-acp")
    assert script.startswith("#!/bin/sh\n")
    assert "'/tmp/a'\"'\"'b c/agy-acp' acp --agent-engine kas" in script


def test_watch_install_writes_plist_and_invokes_launchctl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--watch writes LaunchAgent plist atomically and loads via launchctl bootstrap."""
    fake_app = _create_fake_kirocrew_app(tmp_path, pin="0.66.179-node22.23.4")
    root = tmp_path / "engines" / "kas"
    launch_dir = tmp_path / "LaunchAgents"

    calls: list[list[str]] = []

    def _fake_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        # Simulate first bootstrap failing (already loaded), then bootout + bootstrap succeeding
        if len(calls) == 1:
            return subprocess.CompletedProcess(argv, 37, "", "already loaded")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("agy_acp.logic.kas_shim.sys.platform", "darwin")
    monkeypatch.setattr("agy_acp.logic.kas_shim.subprocess.run", _fake_run)

    res = install_kas_shim(
        root=root,
        kirocrew_app=fake_app,
        agy_acp_bin="/usr/local/bin/agy-acp",
        watch=True,
        launch_agents_dir=launch_dir,
    )

    expected_plist = launch_dir / LAUNCH_AGENT_PLIST_NAME
    assert res.watch_plist == expected_plist
    assert res.launchctl_loaded is True
    assert expected_plist.is_file()

    plist = plistlib.loads(expected_plist.read_bytes())
    assert plist["Label"] == LAUNCH_AGENT_LABEL
    assert plist["RunAtLoad"] is True
    assert plist["WatchPaths"] == [str(fake_app / "Contents" / "Info.plist")]
    assert plist["ProgramArguments"] == [
        "/usr/local/bin/agy-acp",
        "kas-shim",
        "install",
        "--root",
        str(root),
        "--kirocrew-app",
        str(fake_app),
    ]
    assert plist["StandardOutPath"].endswith("agy-acp-kas-shim.log")
    assert plist["StandardErrorPath"].endswith("agy-acp-kas-shim.log")

    uid = os.getuid()
    assert calls == [
        ["launchctl", "bootstrap", f"gui/{uid}", str(expected_plist)],
        ["launchctl", "bootout", f"gui/{uid}/{LAUNCH_AGENT_LABEL}"],
        ["launchctl", "bootstrap", f"gui/{uid}", str(expected_plist)],
    ]


def test_watch_install_no_load_skips_launchctl(tmp_path: Path) -> None:
    """--watch with --no-load writes plist without calling launchctl."""
    fake_app = _create_fake_kirocrew_app(tmp_path, pin="0.66.179-node22.23.4")
    root = tmp_path / "engines" / "kas"
    launch_dir = tmp_path / "LaunchAgents"

    res = install_kas_shim(
        root=root,
        kirocrew_app=fake_app,
        agy_acp_bin="/usr/local/bin/agy-acp",
        watch=True,
        no_load=True,
        launch_agents_dir=launch_dir,
    )
    assert res.watch_plist == launch_dir / LAUNCH_AGENT_PLIST_NAME
    assert res.watch_plist.is_file()
    assert res.launchctl_loaded is False


def test_status_and_uninstall_preserve_unmanaged_bundles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status reports managed shims & plist; uninstall removes only managed shims and plist."""
    fake_app = _create_fake_kirocrew_app(tmp_path, pin="0.66.179-node22.23.4")
    root = tmp_path / "engines" / "kas"
    launch_dir = tmp_path / "LaunchAgents"

    # Seed one unmanaged bundle
    unmanaged = root / "0.66.150-node22.22.0"
    unmanaged.mkdir(parents=True)
    (unmanaged / INSTALL_RECORD_NAME).write_text(
        json.dumps({"acp_server": "bundle/acp.js", "node_bin": "node/bin/node"}),
        encoding="utf-8",
    )

    install_kas_shim(
        root=root,
        kirocrew_app=fake_app,
        agy_acp_bin="/usr/local/bin/agy-acp",
        watch=True,
        no_load=True,
        launch_agents_dir=launch_dir,
    )

    st = get_kas_shim_status(
        root=root,
        kirocrew_app=fake_app,
        launch_agents_dir=launch_dir,
    )
    assert st.detected_pin == "0.66.179-node22.23.4"
    assert st.active_pin_shimmed is True
    assert st.active_pin_managed is True
    assert st.managed_versions == ("0.66.179-node22.23.4",)
    assert st.launch_agent_installed is True

    # Targeted uninstall of unmanaged bundle must refuse
    with pytest.raises(KasShimError, match="not managed by agy-acp"):
        uninstall_kas_shim(
            version="0.66.150-node22.22.0",
            root=root,
            no_load=True,
            launch_agents_dir=launch_dir,
        )
    assert unmanaged.is_dir()

    # Full uninstall removes managed shim + LaunchAgent plist, keeps unmanaged bundle
    bootout_calls: list[list[str]] = []

    def _fake_bootout(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        bootout_calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("agy_acp.logic.kas_shim.sys.platform", "darwin")
    monkeypatch.setattr("agy_acp.logic.kas_shim.subprocess.run", _fake_bootout)

    un = uninstall_kas_shim(root=root, launch_agents_dir=launch_dir)
    assert un.removed_versions == ("0.66.179-node22.23.4",)
    assert un.skipped_unmanaged == ("0.66.150-node22.22.0",)
    assert un.launch_agent_removed is True
    assert un.launchctl_unloaded is True
    assert not (root / "0.66.179-node22.23.4").exists()
    assert unmanaged.is_dir()
    assert not (launch_dir / LAUNCH_AGENT_PLIST_NAME).exists()
    assert bootout_calls == [["launchctl", "bootout", f"gui/{os.getuid()}/{LAUNCH_AGENT_LABEL}"]]


def test_cli_kas_shim_install_status_uninstall_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cyclopts CLI `agy-acp kas-shim install|status|uninstall` works end-to-end."""
    fake_app = _create_fake_kirocrew_app(tmp_path, pin="0.66.179-node22.23.4")
    root = tmp_path / "engines" / "kas"
    launch_dir = tmp_path / "LaunchAgents"

    rc_install = int(
        app(
            [
                "kas-shim",
                "install",
                "--root",
                str(root),
                "--kirocrew-app",
                str(fake_app),
                "--agy-acp-bin",
                "/usr/local/bin/agy-acp",
                "--watch",
                "--no-load",
                "--launch-agents-dir",
                str(launch_dir),
            ],
            result_action="return_int_as_exit_code_else_zero",
        )
    )
    assert rc_install == 0
    capsys.readouterr()

    rc_status = int(
        app(
            [
                "kas-shim",
                "status",
                "--root",
                str(root),
                "--kirocrew-app",
                str(fake_app),
                "--launch-agents-dir",
                str(launch_dir),
                "--json",
            ],
            result_action="return_int_as_exit_code_else_zero",
        )
    )
    assert rc_status == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["detected_pin"] == "0.66.179-node22.23.4"
    assert payload["active_pin_shimmed"] is True
    assert payload["active_pin_managed"] is True
    assert payload["managed_versions"] == ["0.66.179-node22.23.4"]
    assert payload["launch_agent_installed"] is True

    rc_uninstall = int(
        app(
            [
                "kas-shim",
                "uninstall",
                "--root",
                str(root),
                "--no-load",
                "--launch-agents-dir",
                str(launch_dir),
            ],
            result_action="return_int_as_exit_code_else_zero",
        )
    )
    assert rc_uninstall == 0
    assert not (root / "0.66.179-node22.23.4").exists()
    assert not (launch_dir / LAUNCH_AGENT_PLIST_NAME).exists()
