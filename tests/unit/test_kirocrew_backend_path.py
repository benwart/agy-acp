"""Unit tests for KiroCrew installed backend path discovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.integration.test_kirocrew_installed_contract import (
    DEFAULT_KIROCREW_PKG_CANDIDATES,
    DEFAULT_KIROCREW_PKG_DIR,
    _resolve_kirocrew_pkg_dir,
)


def _make_pkg(base: Path, rel: str) -> Path:
    path = base / rel
    path.mkdir(parents=True)
    return path


def test_default_pkg_dir_export_points_to_primary_candidate() -> None:
    assert DEFAULT_KIROCREW_PKG_DIR == DEFAULT_KIROCREW_PKG_CANDIDATES[0]
    assert DEFAULT_KIROCREW_PKG_DIR.as_posix().endswith(
        "/backend-dist/kirocrew-backend/lib/python3.12/site-packages/kiro_crew"
    )


def test_env_var_override_returns_verbatim_existing_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    override_dir = _make_pkg(tmp_path, "custom/kiro_crew")
    backend_dist = tmp_path / "backend-dist"
    _make_pkg(backend_dist, "kirocrew-backend/lib/python3.12/site-packages/kiro_crew")
    monkeypatch.setenv("KIROCREW_PACKAGE_DIR", str(override_dir))

    assert _resolve_kirocrew_pkg_dir(backend_dist_dir=backend_dist) == override_dir


def test_env_var_override_skips_when_missing_even_if_candidates_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_dir = tmp_path / "does-not-exist"
    backend_dist = tmp_path / "backend-dist"
    _make_pkg(backend_dist, "kirocrew-backend/lib/python3.12/site-packages/kiro_crew")
    monkeypatch.setenv("KIROCREW_PACKAGE_DIR", str(missing_dir))

    with pytest.raises(pytest.skip.Exception, match=str(missing_dir)):
        _resolve_kirocrew_pkg_dir(backend_dist_dir=backend_dist)


def test_prefers_kirocrew_backend_over_legacy_arm64(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KIROCREW_PACKAGE_DIR", raising=False)
    expected = _make_pkg(tmp_path, "kirocrew-backend/lib/python3.12/site-packages/kiro_crew")
    _make_pkg(tmp_path, "kirocrew-backend-arm64/lib/python3.12/site-packages/kiro_crew")

    assert _resolve_kirocrew_pkg_dir(backend_dist_dir=tmp_path) == expected


def test_falls_back_to_legacy_arm64(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KIROCREW_PACKAGE_DIR", raising=False)
    expected = _make_pkg(tmp_path, "kirocrew-backend-arm64/lib/python3.12/site-packages/kiro_crew")
    _make_pkg(tmp_path, "kirocrew-backend-x64/lib/python3.12/site-packages/kiro_crew")

    assert _resolve_kirocrew_pkg_dir(backend_dist_dir=tmp_path) == expected


def test_falls_back_to_x64(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KIROCREW_PACKAGE_DIR", raising=False)
    expected = _make_pkg(tmp_path, "kirocrew-backend-x64/lib/python3.12/site-packages/kiro_crew")

    assert _resolve_kirocrew_pkg_dir(backend_dist_dir=tmp_path) == expected


def test_falls_back_to_glob_for_unlisted_backend_or_python_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KIROCREW_PACKAGE_DIR", raising=False)
    expected = _make_pkg(
        tmp_path, "kirocrew-backend-universal/lib/python3.13/site-packages/kiro_crew"
    )

    assert _resolve_kirocrew_pkg_dir(backend_dist_dir=tmp_path) == expected


def test_skips_when_no_candidates_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KIROCREW_PACKAGE_DIR", raising=False)

    with pytest.raises(pytest.skip.Exception):
        _resolve_kirocrew_pkg_dir(backend_dist_dir=tmp_path)

    with pytest.raises(pytest.skip.Exception):
        _resolve_kirocrew_pkg_dir(backend_dist_dir=tmp_path / "missing-backend-dist")
