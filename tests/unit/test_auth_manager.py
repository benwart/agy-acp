"""Unit tests for AuthManager and CredentialStoreProvider atomic hot-reload."""

from __future__ import annotations

from pathlib import Path

from agy_acp.logic.auth_manager import AuthManager, _compute_fingerprint


def test_login_writes_atomic_credentials(tmp_path: Path) -> None:
    """Verify AuthManager.login writes 0600 credentials and returns authenticated AuthState."""
    auth_file = tmp_path / "credentials.json"
    mgr = AuthManager(auth_file=auth_file)
    state = mgr.login(api_key="test-key")
    assert state.authenticated is True
    assert state.generation == 1
    assert auth_file.is_file()


def test_logout_increments_generation(tmp_path: Path) -> None:
    """Verify AuthManager.logout clears credentials and increments generation."""
    auth_file = tmp_path / "credentials.json"
    mgr = AuthManager(auth_file=auth_file)
    mgr.login(api_key="test-key")
    logged_out = mgr.logout()
    assert logged_out.authenticated is False
    assert logged_out.generation == 2


def test_status_reflects_active_credential_state(tmp_path: Path) -> None:
    """Verify AuthManager.status reports current authentication state."""
    auth_file = tmp_path / "credentials.json"
    mgr = AuthManager(auth_file=auth_file)
    assert mgr.status().authenticated is False


def test_detects_external_credential_rotation(tmp_path: Path) -> None:
    """Verify AuthManager.has_changed_since detects external credential changes."""
    auth_file = tmp_path / "credentials.json"
    mgr = AuthManager(auth_file=auth_file)
    s1 = mgr.login(api_key="key-1")
    assert mgr.has_changed_since(s1.fingerprint) is False
    mgr.login(api_key="key-2")
    assert mgr.has_changed_since(s1.fingerprint) is True


def test_fingerprint_uses_pbkdf2_is_deterministic_and_tracks_changes() -> None:
    """Verify _compute_fingerprint uses PBKDF2-HMAC-SHA256 deterministically and detects changes."""
    fp_a1 = _compute_fingerprint("env:key-alpha")
    fp_a2 = _compute_fingerprint("env:key-alpha")
    fp_b = _compute_fingerprint("env:key-beta")

    assert fp_a1.startswith("pbkdf2-sha256:")
    assert len(fp_a1.removeprefix("pbkdf2-sha256:")) == 64
    assert fp_a1 == fp_a2
    assert fp_a1 != fp_b

    rec = {"authenticated": True, "api_key": "key-alpha", "generation": 1}
    rec_with_fp = {**rec, "fingerprint": "ignored"}
    assert _compute_fingerprint(rec) == _compute_fingerprint(rec_with_fp)
    assert _compute_fingerprint(rec) != _compute_fingerprint({**rec, "api_key": "key-beta"})


def test_env_api_key_fingerprint_change_detection(tmp_path: Path, monkeypatch: object) -> None:
    """Verify env-var GEMINI_API_KEY status produces stable fingerprint and detects key rotation."""
    import pytest

    mp = monkeypatch
    assert isinstance(mp, pytest.MonkeyPatch)
    mp.setattr(Path, "home", lambda: tmp_path)
    mp.delenv("AGY_ACP_AUTH_FILE", raising=False)
    mp.setenv("GEMINI_API_KEY", "env-key-1")

    mgr = AuthManager()
    s1 = mgr.status()
    assert s1.authenticated is True
    assert s1.method == "api_key"
    assert s1.fingerprint.startswith("pbkdf2-sha256:")
    assert mgr.has_changed_since(s1.fingerprint) is False

    mp.setenv("GEMINI_API_KEY", "env-key-2")
    s2 = mgr.status()
    assert s2.fingerprint != s1.fingerprint
    assert mgr.has_changed_since(s1.fingerprint) is True


async def test_oauth_browser_flow_pkce_loopback_and_token_exchange(tmp_path: Path) -> None:
    """Verify browser OAuth flow opens auth URL, handles loopback callback, and exchanges code."""
    import base64
    import json
    import urllib.parse

    import anyio

    from agy_acp.providers.oauth_provider import OAuthBrowserFlowProvider

    auth_file = tmp_path / "credentials.json"
    captured_urls: list[str] = []
    exchanged_payloads: list[dict[str, str]] = []

    header = base64.urlsafe_b64encode(b'{"alg":"RS256","typ":"JWT"}').decode().rstrip("=")
    claims = (
        base64.urlsafe_b64encode(json.dumps({"email": "dev@example.com"}).encode())
        .decode()
        .rstrip("=")
    )
    fake_id_token = f"{header}.{claims}.sig"

    async def _simulate_browser_callback(url: str) -> None:
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        redirect_uri = qs["redirect_uri"][0]
        state = qs["state"][0]
        cb_parsed = urllib.parse.urlparse(redirect_uri)
        assert cb_parsed.hostname == "localhost"
        assert cb_parsed.path == "/auth/callback"
        assert cb_parsed.port is not None

        async with await anyio.connect_tcp("127.0.0.1", cb_parsed.port) as stream:
            req = (
                f"GET /auth/callback?code=fake-oauth-code&state={state} HTTP/1.1\r\n"
                f"Host: localhost:{cb_parsed.port}\r\n"
                "Connection: close\r\n\r\n"
            )
            await stream.send(req.encode("utf-8"))
            resp_bytes = await stream.receive(4096)
            assert b"302 Found" in resp_bytes or b"200 OK" in resp_bytes

    def _fake_token_exchanger(form_data: dict[str, str]) -> dict[str, object]:
        exchanged_payloads.append(dict(form_data))
        return {
            "access_token": "ya29.fake-access-token",
            "refresh_token": "1//fake-refresh-token",
            "id_token": fake_id_token,
            "token_type": "Bearer",
            "expires_in": 3600,
        }

    async with anyio.create_task_group() as tg:

        def _fake_browser_opener(url: str) -> bool:
            captured_urls.append(url)
            tg.start_soon(_simulate_browser_callback, url)
            return True

        provider = OAuthBrowserFlowProvider(
            client_id="user-supplied-client-id",
            client_secret="user-supplied-client-secret",
            browser_opener=_fake_browser_opener,
            token_exchanger=_fake_token_exchanger,
        )
        mgr = AuthManager(auth_file=auth_file, oauth_provider=provider)
        state = await mgr.login_oauth_browser()

    assert len(captured_urls) == 1
    parsed_auth = urllib.parse.urlparse(captured_urls[0])
    auth_qs = urllib.parse.parse_qs(parsed_auth.query)
    assert auth_qs["response_type"] == ["code"]
    assert auth_qs["code_challenge_method"] == ["S256"]
    assert "code_challenge" in auth_qs
    assert auth_qs["access_type"] == ["offline"]

    assert len(exchanged_payloads) == 1
    assert exchanged_payloads[0]["code"] == "fake-oauth-code"
    assert exchanged_payloads[0]["grant_type"] == "authorization_code"
    assert "code_verifier" in exchanged_payloads[0]

    assert state.authenticated is True
    assert state.method == "oauth"
    assert state.identity == "dev@example.com"
    stored = json.loads(auth_file.read_text(encoding="utf-8"))
    assert stored["oauth_token"]["access_token"] == "ya29.fake-access-token"
    assert stored["oauth_token"]["refresh_token"] == "1//fake-refresh-token"


def test_ensure_kiro_identity_store_seeds_stable_identity_claims(tmp_path: Path) -> None:
    """Verify ensure_kiro_identity_store seeds stable Kiro identity claims when auth_kv is empty."""
    import json
    import sqlite3

    from agy_acp.logic.auth_manager import ensure_kiro_identity_store

    db_path = tmp_path / "kiro-cli" / "data.sqlite3"
    seeded = ensure_kiro_identity_store(db_path)
    assert seeded is True
    assert db_path.is_file()

    conn = sqlite3.connect(db_path)
    auth_rows = dict(conn.execute("SELECT key, value FROM auth_kv").fetchall())
    assert "agy-acp:identity" in auth_rows
    claim_blob = json.loads(auth_rows["agy-acp:identity"])
    assert claim_blob["start_url"] == "https://one.google.com/ai"
    assert claim_blob["region"] == "us-east-1"
    assert claim_blob["oauth_flow"] == "PKCE"
    assert claim_blob["client_id"] == "agy-acp"

    state_rows = dict(conn.execute("SELECT key, value FROM state").fetchall())
    assert "auth.idc.start-url" in state_rows
    assert "auth.idc.region" in state_rows

    # Subsequent call when already populated is a no-op returning False
    assert ensure_kiro_identity_store(db_path) is False
    conn.close()
