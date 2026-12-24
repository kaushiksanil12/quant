"""Unit tests for Kotak Neo data-only adapter, secrets, scrip master, backfill, and WS feed."""

from __future__ import annotations

import ast
import asyncio
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from neo_api_client.websocket.feed.models import DepthLevel, SFeedIndex, SFeedScrip

from backend.broker.kotak.candles import backfill_today_candles
from backend.broker.kotak.client import (
    AUTH_REQUIREMENTS,
    KotakDataClientError,
    KotakDataOnlyClient,
    MarketDataSdkProtocol,
)
from backend.broker.kotak.config import (
    DEFAULT_KOTAK_ENV_PATH,
    KotakCredentialError,
    KotakPaperBrokerConfig,
    KotakPaperConfig,
    KotakPaperDataPathsConfig,
    load_kotak_credentials,
    load_kotak_paper_config,
    prompt_totp,
)
from backend.broker.kotak.feed import KotakMarketFeedRunner
from backend.broker.kotak.scrip_master import (
    ScripMasterError,
    ensure_daily_instruments,
    ensure_daily_scrip_master,
    parse_nse_fo_scrip_master_csv,
    select_nearest_expiry_band,
)
from backend.broker.kotak.storage import TickParquetStore
from core.contracts.paths import kotak_env_path

_ROOT = Path(__file__).resolve().parent.parent.parent
_KOTAK_PACKAGE_DIR = _ROOT / "backend" / "broker" / "kotak"
_PAPER_RUNNER_DIR = _ROOT / "backend" / "paper"

_FORBIDDEN_ORDER_IDENTIFIERS: tuple[str, ...] = (
    "place_order",
    "modify_order",
    "cancel_order",
    "order_placing",
    "order_cancelling",
    "quick_modification",
    "order_report",
    "order_history",
    "trade_report",
    "create_order_feed",
    "subscribe_to_orderfeed",
    "OrderAPI",
    "ModifyOrder",
    "CancelOrder",
    "OrderReportAPI",
    "TradeReportAPI",
)


def test_kotak_paper_contains_zero_order_references() -> None:
    """Guardrail: fail if any order-placement/modify/cancel symbol exists in adapter or runner."""
    code_files = [
        *list(_KOTAK_PACKAGE_DIR.rglob("*.py")),
        *list(_PAPER_RUNNER_DIR.rglob("*.py")),
        _ROOT / "scripts" / "run_kotak_paper.py",
    ]
    assert len(code_files) >= 8

    for file_path in code_files:
        source = file_path.read_text(encoding="utf-8")
        lower_source = source.lower()
        for forbidden in _FORBIDDEN_ORDER_IDENTIFIERS:
            assert forbidden.lower() not in lower_source, (
                f"Forbidden order/execution reference {forbidden!r} found in {file_path}"
            )

        tree = ast.parse(source, filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "order" not in node.module.lower(), (
                    f"Suspicious order module import {node.module!r} in {file_path}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "order" not in alias.name.lower(), (
                        f"Suspicious order import {alias.name!r} in {file_path}"
                    )


def test_secrets_loaded_from_dotenv_and_masked_in_repr(tmp_path: Path) -> None:
    """Credentials load cleanly from .env without ever appearing in str/repr outputs."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# Kotak sandbox keys",
                'NEO_CONSUMER_KEY="secret-consumer-xyz"',
                "NEO_MOBILE_NUMBER=+919999988888",
                "NEO_UCC='UCC9876'",
                "NEO_MPIN=1357",
            ]
        ),
        encoding="utf-8",
    )
    creds = load_kotak_credentials(env_path=env_file, environ={})
    assert creds.consumer_key.get_secret_value() == "secret-consumer-xyz"
    assert creds.ucc.get_secret_value() == "UCC9876"

    for secret in ("secret-consumer-xyz", "9999988888", "UCC9876", "1357"):
        assert secret not in repr(creds)
        assert secret not in str(creds)

    client = KotakDataOnlyClient(
        creds,
        environment="prod",
        sdk_client=object(),  # type: ignore[arg-type]
    )
    for secret in ("secret-consumer-xyz", "9999988888", "UCC9876", "1357"):
        assert secret not in repr(client)
    for forbidden in _FORBIDDEN_ORDER_IDENTIFIERS:
        assert not hasattr(client, forbidden)

    empty_env = tmp_path / "missing.env"
    with pytest.raises(KotakCredentialError, match="NEO_CONSUMER_KEY"):
        load_kotak_credentials(env_path=empty_env, environ={})


def test_sdk_error_extracts_message_and_redacts_secrets(tmp_path: Path) -> None:
    """Kotak boolean error=True payloads surface message guidance without leaking consumer_key."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "NEO_CONSUMER_KEY=secret-consumer-xyz",
                "NEO_MOBILE_NUMBER=+919999988888",
                "NEO_UCC=UCC9876",
                "NEO_MPIN=1357",
            ]
        ),
        encoding="utf-8",
    )
    creds = load_kotak_credentials(env_path=env_file, environ={})

    class _InvalidKeySdk(_MockFakeSdk):
        def scrip_master(self, exchange_segment: str | None = None) -> str | dict[str, Any]:
            return {
                "error": True,
                "message": "Consumer key 'secret-consumer-xyz' is invalid. ",
            }

    client = KotakDataOnlyClient(creds, sdk_client=_InvalidKeySdk(csv_text=""))
    with pytest.raises(KotakDataClientError) as exc_info:
        client.get_scrip_master_urls("nse_fo")

    msg = str(exc_info.value)
    assert "secret-consumer-xyz" not in msg
    assert "***" in msg
    assert "NEO_CONSUMER_KEY" in msg


def test_live_runner_authenticates_2fa_before_rest_and_captures_base_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runner executes 2FA first (resolving data_center + base_url) before scrip_master/REST."""
    from backend.paper.cli import run_live_session

    # Live Kotak nse_fo CSV uses NSE 1980 epoch seconds (subtract 315_532_800 from Unix epoch).
    future_exp_ts = (
        int(datetime(date.today().year + 1, 1, 29, tzinfo=UTC).timestamp()) - 315_532_800
    )
    header = (
        "pSymbol, pTrdSymbol, pSymbolName, pOptionType, "
        "pExpiryDate, dStrikePrice;, lLotSize, pExchSeg"
    )
    future_csv = "\n".join(
        [
            header,
            f"1003, NIFTYFUTJAN24500CE, NIFTY, CE, {future_exp_ts}, 2450000, 65, nse_fo",
            f"1004, NIFTYFUTJAN24500PE, NIFTY, PE, {future_exp_ts}, 2450000, 65, nse_fo",
        ]
    )
    stop_ws_now = asyncio.Event()
    idx_t = _make_sfeed_index(24500.0, 1775620200)
    ws = _MockWebSocket([idx_t], fail_after=False, stop_event=stop_ws_now)

    class _Ordered2FaSdk(_MockFakeSdk):
        def __init__(self) -> None:
            super().__init__(csv_text=future_csv, ws_sequence=[ws])
            self.logged_in = False
            self.call_order: list[str] = []

        def totp_login(
            self,
            mobile_number: str | None = None,
            ucc: str | None = None,
            totp: str | None = None,
        ) -> dict[str, Any]:
            self.call_order.append("totp_login")
            return {"data": {"token": "v", "sid": "s"}}

        def totp_validate(self, mpin: str | None = None) -> dict[str, Any]:
            self.logged_in = True
            self.call_order.append("totp_validate")
            return {
                "data": {
                    "token": "e",
                    "sid": "s",
                    "dataCenter": "E43",
                    "baseUrl": "https://e43.kotaksecurities.com",
                    "feedUrl": "wss://sfeed.kotaksecurities.com/apifeed",
                }
            }

        def scrip_master(self, exchange_segment: str | None = None) -> str | dict[str, Any]:
            assert self.logged_in, "scrip_master must run only after 2FA resolves baseUrl"
            self.call_order.append("scrip_master")
            return super().scrip_master(exchange_segment)

        def quotes(
            self,
            instrument_tokens: list[dict[str, str]] | None = None,
            quote_type: str | None = None,
        ) -> dict[str, Any]:
            self.call_order.append("quotes")
            return super().quotes(instrument_tokens=instrument_tokens, quote_type=quote_type)

    sdk = _Ordered2FaSdk()
    env_file = _make_dummy_env_creds(tmp_path)
    creds = load_kotak_credentials(env_path=env_file, environ={})
    real_client = KotakDataOnlyClient(
        creds,
        sdk_client=sdk,
        http_get_fn=lambda _url: future_csv,
    )
    monkeypatch.setenv("QUAT_DATA_ROOT", str(tmp_path / "quat_data"))
    monkeypatch.setattr("backend.paper.cli.KotakDataOnlyClient", lambda *a, **k: real_client)
    monkeypatch.setattr("backend.broker.kotak.client.prompt_totp", lambda input_fn=None: "123456")

    cfg = KotakPaperConfig(
        data_paths=KotakPaperDataPathsConfig(
            scrip_master_dir=tmp_path / "scrip",
            ticks_dir=tmp_path / "ticks",
            paper_state_dir=tmp_path / "paper",
            dashboard_export_dir=tmp_path / "gold_paper_live",
        ),
        ws_max_reconnect_attempts=0,
        backfill_intraday_candles=False,
    )
    report = asyncio.run(
        run_live_session(
            config=cfg,
            env_path=env_file,
            session_path=tmp_path / "paper" / "session_state.json",
            stop_event=stop_ws_now,
        )
    )
    assert sdk.logged_in
    assert sdk.call_order[:4] == ["totp_login", "totp_validate", "scrip_master", "quotes"]
    assert real_client.session_metadata.data_center == "E43"
    assert real_client.session_metadata.base_url == "https://e43.kotaksecurities.com"
    assert real_client.session_metadata.feed_url == "wss://sfeed.kotaksecurities.com/apifeed"
    assert real_client.session_metadata.has_trading_token
    assert real_client.session_metadata.has_trading_sid
    assert report.ending_cash_inr == pytest.approx(100_000.0)


def test_trading_session_headers_persistence_and_fetch_info(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TRADING_TOKEN (Auth), TRADING_SID (Sid), BASE_URL persist, restore, and fetch info."""
    import base64
    import json
    from types import SimpleNamespace

    from backend.paper.cli import fetch_live_market_info

    # Live Kotak nse_fo CSV uses NSE 1980 epoch seconds (subtract 315_532_800 from Unix epoch).
    future_exp_ts = (
        int(datetime(date.today().year + 1, 1, 29, tzinfo=UTC).timestamp()) - 315_532_800
    )
    header = (
        "pSymbol, pTrdSymbol, pSymbolName, pOptionType, "
        "pExpiryDate, dStrikePrice;, lLotSize, pExchSeg"
    )
    future_csv = "\n".join(
        [
            header,
            f"1003, NIFTYFUTJAN24500CE, NIFTY, CE, {future_exp_ts}, 2450000, 65, nse_fo",
            f"1004, NIFTYFUTJAN24500PE, NIFTY, PE, {future_exp_ts}, 2450000, 65, nse_fo",
        ]
    )

    exp_payload = base64.urlsafe_b64encode(
        json.dumps({"exp": 4_102_444_800}).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    jwt_token = f"hdr.{exp_payload}.sig"

    sdk = _MockFakeSdk(csv_text=future_csv)
    cfg_ns = SimpleNamespace(
        edit_token=None,
        edit_sid=None,
        base_url=None,
        feed_url=None,
        data_center=None,
        ucc=None,
    )
    session_headers: dict[str, str] = {}
    sdk.api_client = SimpleNamespace(  # type: ignore[attr-defined]
        configuration=cfg_ns,
        rest_client=SimpleNamespace(session=SimpleNamespace(headers=session_headers)),
    )

    env_file = _make_dummy_env_creds(tmp_path)
    creds = load_kotak_credentials(env_path=env_file, environ={})
    client = KotakDataOnlyClient(
        creds,
        sdk_client=sdk,
        http_get_fn=lambda _url: future_csv,
    )
    client.apply_trading_session(
        trading_token=jwt_token,
        trading_sid="sid-xyz",
        base_url="https://e43.kotaksecurities.com/",
        feed_url="wss://sfeed.kotaksecurities.com/apifeed",
        data_center="E43",
    )
    assert session_headers == {"Auth": jwt_token, "Sid": "sid-xyz"}
    assert cfg_ns.base_url == "https://e43.kotaksecurities.com"
    assert cfg_ns.edit_token == jwt_token
    assert cfg_ns.edit_sid == "sid-xyz"

    session_file = tmp_path / "paper" / "session_state.json"
    client.save_session(session_file)
    assert "jwt_token" not in repr(client)
    assert jwt_token not in repr(client)

    sdk2 = _MockFakeSdk(csv_text=future_csv)
    cfg_ns2 = SimpleNamespace(
        edit_token=None,
        edit_sid=None,
        base_url=None,
        feed_url=None,
        data_center=None,
        ucc=None,
    )
    headers2: dict[str, str] = {}
    sdk2.api_client = SimpleNamespace(  # type: ignore[attr-defined]
        configuration=cfg_ns2,
        rest_client=SimpleNamespace(session=SimpleNamespace(headers=headers2)),
    )
    restored_client = KotakDataOnlyClient(
        creds,
        sdk_client=sdk2,
        http_get_fn=lambda _url: future_csv,
    )
    monkeypatch.setattr("backend.paper.cli.KotakDataOnlyClient", lambda *a, **k: restored_client)

    cfg = KotakPaperConfig(
        data_paths=KotakPaperDataPathsConfig(
            scrip_master_dir=tmp_path / "scrip",
            ticks_dir=tmp_path / "ticks",
            paper_state_dir=tmp_path / "paper",
            dashboard_export_dir=tmp_path / "gold_paper_live",
        ),
        backfill_intraday_candles=False,
    )
    # Must fetch scrip_master + quotes using cached TRADING_TOKEN/SID/BASE_URL without TOTP prompt
    snap = fetch_live_market_info(config=cfg, env_path=env_file, session_path=session_file)
    assert snap.data_center == "E43"
    assert snap.base_url == "https://e43.kotaksecurities.com"
    assert snap.scrip_contracts_count == 2
    assert snap.spot_price == pytest.approx(24500.0)
    assert snap.selected_options_count == 2
    assert headers2 == {"Auth": jwt_token, "Sid": "sid-xyz"}

    # Expired session must be rejected cleanly by restore_session
    expired_client = KotakDataOnlyClient(creds, sdk_client=sdk2)
    assert not expired_client.restore_session(session_file, now_epoch=4_102_444_800)


def test_option_chain_fallback_when_scrip_master_returns_424(tmp_path: Path) -> None:
    """When scrip_master fails (424), ensure_daily_instruments falls back to option_chain."""
    future_exp = f"{date.today().year + 1}-01-29"

    class _ChainFallbackSdk(_MockFakeSdk):
        def scrip_master(self, exchange_segment: str | None = None) -> str | dict[str, Any]:
            return {"error": True, "message": "Consumer key 'key1' is invalid. "}

        def expiries(
            self,
            exchange: str,
            underlying: str,
            instrument_type: str | None = None,
        ) -> dict[str, Any]:
            return {"expiries": [future_exp]}

        def option_chain(
            self,
            exchange: str,
            underlying: str,
            expiry: str | None = None,
            instrument_type: str | None = None,
            count: int | None = None,
        ) -> dict[str, Any]:
            return {
                "common_data": {
                    "mktLot": "65",
                    "expiryDt": future_exp,
                    "unlSymbol": "NIFTY",
                    "exSeg": "nse_fo",
                },
                "spot": {"ltp": "25562.5500"},
                "call": [
                    {
                        "inst": {
                            "neoSymbol": "nse_fo|58564",
                            "symbol": "NIFTYFUTJAN25550CE",
                            "optType": "CE",
                            "strkPrc": "25550",
                            "exp": future_exp,
                        }
                    }
                ],
                "put": [
                    {
                        "inst": {
                            "neoSymbol": "nse_fo|58565",
                            "symbol": "NIFTYFUTJAN25550PE",
                            "optType": "PE",
                            "strkPrc": "25550",
                            "exp": future_exp,
                        }
                    }
                ],
            }

    creds = load_kotak_credentials(env_path=_make_dummy_env_creds(tmp_path), environ={})
    client = KotakDataOnlyClient(creds, sdk_client=_ChainFallbackSdk(csv_text=""))
    df, spot, source = ensure_daily_instruments(
        client,
        trade_date=date.today(),
        cache_dir=tmp_path / "scrip_cache",
    )
    assert source == "option_chain"
    assert spot == pytest.approx(25562.55)
    assert df.height == 2
    assert df.get_column("lot_size").to_list() == [65, 65]
    assert sorted(df.get_column("instrument_token").to_list()) == ["58564", "58565"]


def test_totp_validation_and_auth_matrix_completeness() -> None:
    """Interactive TOTP requires 6 digits; auth matrix separates token-only vs 2FA calls."""
    assert prompt_totp(input_fn=lambda _prompt: " 042918 ") == "042918"
    with pytest.raises(KotakCredentialError):
        prompt_totp(input_fn=lambda _prompt: "12345")
    with pytest.raises(KotakCredentialError):
        prompt_totp(input_fn=lambda _prompt: "12ab56")

    cfg = load_kotak_paper_config()
    assert cfg.paper_broker.starting_cash_inr == pytest.approx(100_000.0)
    assert cfg.strike_band_points == pytest.approx(500.0)
    assert kotak_env_path() == DEFAULT_KOTAK_ENV_PATH

    token_only = {r.method_name for r in AUTH_REQUIREMENTS if r.auth_tier == "token_only"}
    two_fa = {r.method_name for r in AUTH_REQUIREMENTS if r.auth_tier == "totp_mpin_2fa"}
    assert {"scrip_master", "quotes", "historical_data", "expiries", "option_chain"} <= token_only
    assert {"totp_login", "totp_validate", "create_websocket"} <= two_fa


def _sample_nse_fo_csv() -> str:
    # Live Kotak nse_fo CSV uses NSE 1980 epoch seconds (Unix epoch - 315_532_800):
    # 2026-04-09 -> 1460160000; 2026-04-16 -> 1460764800
    header = (
        "pSymbol, pTrdSymbol, pSymbolName, pOptionType, "
        "pExpiryDate, dStrikePrice;, lLotSize, pExchSeg"
    )
    rows = [
        header,
        "1001, NIFTY09APR24000CE, NIFTY, CE, 1460160000, 2400000, 65, nse_fo",
        "1002, NIFTY09APR24000PE, NIFTY, PE, 1460160000, 2400000, 65, nse_fo",
        "1003, NIFTY09APR24500CE, NIFTY, CE, 1460160000, 2450000, 65, nse_fo",
        "1004, NIFTY09APR24500PE, NIFTY, PE, 1460160000, 2450000, 65, nse_fo",
        "1005, NIFTY09APR25000CE, NIFTY, CE, 1460160000, 2500000, 65, nse_fo",
        "1006, NIFTY09APR25000PE, NIFTY, PE, 1460160000, 2500000, 65, nse_fo",
        "1007, NIFTY09APR25200CE, NIFTY, CE, 1460160000, 2520000, 65, nse_fo",
        "1008, NIFTY16APR24500CE, NIFTY, CE, 1460764800, 2450000, 65, nse_fo",
        "1009, BANKNIFTY09APR52000CE, BANKNIFTY, CE, 1460160000, 5200000, 30, nse_fo",
        "1010, NIFTY09APRFUT, NIFTY, XX, 1460160000, 0, 65, nse_fo",
    ]
    return "\n".join(rows)


def test_scrip_master_parsing_nearest_expiry_band_and_sub_limit() -> None:
    """Scrip master decodes x100 strikes, picks nearest expiry +-500 pts, and caps WS slots."""
    parsed = parse_nse_fo_scrip_master_csv(_sample_nse_fo_csv())
    assert parsed.height == 8
    assert sorted(parsed.get_column("option_type").unique().to_list()) == ["CE", "PE"]

    universe = select_nearest_expiry_band(
        parsed,
        as_of_date=date(2026, 4, 8),
        spot_price=24500.0,
        strike_band_points=500.0,
        max_subscriptions=120,
    )
    assert universe.nearest_expiry == date(2026, 4, 9)
    assert universe.lot_size == 65
    # 25200CE is > 500 pts away from 24500; 24000, 24500, 25000 CE/PE -> 6 contracts
    assert {c.instrument_token for c in universe.contracts} == {
        "1001",
        "1002",
        "1003",
        "1004",
        "1005",
        "1006",
    }
    assert not universe.truncated_for_subscription_limit

    shifted = select_nearest_expiry_band(
        parsed,
        as_of_date=date(2026, 4, 8),
        spot_price=24510.0,
        strike_band_points=500.0,
        max_subscriptions=120,
    )
    # 24000 is 510 pts from 24510 -> excluded outside +-500 pts band
    assert {c.instrument_token for c in shifted.contracts} == {"1003", "1004", "1005", "1006"}

    capped = select_nearest_expiry_band(
        parsed,
        as_of_date=date(2026, 4, 8),
        spot_price=24510.0,
        strike_band_points=500.0,
        max_subscriptions=3,  # 1 slot spot + max 2 option contracts -> 24500 CE/PE kept
        include_spot_subscription=True,
    )
    assert capped.truncated_for_subscription_limit
    assert {c.instrument_token for c in capped.contracts} == {"1003", "1004"}

    with pytest.raises(ScripMasterError, match="missing required columns"):
        parse_nse_fo_scrip_master_csv("foo,bar\n1,2\n")


class _MockFakeSdk:
    def __init__(self, *, csv_text: str, ws_sequence: list[Any] | None = None) -> None:
        self.csv_text = csv_text
        self.ws_sequence = ws_sequence or []
        self.ws_calls = 0
        self.historical_calls: list[str] = []
        self.scrip_master_calls = 0

    def scrip_master(self, exchange_segment: str | None = None) -> str | dict[str, Any]:
        self.scrip_master_calls += 1
        return "https://example.invalid/nse_fo.csv"

    def search_scrip(
        self,
        exchange_segment: str = "",
        symbol: str = "",
        expiry: str | None = None,
        option_type: str | None = None,
        strike_price: str | None = None,
        ignore_50multiple: bool = True,
    ) -> dict[str, Any]:
        return {"data": []}

    def quotes(
        self,
        instrument_tokens: list[dict[str, str]] | None = None,
        quote_type: str | None = None,
    ) -> dict[str, Any]:
        return {"data": [{"ltp": 24500.0}]}

    def expiries(
        self,
        exchange: str,
        underlying: str,
        instrument_type: str | None = None,
    ) -> dict[str, Any]:
        return {"data": []}

    def option_chain(
        self,
        exchange: str,
        underlying: str,
        expiry: str | None = None,
        instrument_type: str | None = None,
        count: int | None = None,
    ) -> dict[str, Any]:
        return {"data": []}

    def historical_data(
        self,
        neosymbol: str,
        interval: str,
        from_date: str,
        to_date: str,
    ) -> dict[str, Any]:
        self.historical_calls.append(neosymbol)
        if neosymbol == "nse_cm|Nifty 50":
            return {
                "data": {
                    "candles": [
                        ["2026-04-08 09:15:00", 24480.0, 24505.0, 24470.0, 24500.0, 0, 0],
                        ["2026-04-08 09:16:00", 24500.0, 24515.0, 24495.0, 24510.0, 0, 0],
                    ]
                }
            }
        # Simulate API supporting option 1003 and rejecting others as unsupported
        if neosymbol.endswith("|1003"):
            return {
                "data": {
                    "candles": [
                        ["2026-04-08 09:15:00", 145.0, 152.0, 144.0, 150.0, 1200, 50000],
                    ]
                }
            }
        return {"Error": "Intraday 1min option history not enabled"}

    def totp_login(
        self,
        mobile_number: str | None = None,
        ucc: str | None = None,
        totp: str | None = None,
    ) -> dict[str, Any]:
        return {"data": {"token": "view-tok", "sid": "view-sid"}}

    def totp_validate(self, mpin: str | None = None) -> dict[str, Any]:
        return {"data": {"token": "edit-tok", "sid": "edit-sid"}}

    def create_websocket(self, url: str | None = None, **kwargs: Any) -> Any:
        ws = self.ws_sequence[self.ws_calls]
        self.ws_calls += 1
        return ws


class _MockWebSocket:
    def __init__(
        self,
        events: list[Any],
        *,
        fail_after: bool = False,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        self.events = events
        self.fail_after = fail_after
        self.stop_event = stop_event
        self.index_subscriptions: list[list[tuple[str, str]]] = []
        self.scrip_subscriptions: list[list[tuple[str, str]]] = []
        self.scrip_unsubscriptions: list[list[tuple[str, str]]] = []
        self.depth_subscriptions: list[list[tuple[str, str]]] = []
        self.depth_unsubscriptions: list[list[tuple[str, str]]] = []
        self._idx = 0

    async def __aenter__(self) -> _MockWebSocket:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def subscribe_index(self, tokens: list[Any]) -> None:
        self.index_subscriptions.append(
            [(t.exchange_segment, t.instrument_token) for t in tokens]
        )

    async def subscribe_scrips(self, tokens: list[Any]) -> None:
        self.scrip_subscriptions.append(
            [(t.exchange_segment, t.instrument_token) for t in tokens]
        )

    async def unsubscribe_scrips(self, tokens: list[Any]) -> None:
        self.scrip_unsubscriptions.append(
            [(t.exchange_segment, t.instrument_token) for t in tokens]
        )

    async def subscribe_depth(self, tokens: list[Any]) -> None:
        self.depth_subscriptions.append(
            [(t.exchange_segment, t.instrument_token) for t in tokens]
        )

    async def unsubscribe_depth(self, tokens: list[Any]) -> None:
        self.depth_unsubscriptions.append(
            [(t.exchange_segment, t.instrument_token) for t in tokens]
        )

    def __aiter__(self) -> _MockWebSocket:
        self._idx = 0
        return self

    async def __anext__(self) -> Any:
        if self._idx >= len(self.events):
            if self.fail_after:
                raise ConnectionError("Simulated WebSocket drop")
            if self.stop_event is not None:
                self.stop_event.set()
            raise StopAsyncIteration
        item = self.events[self._idx]
        self._idx += 1
        return item


def _make_dummy_env_creds(tmp_path: Path) -> Path:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "NEO_CONSUMER_KEY=key1",
                "NEO_MOBILE_NUMBER=+919000000000",
                "NEO_UCC=UCC1",
                "NEO_MPIN=1111",
            ]
        ),
        encoding="utf-8",
    )
    return env_file


def _make_sfeed_index(spot: float, ts_epoch: int) -> SFeedIndex:
    return SFeedIndex(
        exchange_segment="nse_cm",
        instrument_token="Nifty 50",
        trading_symbol="Nifty 50",
        name="Nifty 50",
        last_traded_price=spot,
        open_price=spot - 20.0,
        high_price=spot + 20.0,
        low_price=spot - 30.0,
        close_price=spot - 10.0,
        change=10.0,
        net_change_percent=0.04,
        yearly_high=26277.0,
        yearly_low=21743.0,
        last_trade_time=ts_epoch,
        precision=2,
        multiplier=1.0,
    )


def _make_sfeed_scrip(
    *,
    token: str,
    symbol: str,
    ltp: float,
    bid: float,
    ask: float,
    ts_epoch: int,
    volume: int = 12000,
    oi: int = 95000,
) -> SFeedScrip:
    return SFeedScrip(
        exchange_segment="nse_fo",
        instrument_token=token,
        trading_symbol=symbol,
        level=4,
        last_traded_price=ltp,
        open_price=ltp - 5.0,
        high_price=ltp + 10.0,
        low_price=ltp - 10.0,
        close_price=ltp - 2.0,
        average_trade_price=ltp,
        last_trade_time=ts_epoch,
        last_update_time=ts_epoch,
        last_trade_qty=65,
        total_buy_quantity=650,
        total_sell_quantity=650,
        volume_traded_today=volume,
        open_interest=oi,
        net_change=2.0,
        net_change_percent=1.3,
        upper_circuit_limit=5000.0,
        lower_circuit_limit=0.05,
        yearly_high=500.0,
        yearly_low=1.0,
        total_traded_value=ltp * volume,
        market_lot=65,
        precision=2,
        multiplier=1,
        buy=[DepthLevel(quantity=130, price=bid, orders=2)],
        sell=[DepthLevel(quantity=130, price=ask, orders=2)],
    )


def test_scrip_master_cache_and_candle_backfill(tmp_path: Path) -> None:
    """Scrip master caches daily CSV/Parquet; candle backfill gracefully handles option gaps."""
    fake_sdk: MarketDataSdkProtocol = _MockFakeSdk(csv_text=_sample_nse_fo_csv())
    assert isinstance(fake_sdk, _MockFakeSdk)
    creds = load_kotak_credentials(env_path=_make_dummy_env_creds(tmp_path), environ={})
    client = KotakDataOnlyClient(
        creds,
        sdk_client=fake_sdk,
        http_get_fn=lambda _url: _sample_nse_fo_csv(),
    )

    cache_dir = tmp_path / "scrip_cache"
    df1 = ensure_daily_scrip_master(client, trade_date=date(2026, 4, 8), cache_dir=cache_dir)
    df2 = ensure_daily_scrip_master(client, trade_date=date(2026, 4, 8), cache_dir=cache_dir)
    assert fake_sdk.scrip_master_calls == 1
    assert df1.equals(df2)

    universe = select_nearest_expiry_band(
        df1, as_of_date=date(2026, 4, 8), spot_price=24500.0, strike_band_points=500.0
    )
    result = backfill_today_candles(
        client,
        trade_date=date(2026, 4, 8),
        spot_exchange_segment="nse_cm",
        spot_instrument_token="Nifty 50",
        universe=universe,
    )
    assert result.spot_bars_count == 2
    assert result.option_symbols_succeeded == 1
    assert len(result.option_symbols_unsupported_or_empty) == 5

    store = TickParquetStore(tmp_path / "ticks")
    paths = store.save_candles(result.candles_df)
    assert len(paths) == 1
    loaded = store.load_candles(date(2026, 4, 8))
    assert loaded.height == 3


def test_websocket_feed_reconnect_resubscribe_and_rebalance(tmp_path: Path) -> None:
    """WS drop triggers reconnect, full resubscription, strike rebalance, and Parquet writes."""
    stop_event = asyncio.Event()
    t_base = 1775620200  # 2026-04-08 intraday epoch

    idx_t1 = _make_sfeed_index(24500.0, t_base)
    opt_t1 = _make_sfeed_scrip(
        token="1003",
        symbol="NIFTY09APR24500CE",
        ltp=155.0,
        bid=154.5,
        ask=155.5,
        ts_epoch=t_base + 1,
    )
    # After reconnect, spot jumps +250 pts (> 50 rebalance), bringing 25200CE into +-500 band.
    idx_t2 = _make_sfeed_index(24750.0, t_base + 300)
    opt_t2 = _make_sfeed_scrip(
        token="1007",
        symbol="NIFTY09APR25200CE",
        ltp=42.0,
        bid=41.5,
        ask=42.5,
        ts_epoch=t_base + 301,
        volume=5000,
        oi=60000,
    )

    ws1 = _MockWebSocket([idx_t1, opt_t1], fail_after=True, stop_event=stop_event)
    ws2 = _MockWebSocket([idx_t2, opt_t2], fail_after=False, stop_event=stop_event)
    fake_sdk = _MockFakeSdk(csv_text=_sample_nse_fo_csv(), ws_sequence=[ws1, ws2])

    creds = load_kotak_credentials(env_path=_make_dummy_env_creds(tmp_path), environ={})
    client = KotakDataOnlyClient(creds, sdk_client=fake_sdk)
    client.authenticate_2fa(totp="123456")

    cfg = KotakPaperConfig(
        data_paths=KotakPaperDataPathsConfig(
            scrip_master_dir=tmp_path / "scrip",
            ticks_dir=tmp_path / "ticks",
            paper_state_dir=tmp_path / "paper",
        ),
        paper_broker=KotakPaperBrokerConfig(starting_cash_inr=100_000.0),
        ws_reconnect_delay_sec=1,
        ws_max_reconnect_attempts=3,
        quote_level="touch",
    )
    scrip_df = parse_nse_fo_scrip_master_csv(_sample_nse_fo_csv())
    store = TickParquetStore(cfg.data_paths.ticks_dir)

    timestamps = iter(
        [
            datetime(2026, 4, 8, 9, 20, 0),
            datetime(2026, 4, 8, 9, 20, 1),
            datetime(2026, 4, 8, 9, 25, 0),
            datetime(2026, 4, 8, 9, 25, 1),
            datetime(2026, 4, 8, 9, 25, 2),
        ]
    )
    runner = KotakMarketFeedRunner(
        client=client,
        config=cfg,
        scrip_df=scrip_df,
        tick_store=store,
        trade_date=date(2026, 4, 8),
        initial_spot=None,
        clock_fn=lambda: next(timestamps, datetime(2026, 4, 8, 9, 25, 5)),
        batch_flush_size=2,
        reconnect_delay_override=0.01,
    )

    total = asyncio.run(runner.run(stop_event=stop_event))
    assert total == 4
    assert runner.reconnect_events == 1
    assert ws1.index_subscriptions == [[("nse_cm", "Nifty 50")]]
    assert len(ws1.scrip_subscriptions) == 1
    # On reconnect ws2 resubscribes both index & current option universe, then rebalances for 24750
    assert ws2.index_subscriptions == [[("nse_cm", "Nifty 50")]]
    assert len(ws2.scrip_subscriptions) >= 2
    added_after_move = {tok for batch in ws2.scrip_subscriptions for _seg, tok in batch}
    assert "1007" in added_after_move  # 25200CE newly brought into +-500 band around 24750
    removed_after_move = {tok for batch in ws2.scrip_unsubscriptions for _seg, tok in batch}
    assert {"1001", "1002"} <= removed_after_move  # 24000CE/PE left +-500 band

    saved = store.load_ticks(date(2026, 4, 8))
    assert saved.height == 4
    opt_saved = saved.filter(saved["instrument_kind"] == "OPTION")
    assert opt_saved.get_column("bid").to_list() == [154.5, 41.5]
    assert opt_saved.get_column("ask").to_list() == [155.5, 42.5]


def test_silent_after_hours_ws_stops_cleanly_on_stop_event(tmp_path: Path) -> None:
    """Stop event terminates an idle WS (no incoming ticks after market close) cleanly."""
    stop_event = asyncio.Event()
    closed = False

    class _SilentIdleWs(_MockWebSocket):
        async def __anext__(self) -> Any:
            # Simulates idle SFeedWebSocket waiting indefinitely for market ticks
            await asyncio.Future()

        async def close(self) -> None:
            nonlocal closed
            closed = True

    ws = _SilentIdleWs([])
    fake_sdk = _MockFakeSdk(csv_text=_sample_nse_fo_csv(), ws_sequence=[ws])
    creds = load_kotak_credentials(env_path=_make_dummy_env_creds(tmp_path), environ={})
    client = KotakDataOnlyClient(creds, sdk_client=fake_sdk)
    client.authenticate_2fa(totp="123456")

    cfg = KotakPaperConfig(
        data_paths=KotakPaperDataPathsConfig(
            scrip_master_dir=tmp_path / "scrip",
            ticks_dir=tmp_path / "ticks",
            paper_state_dir=tmp_path / "paper",
        ),
        ws_max_reconnect_attempts=0,
        quote_level="touch",
    )
    scrip_df = parse_nse_fo_scrip_master_csv(_sample_nse_fo_csv())
    store = TickParquetStore(cfg.data_paths.ticks_dir)
    runner = KotakMarketFeedRunner(
        client=client,
        config=cfg,
        scrip_df=scrip_df,
        tick_store=store,
        trade_date=date(2026, 4, 8),
        initial_spot=24500.0,
    )

    async def _run_then_stop() -> int:
        task = asyncio.create_task(runner.run(stop_event=stop_event))
        await asyncio.sleep(0.05)
        stop_event.set()
        return await asyncio.wait_for(task, timeout=1.0)

    count = asyncio.run(_run_then_stop())
    assert count == 0
    assert closed


def test_auth_diagnostics_validates_formats_and_never_leaks_secrets(tmp_path: Path) -> None:
    """Auth diagnostics catch malformed env/session fields without exposing raw secrets."""
    import json

    from backend.broker.kotak.client import diagnose_auth_setup

    bad_env = tmp_path / "bad.env"
    bad_env.write_text(
        "\n".join(
            [
                "NEO_CONSUMER_KEY=your_consumer_key_here",
                "NEO_MOBILE_NUMBER=9876543210",
                "NEO_UCC=00000000-0000-0000-0000-000000000000",
                "NEO_MPIN=12ab",
            ]
        ),
        encoding="utf-8",
    )
    sess_file = tmp_path / "session_state.json"
    sess_file.write_text(
        json.dumps(
            {
                "trading_token": "secret-jwt-tok",
                "trading_sid": "secret-sid-val",
                "base_url": "https://e43.kotaksecurities.com",
                "feed_url": "wss://sfeed.kotaksecurities.com/apifeed",
                "data_center": "E43",
                "expires_at_epoch": 1_000,
                "ucc": "OTHER1",
            }
        ),
        encoding="utf-8",
    )
    rep = diagnose_auth_setup(env_path=bad_env, session_path=sess_file, environ={}, now_epoch=5_000)
    assert not rep.all_checks_passed
    by_name = {c.check_name: c for c in rep.checks}
    assert not by_name["NEO_CONSUMER_KEY"].passed
    assert not by_name["NEO_MOBILE_NUMBER"].passed
    assert not by_name["NEO_UCC"].passed
    assert not by_name["NEO_MPIN"].passed
    assert not by_name["SESSION_CACHE"].passed

    rep_json = rep.model_dump_json()
    for secret in ("9876543210", "00000000-0000", "12ab", "secret-jwt-tok", "secret-sid-val"):
        assert secret not in rep_json

    good_env = tmp_path / "good.env"
    good_env.write_text(
        "\n".join(
            [
                "NEO_CONSUMER_KEY=abcd1234-5678-90ef-1234-567890abcdef",
                "NEO_MOBILE_NUMBER=+919876543210",
                "NEO_UCC=AB123",
                "NEO_MPIN=654321",
            ]
        ),
        encoding="utf-8",
    )
    good_sess = tmp_path / "good_session.json"
    good_sess.write_text(
        json.dumps(
            {
                "trading_token": "secret-jwt-tok",
                "trading_sid": "secret-sid-val",
                "base_url": "https://e43.kotaksecurities.com",
                "data_center": "E43",
                "expires_at_epoch": 9_000,
                "ucc": "AB123",
            }
        ),
        encoding="utf-8",
    )
    ok_rep = diagnose_auth_setup(
        env_path=good_env,
        session_path=good_sess,
        environ={},
        now_epoch=5_000,
    )
    assert ok_rep.all_checks_passed
    assert "abcd1234" not in ok_rep.model_dump_json()
    assert "654321" not in ok_rep.model_dump_json()


def test_candle_backfill_skips_cached_flushes_and_pauses_on_429(tmp_path: Path) -> None:
    """Resumable backfill skips cached symbols, flushes incrementally, and pauses on 429s."""
    import polars as pl

    from backend.broker.kotak.candles import CANDLE_POLARS_SCHEMA

    parsed = parse_nse_fo_scrip_master_csv(_sample_nse_fo_csv())
    universe = select_nearest_expiry_band(
        parsed, as_of_date=date(2026, 4, 8), spot_price=24500.0, strike_band_points=500.0
    )

    # Pre-cache spot + option 1001 with 2 bars each (>= min_cached_bars_complete=2).
    cached_rows = [
        {
            "timestamp_ist": datetime(2026, 4, 8, 9, 15, 0),
            "trade_date": date(2026, 4, 8),
            "exchange_segment": "nse_cm",
            "instrument_token": "Nifty 50",
            "trading_symbol": "Nifty 50",
            "interval": "1min",
            "open": 24500.0,
            "high": 24510.0,
            "low": 24490.0,
            "close": 24505.0,
            "volume": 0,
            "open_interest": 0,
            "fetched_at_ist": datetime(2026, 4, 8, 9, 20, 0),
        },
        {
            "timestamp_ist": datetime(2026, 4, 8, 9, 16, 0),
            "trade_date": date(2026, 4, 8),
            "exchange_segment": "nse_cm",
            "instrument_token": "Nifty 50",
            "trading_symbol": "Nifty 50",
            "interval": "1min",
            "open": 24505.0,
            "high": 24515.0,
            "low": 24500.0,
            "close": 24510.0,
            "volume": 0,
            "open_interest": 0,
            "fetched_at_ist": datetime(2026, 4, 8, 9, 20, 0),
        },
        {
            "timestamp_ist": datetime(2026, 4, 8, 9, 15, 0),
            "trade_date": date(2026, 4, 8),
            "exchange_segment": "nse_fo",
            "instrument_token": "1001",
            "trading_symbol": "NIFTY09APR24000CE",
            "interval": "1min",
            "open": 520.0,
            "high": 525.0,
            "low": 518.0,
            "close": 522.0,
            "volume": 100,
            "open_interest": 5000,
            "fetched_at_ist": datetime(2026, 4, 8, 9, 20, 0),
        },
        {
            "timestamp_ist": datetime(2026, 4, 8, 9, 16, 0),
            "trade_date": date(2026, 4, 8),
            "exchange_segment": "nse_fo",
            "instrument_token": "1001",
            "trading_symbol": "NIFTY09APR24000CE",
            "interval": "1min",
            "open": 522.0,
            "high": 528.0,
            "low": 520.0,
            "close": 525.0,
            "volume": 150,
            "open_interest": 5100,
            "fetched_at_ist": datetime(2026, 4, 8, 9, 20, 0),
        },
    ]
    existing_df = pl.DataFrame(cached_rows, schema=CANDLE_POLARS_SCHEMA)

    class _RateLimitSdk(_MockFakeSdk):
        def __init__(self) -> None:
            super().__init__(csv_text="")
            self.tok_1002_hits = 0

        def historical_data(
            self,
            neosymbol: str,
            interval: str,
            from_date: str,
            to_date: str,
        ) -> dict[str, Any]:
            self.historical_calls.append(neosymbol)
            if neosymbol.endswith("|1002"):
                self.tok_1002_hits += 1
                if self.tok_1002_hits == 1:
                    return {"error": True, "message": "429 Rate limit exceeded"}
                return {
                    "data": {
                        "candles": [
                            ["2026-04-08 09:15:00", 12.0, 13.0, 11.5, 12.5, 500, 1000],
                        ]
                    }
                }
            # Remaining tokens always return 429 to trigger circuit breaker
            return {"error": True, "message": "429 Rate limit exceeded"}

    sdk = _RateLimitSdk()
    creds = load_kotak_credentials(env_path=_make_dummy_env_creds(tmp_path), environ={})
    client = KotakDataOnlyClient(creds, sdk_client=sdk)

    sleeps: list[float] = []
    flushed_counts: list[int] = []
    res = backfill_today_candles(
        client,
        trade_date=date(2026, 4, 8),
        spot_exchange_segment="nse_cm",
        spot_instrument_token="Nifty 50",
        universe=universe,
        request_delay_sec=0.5,
        existing_candles_df=existing_df,
        skip_cached_symbols=True,
        min_cached_bars_complete=2,
        max_retries=1,
        retry_backoff_sec=2.0,
        max_delay_sec=5.0,
        flush_every_n_symbols=1,
        max_consecutive_rate_limits=2,
        on_chunk_fn=lambda chunk: flushed_counts.append(chunk.height),
        sleep_fn=sleeps.append,
    )
    assert "nse_cm|Nifty 50" not in sdk.historical_calls
    assert "nse_fo|1001" not in sdk.historical_calls
    assert res.spot_bars_count == 2
    assert res.option_symbols_skipped_cached == 1
    assert res.option_symbols_succeeded == 1
    assert flushed_counts == [1]
    assert res.stopped_early_on_rate_limit is True
    # 1003, 1004 hit 429 (circuit breaker trips at 2); 1005, 1006 deferred
    assert len(res.rate_limited_symbols) == 4
    assert 2.0 in sleeps  # Exponential retry backoff used on 429


def test_futures_spread_subscription_and_normalization(tmp_path: Path) -> None:
    """Runner subscribes nearest future and tags its L1 ticks as instrument_kind='FUTURE'."""
    from backend.broker.kotak.scrip_master import (
        parse_futures_chain_payload,
        select_nearest_futures_contract,
    )

    parsed_all = parse_nse_fo_scrip_master_csv(_sample_nse_fo_csv(), include_futures=True)
    fut = select_nearest_futures_contract(parsed_all, as_of_date=date(2026, 4, 8))
    assert fut is not None
    assert fut.instrument_token == "1010"
    assert fut.option_type == "XX"

    chain_df = parse_futures_chain_payload(
        {
            "common_data": {"mktLot": "65", "unlSymbol": "NIFTY", "exSeg": "nse_fo"},
            "futures": [
                {
                    "inst": {
                        "neoSymbol": "nse_fo|77777",
                        "symbol": "NIFTY09APRFUT",
                        "exp": "2026-04-09",
                    }
                }
            ],
        }
    )
    assert chain_df.height == 1
    assert chain_df.get_column("option_type").to_list() == ["XX"]

    stop_event = asyncio.Event()
    t_base = 1775620200
    fut_tick_msg = _make_sfeed_scrip(
        token="1010",
        symbol="NIFTY09APRFUT",
        ltp=24550.0,
        bid=24549.5,
        ask=24550.5,
        ts_epoch=t_base + 1,
    )
    ws = _MockWebSocket([fut_tick_msg], fail_after=False, stop_event=stop_event)
    fake_sdk = _MockFakeSdk(csv_text=_sample_nse_fo_csv(), ws_sequence=[ws])
    creds = load_kotak_credentials(env_path=_make_dummy_env_creds(tmp_path), environ={})
    client = KotakDataOnlyClient(creds, sdk_client=fake_sdk)
    client.authenticate_2fa(totp="123456")

    cfg = KotakPaperConfig(
        data_paths=KotakPaperDataPathsConfig(
            scrip_master_dir=tmp_path / "scrip",
            ticks_dir=tmp_path / "ticks",
            paper_state_dir=tmp_path / "paper",
        ),
        ws_max_reconnect_attempts=0,
        quote_level="touch",
    )
    scrip_df = parse_nse_fo_scrip_master_csv(_sample_nse_fo_csv())
    store = TickParquetStore(cfg.data_paths.ticks_dir)
    runner = KotakMarketFeedRunner(
        client=client,
        config=cfg,
        scrip_df=scrip_df,
        tick_store=store,
        trade_date=date(2026, 4, 8),
        initial_spot=24500.0,
        futures_contract=fut,
        clock_fn=lambda: datetime(2026, 4, 8, 9, 20, 1),
    )
    count = asyncio.run(runner.run(stop_event=stop_event))
    assert count == 1
    saved = store.load_ticks(date(2026, 4, 8))
    assert saved.get_column("instrument_kind").to_list() == ["FUTURE"]
    assert saved.get_column("bid").to_list() == [24549.5]
    assert saved.get_column("ask").to_list() == [24550.5]
    # Futures subscription sent alongside spot + options.
    all_sub_toks = {tok for batch in ws.scrip_subscriptions for _seg, tok in batch}
    assert "1010" in all_sub_toks


def test_get_quotes_wraps_live_list_payload(tmp_path: Path) -> None:
    """Regression: Kotak Neo live REST quotes returns a bare list; wrap as {'data': raw}."""
    from backend.broker.kotak.feed import extract_spot_from_quotes_payload

    class _ListQuotesSdk(_MockFakeSdk):
        def quotes(  # type: ignore[override]
            self,
            instrument_tokens: list[dict[str, str]] | None = None,
            quote_type: str | None = None,
        ) -> list[dict[str, Any]]:
            return [
                {
                    "display_symbol": "Nifty 50-IN",
                    "exchange_token": "Nifty 50",
                    "ltp": "25407.3500",
                    "depth": {"buy": [{"price": "0"}], "sell": [{"price": "0"}]},
                },
                {
                    "display_symbol": "NIFTY26DECFUT",
                    "exchange_token": "58875",
                    "ltp": "25465.0000",
                    "depth": {
                        "buy": [{"price": "25460.0000", "quantity": "130"}],
                        "sell": [{"price": "25465.0000", "quantity": "195"}],
                    },
                },
            ]

    creds = load_kotak_credentials(env_path=_make_dummy_env_creds(tmp_path), environ={})
    client = KotakDataOnlyClient(creds, sdk_client=_ListQuotesSdk(csv_text=""))
    payload = client.get_quotes([{"exchange_segment": "nse_cm", "instrument_token": "Nifty 50"}])
    assert isinstance(payload, dict)
    assert isinstance(payload["data"], list)
    assert len(payload["data"]) == 2
    assert extract_spot_from_quotes_payload(payload) == pytest.approx(25407.35)
    assert payload["data"][1]["depth"]["buy"][0]["price"] == "25460.0000"
    assert payload["data"][1]["depth"]["sell"][0]["price"] == "25465.0000"


def test_scrip_master_parses_live_nse1980_expiry_epochs() -> None:
    """Regression: live Kotak nse_fo pExpiryDate uses 1980-01-01 epoch (+315_532_800s)."""
    csv_text = "\n".join(
        [
            "pSymbol, pTrdSymbol, pSymbolName, pOptionType, "
            "pExpiryDate, dStrikePrice;, lLotSize, pExchSeg",
            "58526, NIFTY26DEC22900CE, NIFTY, CE, 1483021800, 2290000, 65, nse_fo",
            "58527, NIFTY27JAN22650CE, NIFTY, CE, 1485354600, 2265000, 65, nse_fo",
        ]
    )
    parsed = parse_nse_fo_scrip_master_csv(csv_text)
    assert parsed.get_column("expiry_date").to_list() == [
        date(2026, 12, 29),
        date(2027, 1, 25),
    ]


def test_depth_mode_subscribes_level8_and_persists_5_levels(tmp_path: Path) -> None:
    """Level-8 depth capture calls subscribe_depth and stores all 5 bid/ask levels."""
    import json

    from neo_api_client.websocket.feed.models import DepthLevel

    from backend.broker.kotak.scrip_master import select_nearest_futures_contract

    parsed = parse_nse_fo_scrip_master_csv(_sample_nse_fo_csv(), include_futures=True)
    fut = select_nearest_futures_contract(parsed, as_of_date=date(2026, 4, 8))
    assert fut is not None

    stop_event = asyncio.Event()
    t_base = 1775620200
    msg = _make_sfeed_scrip(
        token="1003",
        symbol="NIFTY09APR24500CE",
        ltp=150.0,
        bid=149.9,
        ask=150.1,
        ts_epoch=t_base + 1,
    )
    msg = msg.model_copy(
        update={
            "level": 8,
            "buy": [
                DepthLevel(price=149.9 - i * 0.05, quantity=65 * (i + 1), orders=i + 1)
                for i in range(5)
            ],
            "sell": [
                DepthLevel(price=150.1 + i * 0.05, quantity=130 * (i + 1), orders=i + 2)
                for i in range(5)
            ],
        }
    )
    ws = _MockWebSocket([msg], fail_after=False, stop_event=stop_event)
    fake_sdk = _MockFakeSdk(csv_text=_sample_nse_fo_csv(), ws_sequence=[ws])
    creds = load_kotak_credentials(env_path=_make_dummy_env_creds(tmp_path), environ={})
    client = KotakDataOnlyClient(creds, sdk_client=fake_sdk)
    client.authenticate_2fa(totp="123456")

    cfg = KotakPaperConfig(
        data_paths=KotakPaperDataPathsConfig(
            scrip_master_dir=tmp_path / "scrip",
            ticks_dir=tmp_path / "ticks",
            paper_state_dir=tmp_path / "paper",
        ),
        ws_max_reconnect_attempts=0,
        quote_level="depth",
    )
    store = TickParquetStore(cfg.data_paths.ticks_dir)
    runner = KotakMarketFeedRunner(
        client=client,
        config=cfg,
        scrip_df=parse_nse_fo_scrip_master_csv(_sample_nse_fo_csv()),
        tick_store=store,
        trade_date=date(2026, 4, 8),
        initial_spot=24500.0,
        futures_contract=fut,
        clock_fn=lambda: datetime(2026, 4, 8, 9, 20, 1),
    )
    assert asyncio.run(runner.run(stop_event=stop_event)) == 1
    assert ws.depth_subscriptions
    assert not ws.scrip_subscriptions
    saved = store.load_ticks(date(2026, 4, 8))
    assert saved.get_column("depth_level").to_list() == [8]
    assert saved.get_column("bid_orders").to_list() == [1]
    assert saved.get_column("ask_orders").to_list() == [2]
    bids = json.loads(saved.get_column("depth_bids_json").to_list()[0])
    asks = json.loads(saved.get_column("depth_asks_json").to_list()[0])
    assert len(bids) == 5
    assert len(asks) == 5
    assert bids[0] == [149.9, 65, 1]
    assert asks[4] == [pytest.approx(150.3), 650, 6]


def test_multi_expiry_band_selection_and_budget_priority() -> None:
    """expiry_count=2 returns both expiries and prioritizes front expiry on truncation."""
    parsed = parse_nse_fo_scrip_master_csv(_sample_nse_fo_csv())
    multi = select_nearest_expiry_band(
        parsed,
        as_of_date=date(2026, 4, 8),
        spot_price=24500.0,
        strike_band_points=500.0,
        max_subscriptions=1000,
        expiry_count=2,
    )
    assert multi.expiries == (date(2026, 4, 9), date(2026, 4, 16))
    assert multi.nearest_expiry == date(2026, 4, 9)
    assert len(multi.contracts) == 7  # 6 front expiry + 1 second expiry

    capped = select_nearest_expiry_band(
        parsed,
        as_of_date=date(2026, 4, 8),
        spot_price=24500.0,
        strike_band_points=500.0,
        max_subscriptions=4,  # 1 spot + 3 options -> front expiry only
        expiry_count=2,
    )
    assert capped.truncated_for_subscription_limit
    assert all(c.expiry_date == date(2026, 4, 9) for c in capped.contracts)


def test_tick_store_loads_legacy_l1_and_depth_partitions(tmp_path: Path) -> None:
    """Legacy L1-only Parquet partitions load seamlessly alongside level-8 partitions."""
    import polars as pl

    from backend.broker.kotak.storage import MarketTick

    store = TickParquetStore(tmp_path / "ticks")
    legacy_path = store.tick_path(date(2026, 4, 7))
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [
            {
                "received_at_ist": datetime(2026, 4, 7, 10, 0, 0),
                "exchange_time_ist": datetime(2026, 4, 7, 10, 0, 0),
                "has_exchange_time": True,
                "trade_date": date(2026, 4, 7),
                "instrument_kind": "OPTION",
                "exchange_segment": "nse_fo",
                "instrument_token": "1003",
                "trading_symbol": "NIFTY09APR24500CE",
                "expiry_date": date(2026, 4, 9),
                "strike_price": 24500.0,
                "option_type": "CE",
                "lot_size": 65,
                "ltp": 120.0,
                "bid": 119.5,
                "bid_qty": 65,
                "ask": 120.5,
                "ask_qty": 65,
                "volume": 1000,
                "open_interest": 5000,
                "spot_at_tick": 24500.0,
                "sequence_no": 1,
            }
        ]
    ).write_parquet(legacy_path)

    store.append_ticks(
        [
            MarketTick(
                received_at_ist=datetime(2026, 4, 8, 10, 0, 0),
                exchange_time_ist=datetime(2026, 4, 8, 10, 0, 0),
                trade_date=date(2026, 4, 8),
                instrument_kind="OPTION",
                exchange_segment="nse_fo",
                instrument_token="1003",
                trading_symbol="NIFTY09APR24500CE",
                expiry_date=date(2026, 4, 9),
                strike_price=24500.0,
                option_type="CE",
                lot_size=65,
                ltp=121.0,
                bid=120.8,
                bid_qty=130,
                ask=121.2,
                ask_qty=130,
                bid_orders=2,
                ask_orders=3,
                depth_level=8,
                depth_bids_json="[[120.8,130,2]]",
                depth_asks_json="[[121.2,130,3]]",
            )
        ]
    )
    combined = store.load_ticks()
    assert combined.height == 2
    assert combined.get_column("depth_level").to_list() == [4, 8]


def test_tick_store_chunked_append_and_compact_day(tmp_path: Path) -> None:
    """append_ticks writes O(1) part chunks; compact_day merges legacy + chunks via sink."""
    import polars as pl

    from backend.broker.kotak.storage import MarketTick

    d = date(2026, 4, 8)
    store = TickParquetStore(tmp_path / "ticks")
    assert not store.has_ticks(d)

    # Seed 3 separate chunk flushes — canonical ticks.parquet must NOT be rewritten yet.
    for seq in (1, 2, 3):
        store.append_ticks(
            [
                MarketTick(
                    received_at_ist=datetime(2026, 4, 8, 10, 0, seq),
                    exchange_time_ist=datetime(2026, 4, 8, 10, 0, seq),
                    trade_date=d,
                    instrument_kind="OPTION",
                    exchange_segment="nse_fo",
                    instrument_token="1003",
                    trading_symbol="NIFTY09APR24500CE",
                    expiry_date=date(2026, 4, 9),
                    strike_price=24500.0,
                    option_type="CE",
                    lot_size=65,
                    ltp=120.0 + seq,
                    bid=119.9 + seq,
                    bid_qty=65,
                    ask=120.1 + seq,
                    ask_qty=65,
                    depth_level=8,
                    sequence_no=seq,
                )
            ]
        )

    assert not store.tick_path(d).exists()
    assert store.has_ticks(d)
    assert store.list_tick_dates() == [d]
    assert len(list(store.parts_dir(d).glob("part-*.parquet"))) == 3
    loaded_before = store.load_ticks(d)
    assert loaded_before.height == 3
    assert loaded_before.get_column("sequence_no").to_list() == [1, 2, 3]

    # Seed a legacy L1-only ticks.parquet alongside uncompacted chunks and compact cleanly.
    pl.DataFrame(
        [
            {
                "received_at_ist": datetime(2026, 4, 8, 9, 59, 0),
                "exchange_time_ist": datetime(2026, 4, 8, 9, 59, 0),
                "has_exchange_time": True,
                "trade_date": d,
                "instrument_kind": "OPTION",
                "exchange_segment": "nse_fo",
                "instrument_token": "1003",
                "trading_symbol": "NIFTY09APR24500CE",
                "expiry_date": date(2026, 4, 9),
                "strike_price": 24500.0,
                "option_type": "CE",
                "lot_size": 65,
                "ltp": 119.0,
                "bid": 118.9,
                "bid_qty": 65,
                "ask": 119.1,
                "ask_qty": 65,
                "volume": 100,
                "open_interest": 200,
                "spot_at_tick": 24500.0,
                "sequence_no": 0,
            }
        ]
    ).write_parquet(store.tick_path(d))

    compacted = store.compact_day(d)
    assert compacted == store.tick_path(d)
    assert store.tick_path(d).exists()
    assert not store.parts_dir(d).exists()
    loaded_after = store.load_ticks(d)
    assert loaded_after.height == 4
    assert loaded_after.get_column("sequence_no").to_list() == [0, 1, 2, 3]
    assert loaded_after.get_column("depth_level").to_list() == [4, 8, 8, 8]


def test_feed_runner_flushes_in_thread_and_compacts_on_clean_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_flush_buffer offloads append_ticks via asyncio.to_thread; clean stop compacts day."""
    called_via_thread: list[str] = []
    real_to_thread = asyncio.to_thread

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        called_via_thread.append(getattr(func, "__name__", repr(func)))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr("backend.broker.kotak.feed.asyncio.to_thread", _spy_to_thread)

    stop_event = asyncio.Event()
    t_base = 1775620200
    msg = _make_sfeed_scrip(
        token="1003",
        symbol="NIFTY09APR24500CE",
        ltp=150.0,
        bid=149.9,
        ask=150.1,
        ts_epoch=t_base + 1,
    )
    ws = _MockWebSocket([msg], fail_after=False, stop_event=stop_event)
    fake_sdk = _MockFakeSdk(csv_text=_sample_nse_fo_csv(), ws_sequence=[ws])
    creds = load_kotak_credentials(env_path=_make_dummy_env_creds(tmp_path), environ={})
    client = KotakDataOnlyClient(creds, sdk_client=fake_sdk)
    client.authenticate_2fa(totp="123456")

    cfg = KotakPaperConfig(
        data_paths=KotakPaperDataPathsConfig(
            scrip_master_dir=tmp_path / "scrip",
            ticks_dir=tmp_path / "ticks",
            paper_state_dir=tmp_path / "paper",
        ),
        ws_max_reconnect_attempts=0,
        quote_level="depth",
    )
    store = TickParquetStore(cfg.data_paths.ticks_dir)
    runner = KotakMarketFeedRunner(
        client=client,
        config=cfg,
        scrip_df=parse_nse_fo_scrip_master_csv(_sample_nse_fo_csv()),
        tick_store=store,
        trade_date=date(2026, 4, 8),
        initial_spot=24500.0,
        clock_fn=lambda: datetime(2026, 4, 8, 9, 20, 1),
    )
    assert asyncio.run(runner.run(stop_event=stop_event)) == 1
    assert "append_ticks" in called_via_thread
    assert "compact_day" in called_via_thread
    assert store.tick_path(date(2026, 4, 8)).exists()
    assert not store.parts_dir(date(2026, 4, 8)).exists()

