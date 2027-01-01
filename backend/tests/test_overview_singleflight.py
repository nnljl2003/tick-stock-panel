import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest

from app.api import overview


@pytest.fixture(autouse=True)
def reset_cache():
    overview.invalidate_overview_cache(discard_stale=True)
    yield
    overview.invalidate_overview_cache(discard_stale=True)


def test_concurrent_cold_requests_share_one_build(monkeypatch):
    barrier = threading.Barrier(8)
    calls = []

    def build(*args):
        calls.append(1)
        time.sleep(0.08)
        return {"rows": [{"symbol": "600000.SH", "change_pct": 0.05}]}

    def request():
        barrier.wait(timeout=2)
        return overview.market_overview(None)

    monkeypatch.setattr(overview, "_build_overview", build)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: request(), range(8)))
    assert len(calls) == 1
    assert all(result == results[0] for result in results)


def test_invalidation_during_build_never_repopulates_old_cache(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def build(*args):
        calls.append(1)
        if len(calls) == 1:
            entered.set()
            assert release.wait(2)
            return {"value": "old"}
        return {"value": "new"}

    monkeypatch.setattr(overview, "_build_overview", build)
    with ThreadPoolExecutor(2) as pool:
        pending = pool.submit(overview.market_overview, None)
        assert entered.wait(2)
        overview.invalidate_overview_cache()
        assert overview.market_overview(None) == {"value": "new"}
        release.set()
        pending.result(timeout=2)
    assert overview.market_overview(None) == {"value": "new"}


def test_failed_build_releases_followers_and_can_retry(monkeypatch):
    barrier = threading.Barrier(4)
    calls = []

    def fail(*args):
        calls.append(1)
        time.sleep(0.08)
        raise ValueError("unavailable")

    def request():
        barrier.wait(timeout=2)
        with pytest.raises(ValueError, match="unavailable"):
            overview.market_overview(None)

    monkeypatch.setattr(overview, "_build_overview", fail)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: request(), range(4)))
    assert len(calls) == 1
    monkeypatch.setattr(overview, "_build_overview", lambda *args: {"ok": True})
    assert overview.market_overview(None) == {"ok": True}


def test_different_dates_build_independently(monkeypatch):
    barrier = threading.Barrier(2)

    def build(request, as_of):
        barrier.wait(timeout=2)
        return {"date": as_of}

    monkeypatch.setattr(overview, "_build_overview", build)
    days = [date(2026, 10, 28), date(2026, 10, 29)]
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda day: overview.market_overview(None, day), days)) == [{"date": d} for d in days]


def test_expired_cache_serves_stale_and_rebuilds_in_background(monkeypatch):
    """TTL 过期后立即返回旧值并在后台单飞重建，建好后切换新值。"""
    calls = []

    def build(*args):
        calls.append(1)
        time.sleep(0.05)
        return {"build": len(calls)}

    monkeypatch.setattr(overview, "_build_overview", build)
    assert overview.market_overview(None) == {"build": 1}
    overview._cache_ts = time.monotonic() - 100.0
    assert overview.market_overview(None) == {"build": 1}
    for _ in range(200):
        time.sleep(0.01)
        if overview.market_overview(None) == {"build": 2}:
            break
    assert overview.market_overview(None) == {"build": 2}
    assert len(calls) == 2


def test_invalidate_keeps_stale_value_for_stale_while_revalidate(monkeypatch):
    """默认 invalidate 保留旧值供 SWR 立即返回，同时后台重建。"""
    calls = []
    monkeypatch.setattr(
        overview,
        "_build_overview",
        lambda *a: (calls.append(1), {"build": len(calls)})[1],
    )
    assert overview.market_overview(None) == {"build": 1}
    overview.invalidate_overview_cache()
    assert overview._cache == {"build": 1}
    assert overview.market_overview(None) == {"build": 1}
    for _ in range(200):
        time.sleep(0.01)
        if overview.market_overview(None) == {"build": 2}:
            break
    assert overview.market_overview(None) == {"build": 2}


def test_invalidate_discard_stale_clears_cache_for_sync_rebuild(monkeypatch):
    """discard_stale=True 彻底清空旧值，后续请求同步重建而非返回旧值。"""
    calls = []
    monkeypatch.setattr(
        overview,
        "_build_overview",
        lambda *a: (calls.append(1), {"build": len(calls)})[1],
    )
    assert overview.market_overview(None) == {"build": 1}
    overview.invalidate_overview_cache(discard_stale=True)
    assert overview._cache is None
    assert overview.market_overview(None) == {"build": 2}
    assert len(calls) == 2


def test_failed_background_rebuild_keeps_stale_and_can_retry(monkeypatch, caplog):
    """后台重建失败时保留旧值、记录 warning 日志且保持过期态，后续请求可重试并刷新。"""
    calls = []

    def build(*args):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("unavailable")
        return {"build": len(calls)}

    monkeypatch.setattr(overview, "_build_overview", build)
    assert overview.market_overview(None) == {"build": 1}
    overview._cache_ts = time.monotonic() - 100.0
    with caplog.at_level(logging.WARNING, logger="app.api.overview"):
        assert overview.market_overview(None) == {"build": 1}
        for _ in range(200):
            time.sleep(0.01)
            if len(calls) >= 2 and not overview._inflight:
                break
    assert len(calls) == 2
    assert "后台重建总览缓存失败" in caplog.text
    assert "unavailable" in caplog.text
    assert overview._cache == {"build": 1}
    assert overview._cache_ts < time.monotonic() - 50
    for _ in range(200):
        time.sleep(0.01)
        if overview.market_overview(None) == {"build": 3}:
            break
    assert overview.market_overview(None) == {"build": 3}
