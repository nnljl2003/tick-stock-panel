"""回归测试: 指数日线兜底查询快路径。

验证最近 N 分区窗口、as_of 截断、symbols 顺序无关缓存命中、
全量缓存切子集以及 invalidate / 写盘路径主动失效后重新扫盘。
"""
from __future__ import annotations

from datetime import date

import polars as pl

from app.services import index_quote_cache as iqc
from app.tickflow.repository import DataStore, KlineRepository


def _write_part(root, day: date, rows: list[dict]) -> None:
    out = root / "kline_index_daily" / f"date={day.isoformat()}" / "part.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(out)


def _repo_with_days(tmp_path, days: list[date]):
    repo = KlineRepository(DataStore(tmp_path))
    for i, d in enumerate(days):
        _write_part(tmp_path, d, [
            {"symbol": "000001.SH", "date": d, "open": 1.0, "high": 1.0, "low": 1.0,
             "close": 3000.0 + i, "volume": 1.0, "amount": 1.0},
            {"symbol": "399001.SZ", "date": d, "open": 1.0, "high": 1.0, "low": 1.0,
             "close": 10000.0 + i, "volume": 1.0, "amount": 1.0},
        ])
    return repo


def test_latest_two_closes_semantics(tmp_path):
    """末两根 close 的语义: last_price=最新, prev_close=前一根。"""
    days = [date(2026, 12, 24), date(2026, 12, 25), date(2026, 12, 28)]
    repo = _repo_with_days(tmp_path, days)
    iqc.invalidate()

    out = iqc.latest_two_closes(repo, ["000001.SH"])
    assert out["000001.SH"] == (date(2026, 12, 28), 3002.0, 3001.0)


def test_subset_matches_full_scan(tmp_path):
    """按 symbol 取子集与全量结果逐值一致 (缓存切子集路径不改变值)。"""
    days = [date(2026, 12, 24), date(2026, 12, 25), date(2026, 12, 28)]
    repo = _repo_with_days(tmp_path, days)
    iqc.invalidate()

    full = iqc.latest_two_closes(repo)
    sub = iqc.latest_two_closes(repo, ["399001.SZ"])
    assert sub["399001.SZ"] == full["399001.SZ"]
    assert set(full) == {"000001.SH", "399001.SZ"}


def test_as_of_excludes_later_partitions(tmp_path):
    """as_of 只看到该日及以前的分区 (总览历史回看语义)。"""
    days = [date(2026, 12, 24), date(2026, 12, 25), date(2026, 12, 28)]
    repo = _repo_with_days(tmp_path, days)
    iqc.invalidate()

    out = iqc.latest_two_closes(repo, ["000001.SH"], as_of=date(2026, 12, 25))
    assert out["000001.SH"] == (date(2026, 12, 25), 3001.0, 3000.0)


def test_cache_hit_skips_second_scan_and_normalizes_symbol_order(tmp_path, monkeypatch):
    """TTL 内二次调用不再扫盘，且 symbols 顺序/重复不影响缓存命中。"""
    days = [date(2026, 12, 24), date(2026, 12, 25), date(2026, 12, 28)]
    repo = _repo_with_days(tmp_path, days)
    iqc.invalidate()
    iqc.latest_two_closes(repo, ["399001.SZ", "000001.SH"])

    calls = {"n": 0}
    real_query = iqc._query

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real_query(*args, **kwargs)

    monkeypatch.setattr(iqc, "_query", counting)
    out = iqc.latest_two_closes(repo, ["000001.SH", "399001.SZ", "000001.SH"])
    assert calls["n"] == 0, "TTL 内应命中缓存, 不得再次扫盘"
    assert out["000001.SH"] == (date(2026, 12, 28), 3002.0, 3001.0)


def test_invalidate_forces_rescan_and_writer_invalidates_cache(tmp_path, monkeypatch):
    """invalidate() 及指数日K落盘后必须重新扫盘并读到最新收盘价。"""
    days = [date(2026, 12, 24), date(2026, 12, 25)]
    repo = _repo_with_days(tmp_path, days)
    iqc.invalidate()

    first = iqc.latest_two_closes(repo, ["000001.SH"])
    assert first["000001.SH"] == (date(2026, 12, 25), 3001.0, 3000.0)

    calls = {"n": 0}
    real_query = iqc._query

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real_query(*args, **kwargs)

    monkeypatch.setattr(iqc, "_query", counting)

    # 显式 invalidate 后重新扫盘
    iqc.invalidate()
    iqc.latest_two_closes(repo, ["000001.SH"])
    assert calls["n"] == 1

    # 通过仓库写路径新增一日指数日K，应自动失效缓存并扫出新收盘价
    new_day = date(2026, 12, 28)
    repo.append_index_daily(pl.DataFrame([{
        "symbol": "000001.SH",
        "date": new_day,
        "open": 1.0,
        "high": 1.0,
        "low": 1.0,
        "close": 3050.0,
        "volume": 1.0,
        "amount": 1.0,
    }]))
    after_write = iqc.latest_two_closes(repo, ["000001.SH"])
    assert calls["n"] == 2
    assert after_write["000001.SH"] == (new_day, 3050.0, 3001.0)


def test_mixed_partition_schemas_with_live_quote_ts(tmp_path):
    """canonical 8 列分区与带 quote_ts 且列序不同的实时分区混读仍能返回末两根收盘价。"""
    repo = KlineRepository(DataStore(tmp_path))
    d1 = date(2026, 12, 25)
    d2 = date(2026, 12, 28)

    # 批同步 canonical 8 列顺序: symbol, date, open, high, low, close, volume, amount
    _write_part(tmp_path, d1, [
        {"symbol": "000001.SH", "date": d1, "open": 3000.0, "high": 3020.0,
         "low": 2990.0, "close": 3010.0, "volume": 100.0, "amount": 200.0},
        {"symbol": "399001.SZ", "date": d1, "open": 10000.0, "high": 10100.0,
         "low": 9950.0, "close": 10050.0, "volume": 150.0, "amount": 300.0},
    ])
    # 实时路径 9 列顺序 (同 QuoteService._build_daily): close 在前、多 quote_ts、date 在末尾
    _write_part(tmp_path, d2, [
        {"symbol": "000001.SH", "close": 3055.5, "open": 3015.0, "high": 3060.0,
         "low": 3010.0, "volume": 120.0, "amount": 240.0, "quote_ts": 1766905200000, "date": d2},
        {"symbol": "399001.SZ", "close": 10200.25, "open": 10060.0, "high": 10220.0,
         "low": 10040.0, "volume": 180.0, "amount": 360.0, "quote_ts": 1766905200000, "date": d2},
    ])

    iqc.invalidate()
    out = iqc.latest_two_closes(repo, ["000001.SH", "399001.SZ"])
    assert out["000001.SH"] == (d2, 3055.5, 3010.0)
    assert out["399001.SZ"] == (d2, 10200.25, 10050.0)


def test_partition_enumeration_oserror_degrades_to_empty(tmp_path, monkeypatch):
    """枚举分区目录抛 PermissionError/OSError 时降级为空字典而不冒泡 500。"""
    days = [date(2026, 12, 25), date(2026, 12, 28)]
    repo = _repo_with_days(tmp_path, days)
    iqc.invalidate()

    real_iterdir = iqc.Path.iterdir

    def failing_iterdir(self):
        if self.name == "kline_index_daily":
            raise PermissionError("access denied")
        return real_iterdir(self)

    monkeypatch.setattr(iqc.Path, "iterdir", failing_iterdir)
    assert iqc.latest_two_closes(repo, ["000001.SH"]) == {}
