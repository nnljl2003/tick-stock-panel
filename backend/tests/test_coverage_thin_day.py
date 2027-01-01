"""瘦分区（覆盖度）自检与精准修补测试。

覆盖:
- 双侧邻域行数比例 / 标的差集判定瘦分区 (thin)
- 最新历史分区单侧前序交集兜底 (6f2bf9cf 方案A) 与正常停牌不误报
- macOS AppleDouble (._*.parquet) 侧车文件忽略
- 窗外旧 thin 在短窗口自检中不误清 needs_raw
- thin 端到端 run_check -> run_repair (含少量停牌跳过) 到 status == "clean"
- invalid 目标 (2 缺 1) 及混合目标严格保持 fail-closed
"""
from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from app.services import daily_health, integrity_check, kline_sync, preferences, repair_daily
from app.services import data_integrity as di
from app.tickflow.repository import DataStore, KlineRepository

SYMBOLS = [f"{600000 + i}.SH" for i in range(100)]


def _frame(day: date, symbols=SYMBOLS, *, close: float = 10.0) -> pl.DataFrame:
    n = len(symbols)
    return pl.DataFrame({
        "symbol": list(symbols),
        "date": [day] * n,
        "open": [10.0] * n,
        "high": [10.1] * n,
        "low": [9.9] * n,
        "close": [close] * n,
        "volume": [100.0] * n,
        "amount": [1000.0] * n,
        "quote_ts": pl.Series([None] * n, dtype=pl.Int64),
    })


def _partition(root, day: date, symbols=SYMBOLS, *, table: str = "kline_daily") -> None:
    part = root / table / f"date={day.isoformat()}"
    part.mkdir(parents=True, exist_ok=True)
    _frame(day, symbols).write_parquet(part / "part.parquet")


def _days(n: int, start: date = date(2026, 11, 2)) -> list[date]:
    """n 个连续工作日（跳过周末），不依赖真实交易日历。"""
    out, cur = [], start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _scan(tmp_path, days, monkeypatch, tables=("kline_daily",), *, today: date | None = None):
    monkeypatch.setattr(di, "_trading_calendar", lambda: set(days))
    today = today or (days[-1] + timedelta(days=1))
    return di.scan_recent_integrity(
        tmp_path, today=today, lookback_days=(today - days[0]).days + 5, tables=tables,
    )


def test_thin_day_reports_missing_symbols(tmp_path, monkeypatch):
    days = _days(12)
    for d in days:
        _partition(tmp_path, d)
    thin = days[6]
    _partition(tmp_path, thin, SYMBOLS[:5])  # 只剩 5 行

    issues = _scan(tmp_path, days, monkeypatch)
    assert [(i.day, i.kind) for i in issues] == [(thin, "thin")]
    issue = issues[0]
    assert set(issue.symbols) == set(SYMBOLS[5:])  # 只列缺的 95 只
    assert "不足邻域中位数 100 行的 20%" in issue.reason
    assert "分区标的缺失" in di.describe_issues(issues)


def test_normal_variance_is_not_thin(tmp_path, monkeypatch):
    days = _days(12)
    for i, d in enumerate(days):
        _partition(tmp_path, d, SYMBOLS[: 97 if i == 5 else 100])  # 少 3 只属正常波动
    assert _scan(tmp_path, days, monkeypatch) == []


def test_partial_gap_day_is_thin(tmp_path, monkeypatch):
    """行数还在邻域中位数的九成以上, 但少了几百只标的 (源丢批) → 也要报。"""
    days = _days(12)
    universe = [f"{600000 + i}.SH" for i in range(600)]
    for d in days:
        _partition(tmp_path, d, universe)
    gap = days[6]
    _partition(tmp_path, gap, universe[:400])  # 少了 200 只, 仍有 400 行

    issues = _scan(tmp_path, days, monkeypatch)
    assert [(i.day, i.kind) for i in issues] == [(gap, "thin")]
    issue = issues[0]
    assert set(issue.symbols) == set(universe[400:])  # 只列缺的 200 只
    assert "缺 200 只" in issue.reason


def test_isolated_suspension_is_not_thin(tmp_path, monkeypatch):
    """个别标的停牌 (前一日/后一日都没有) 不算覆盖度异常。"""
    days = _days(12)
    universe = [f"{600000 + i}.SH" for i in range(600)]
    for d in days:
        _partition(tmp_path, d, universe)
    _partition(tmp_path, days[6], universe[:595])  # 少 5 只
    assert _scan(tmp_path, days, monkeypatch) == []


def test_small_neighborhood_is_not_judged(tmp_path, monkeypatch):
    days = _days(3)  # 邻域样本 < 3
    for d in days:
        _partition(tmp_path, d)
    _partition(tmp_path, days[1], SYMBOLS[:2])
    assert _scan(tmp_path, days, monkeypatch) == []


def test_tiny_median_is_not_judged(tmp_path, monkeypatch):
    """早年小市场：邻域中位数本身只有十几行时不下判语。"""
    days = _days(12)
    for d in days:
        _partition(tmp_path, d, SYMBOLS[:12])  # 每天 12 行，中位数 < 50
    _partition(tmp_path, days[6], SYMBOLS[:2])
    assert _scan(tmp_path, days, monkeypatch) == []


def test_thin_day_without_neighbor_symbols_reports_counts_only(tmp_path, monkeypatch):
    """邻域分区没装标的列（读不出 symbols）→ 仍报 thin，但 symbols 为空。"""
    days = _days(12)
    for d in days:
        part = tmp_path / "kline_daily" / f"date={d.isoformat()}"
        part.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({
            "date": [d] * 100,
            "open": [10.0] * 100, "high": [10.1] * 100, "low": [9.9] * 100, "close": [10.0] * 100,
            "volume": [100.0] * 100, "amount": [1000.0] * 100,
            "quote_ts": pl.Series([None] * 100, dtype=pl.Int64),
        }).write_parquet(part / "part.parquet")
    thin = days[6]
    _partition(tmp_path, thin, SYMBOLS[:2])

    issues = _scan(tmp_path, days, monkeypatch)
    assert [(i.day, i.kind) for i in issues] == [(thin, "thin")]
    assert issues[0].symbols == ()
    assert "只有 2 行" in issues[0].reason


def test_latest_historical_day_gap_is_thin(tmp_path, monkeypatch):
    """6f2bf9cf 方案A: 最新历史分区无右侧邻域, 用左侧最近 1~3 日交集检测大面积缺标的。"""
    days = _days(10)
    universe = [f"{600000 + i}.SH" for i in range(600)]
    for d in days[:-1]:
        _partition(tmp_path, d, universe)
    # 模拟一只仅在倒数第 2 天出现过的新股, 不应混入前 3 日交集
    _partition(tmp_path, days[-2], [*universe, "688999.SH"])
    latest = days[-1]
    _partition(tmp_path, latest, universe[:400])  # 最新历史日少 200 只
    # 当天进行中的部分实时分区不得充当右邻域掩盖最新历史日缺口
    today = latest + timedelta(days=1)
    _partition(tmp_path, today, universe[:50])

    issues = _scan(tmp_path, days, monkeypatch, today=today)
    assert [(i.day, i.kind) for i in issues] == [(latest, "thin")]
    assert set(issues[0].symbols) == set(universe[400:])
    assert "688999.SH" not in issues[0].symbols
    assert "缺 200 只" in issues[0].reason


def test_latest_day_normal_suspensions_not_thin(tmp_path, monkeypatch):
    """最新历史分区单侧邻域阈值保守: 正常停牌不误报。"""
    days = _days(10)
    universe = [f"{600000 + i}.SH" for i in range(1000)]
    for d in days[:-1]:
        _partition(tmp_path, d, universe)
    # 少 5 只 (< COVERAGE_MISSING_MIN) 不报
    _partition(tmp_path, days[-1], universe[:995])
    assert _scan(tmp_path, days, monkeypatch) == []
    # 少 15 只 (1.5% < 最新日 2% 阈值, 且 < 20) 也不报; 再测 19 只 (1.9%) 仍不报
    _partition(tmp_path, days[-1], universe[:981])
    assert _scan(tmp_path, days, monkeypatch) == []


def test_coverage_ignores_macos_appledouble_sidecars(tmp_path, monkeypatch):
    """macOS 外置盘 ._*.parquet 侧车文件不得干扰行数统计或符号读取。"""
    days = _days(12)
    for d in days:
        _partition(tmp_path, d)
        (tmp_path / "kline_daily" / f"date={d.isoformat()}" / "._part.parquet").write_bytes(
            b"AppleDouble metadata"
        )
    thin = days[6]
    _partition(tmp_path, thin, SYMBOLS[:5])
    (tmp_path / "kline_daily" / f"date={thin.isoformat()}" / "._part.parquet").write_bytes(
        b"AppleDouble metadata"
    )

    issues = _scan(tmp_path, days, monkeypatch)
    assert [(i.day, i.kind) for i in issues] == [(thin, "thin")]
    assert set(issues[0].symbols) == set(SYMBOLS[5:])


def test_out_of_window_thin_keeps_needs_raw_on_narrow_check(tmp_path, monkeypatch):
    """窗外旧 thin 分区存在但未进覆盖度扫描窗口时, 短窗口自检不得清掉 needs_raw。"""
    days = _days(15)
    for d in days:
        _partition(tmp_path, d)
    old_thin = days[2]
    _partition(tmp_path, old_thin, SYMBOLS[:5])
    end = days[-1]
    today = end + timedelta(days=1)

    monkeypatch.setattr(di, "_trading_calendar", lambda: set(days))
    monkeypatch.setattr(integrity_check, "cn_today", lambda: today)
    monkeypatch.setattr(preferences, "load", lambda: {})

    # 先用大窗口扫出 old_thin 并落盘到 daily_integrity_state.json
    wide = integrity_check.run_check(
        tmp_path, lookback_days=(end - days[0]).days + 1, asset_types=["stock"], end_date=end,
    )
    assert [(r["date"], r["kind"]) for r in wide["issues"]] == [(old_thin.isoformat(), "thin")]

    # 再用窄窗口只扫最近 5 天 (old_thin 落在窗口外), 不得因单分区 inspect 返回 None 清掉 needs_raw
    narrow = integrity_check.run_check(
        tmp_path, lookback_days=5, asset_types=["stock"], end_date=end,
    )
    matched = [r for r in narrow["issues"] if r["date"] == old_thin.isoformat()]
    assert len(matched) == 1
    assert matched[0]["kind"] == "thin"
    assert matched[0]["symbol_count"] == 95

    daily_health._read.cache_clear()
    entries = [e for e in daily_health.snapshot(tmp_path)["entries"] if e["day"] == old_thin.isoformat()]
    assert len(entries) == 95
    assert all(e["kind"] == "thin" and e["needs_raw"] is True for e in entries)


def test_thin_end_to_end_check_and_repair_with_suspended_skips_to_clean(tmp_path, monkeypatch):
    """端到端: thin 自检 -> 精准修补 (含极少量停牌跳过) -> 复检 status == 'clean'。"""
    days = _days(10)
    universe = [f"{600000 + i}.SH" for i in range(600)]
    gap_day = days[5]
    end = days[-1]
    today = end + timedelta(days=1)

    monkeypatch.setattr(di, "_trading_calendar", lambda: set(days))
    monkeypatch.setattr(integrity_check, "cn_today", lambda: today)
    monkeypatch.setattr(di, "cn_today", lambda: today)
    monkeypatch.setattr(preferences, "load", lambda: {})

    repo = KlineRepository(DataStore(tmp_path))
    try:
        monkeypatch.setattr(repo, "get_instruments_asset", lambda _: pl.DataFrame())
        for d in days:
            syms = universe[:400] if d == gap_day else universe
            _partition(tmp_path, d, syms)
            _partition(tmp_path, d, syms, table="kline_daily_enriched")

        report = integrity_check.run_check(
            tmp_path, lookback_days=(end - days[0]).days + 1, asset_types=["stock"], end_date=end,
        )
        assert report["status"] == "issues"
        assert [(r["date"], r["kind"], r["symbol_count"]) for r in report["issues"]] == [
            (gap_day.isoformat(), "thin", 200),
        ]
        # 跨包白名单验证: 清除缓存后重读含 kind="thin" 的状态文件不报错
        daily_health._read.cache_clear()
        with pytest.raises(daily_health.DailyIntegrityError):
            daily_health.assert_usable(tmp_path, "stock")

        # 源端返回 198 只, 2 只停牌无记录 (2 <= _thin_unresolved_tolerance(200) == 2)
        suspended = set(universe[598:])
        fetched_calls = []

        def fetch(symbols, _caps, *, start_time, asset_type, **_kwargs):
            fetched_calls.append((asset_type, start_time.date(), len(symbols)))
            available = [s for s in symbols if s not in suspended]
            yield _frame(start_time.date(), available)

        monkeypatch.setattr(kline_sync, "iter_daily_frames", fetch)
        repaired = integrity_check.run_repair(repo, object(), report["id"])
        assert repaired["status"] == "clean"
        assert repaired["issues"] == []
        assert fetched_calls == [("stock", gap_day, 200)]

        # 已有 400 只 + 新补 198 只 = 598 只; 停牌 2 只未伪造行
        part = pl.read_parquet(tmp_path / "kline_daily" / f"date={gap_day.isoformat()}" / "part.parquet")
        assert part.height == 598
        assert set(part["symbol"].to_list()) == set(universe) - suspended
        daily_health._read.cache_clear()
        daily_health.assert_usable(tmp_path, "stock")
    finally:
        repo.store.db.close()


def test_invalid_target_missing_one_of_two_stays_fail_closed(tmp_path, monkeypatch):
    """非 thin (如 invalid) 目标 2 缺 1 仍严格 fail-closed, 绝不部分写盘。"""
    day = date(2026, 11, 4)
    end = date(2026, 11, 5)
    today = date(2026, 11, 6)
    a, b = "600001.SH", "600002.SH"

    monkeypatch.setattr(di, "_trading_calendar", lambda: {day, end})
    monkeypatch.setattr(integrity_check, "cn_today", lambda: today)
    monkeypatch.setattr(di, "cn_today", lambda: today)
    monkeypatch.setattr(preferences, "load", lambda: {})

    repo = KlineRepository(DataStore(tmp_path))
    try:
        monkeypatch.setattr(repo, "get_instruments_asset", lambda _: pl.DataFrame())
        for d, bad in ((day, True), (end, False)):
            _frame(d, [a, b], close=999.0 if bad else 10.0).write_parquet(
                (tmp_path / "kline_daily" / f"date={d.isoformat()}").mkdir(parents=True, exist_ok=True)
                or (tmp_path / "kline_daily" / f"date={d.isoformat()}" / "part.parquet")
            )
            _frame(d, [a, b]).write_parquet(
                (tmp_path / "kline_daily_enriched" / f"date={d.isoformat()}").mkdir(parents=True, exist_ok=True)
                or (tmp_path / "kline_daily_enriched" / f"date={d.isoformat()}" / "part.parquet")
            )

        # 同时验证 plan_daily_repair: 混入 invalid 时 allow_missing_symbols 必须为 False
        mixed = repair_daily.plan_daily_repair([
            di.IntegrityIssue(day, "kline_daily", "thin", symbols=(a,)),
            di.IntegrityIssue(day, "kline_daily", "invalid", symbols=(b,)),
        ])
        assert len(mixed) == 1 and mixed[0].allow_missing_symbols is False

        report = integrity_check.run_check(tmp_path, lookback_days=7, asset_types=["stock"], end_date=end)
        assert report["issues"][0]["kind"] == "invalid"
        assert set(report["issues"][0]["symbols"]) == {a, b}

        raw_path = tmp_path / "kline_daily" / f"date={day.isoformat()}" / "part.parquet"
        before = raw_path.read_bytes()

        # 源只返回 2 只坏股中的 1 只 → 必须整天拒绝, 保持原文件不变
        monkeypatch.setattr(
            kline_sync, "iter_daily_frames",
            lambda symbols, _caps, *, start_time, **_kw: iter([_frame(start_time.date(), [a])]),
        )
        with pytest.raises(ValueError, match="缺少修补股票"):
            integrity_check.run_repair(repo, object(), report["id"])
        assert raw_path.read_bytes() == before
    finally:
        repo.store.db.close()


def test_mixed_thin_and_invalid_same_day_not_treated_as_thin(tmp_path, monkeypatch):
    """同日混有 thin 与 invalid 且 thin 排在首位时, _known_issues 不得判为纯 thin。"""
    days = _days(15)
    for d in days:
        _partition(tmp_path, d)
    old_day = days[2]
    end = days[-1]
    today = end + timedelta(days=1)
    a, b = "600001.SH", "600002.SH"

    # 分区存在, 但 b 的价格异常; 预埋 state 中 a 为 thin (字典序在前)、b 为 invalid
    part = tmp_path / "kline_daily" / f"date={old_day.isoformat()}"
    pl.concat([
        _frame(old_day, [a]),
        _frame(old_day, [b], close=999.0),
    ]).write_parquet(part / "part.parquet")
    daily_health.record_issues(tmp_path, [
        di.IntegrityIssue(old_day, "kline_daily", "thin", symbols=(a,), reason="分区标的缺失"),
        di.IntegrityIssue(old_day, "kline_daily", "invalid", symbols=(b,), reason="价格异常"),
    ])

    known = integrity_check._known_issues(tmp_path, ["stock"], end)
    assert len(known) == 1
    assert known[0].kind == "invalid"
    assert repair_daily.plan_daily_repair(known)[0].allow_missing_symbols is False

    monkeypatch.setattr(di, "_trading_calendar", lambda: set(days))
    monkeypatch.setattr(integrity_check, "cn_today", lambda: today)
    monkeypatch.setattr(preferences, "load", lambda: {})

    # 窄窗口 (old_day < start) 下不得被窗外 thin 守卫跳过, 必须重检并按 invalid 报出
    narrow = integrity_check.run_check(
        tmp_path, lookback_days=5, asset_types=["stock"], end_date=end,
    )
    matched = [r for r in narrow["issues"] if r["date"] == old_day.isoformat()]
    assert len(matched) == 1
    assert matched[0]["kind"] == "invalid"
    assert matched[0]["symbols"] == [b]
