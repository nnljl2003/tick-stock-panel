"""自检记录清理: 权威日历覆盖范围内的非交易日 pending 条目被剪枝, 范围外与无日历时严守保留。"""
from __future__ import annotations

from datetime import date

from app.services import daily_health, data_integrity, integrity_check


def _issue(day: date, kind: str = "missing") -> data_integrity.IntegrityIssue:
    return data_integrity.IntegrityIssue(day, "kline_daily", kind, reason="交易日日K缺失")


def test_record_scan_prunes_entries_on_non_trading_days(tmp_path):
    daily_health.record_issues(tmp_path, [_issue(date(2026, 10, 7)), _issue(date(2026, 12, 14))])
    assert len(daily_health.snapshot(tmp_path)["entries"]) == 2

    # 已确认的交易日只有 2026-12-14; 2026-10-07 既不在日历里也没有任何分区
    daily_health.record_scan(
        tmp_path, [], assets=["stock"],
        start=date(2026, 11, 29), end=date(2026, 12, 28),
        known_days={"2026-12-14"},
    )

    days = [e["day"] for e in daily_health.snapshot(tmp_path)["entries"]]
    assert days == ["2026-12-14"]
    # 12-14 仍在窗口内 → needs_raw 已被这次自检降级, 但条目保留 (仍需重算)
    (entry,) = (e for e in daily_health.snapshot(tmp_path)["entries"] if e["day"] == "2026-12-14")
    assert entry["needs_raw"] is False and entry["needs_enriched"] is True


def test_record_scan_without_known_days_keeps_everything(tmp_path):
    """没有交易日依据 (空库/日历不可用) 时不能清条目, 否则会把真实问题一起抹掉。"""
    daily_health.record_issues(tmp_path, [_issue(date(2026, 10, 7))])

    daily_health.record_scan(
        tmp_path, [], assets=["stock"],
        start=date(2026, 11, 29), end=date(2026, 12, 28),
        known_days=None,
    )

    assert [e["day"] for e in daily_health.snapshot(tmp_path)["entries"]] == ["2026-10-07"]


def test_record_scan_keeps_other_assets_entries(tmp_path):
    """不在本次自检资产范围内的条目不动 (只清扫描过的资产)。"""
    daily_health.record_issues(tmp_path, [
        data_integrity.IntegrityIssue(date(2026, 10, 7), "kline_etf_daily", "missing",
                                      reason="交易日日K缺失"),
    ])

    daily_health.record_scan(
        tmp_path, [], assets=["stock"],
        start=date(2026, 11, 29), end=date(2026, 12, 28),
        known_days={"2026-12-14"},
    )

    assert [e["day"] for e in daily_health.snapshot(tmp_path)["entries"]] == ["2026-10-07"]


def test_record_scan_known_range_protects_historical_pending_before_calendar(tmp_path):
    """早于日历覆盖期 (如 fuyao 近一年日历起点前) 的历史合法 pending 绝不被剪枝。"""
    early_history = date(2025, 6, 15)
    holiday_in_range = date(2026, 10, 7)
    trading_day_in_range = date(2026, 12, 14)

    daily_health.record_issues(tmp_path, [
        _issue(early_history),
        _issue(holiday_in_range),
        _issue(trading_day_in_range),
    ])

    daily_health.record_scan(
        tmp_path, [], assets=["stock"],
        start=date(2026, 11, 29), end=date(2026, 12, 28),
        known_days={"2026-01-05", "2026-12-14"},
        known_range=("2026-01-05", "2026-12-31"),
    )

    days = [e["day"] for e in daily_health.snapshot(tmp_path)["entries"]]
    assert days == ["2025-06-15", "2026-12-14"]


def test_known_trading_days_returns_none_when_calendar_unavailable(tmp_path, monkeypatch):
    """日历不可用时即使本地已有分区也返回 (None, None), 绝不误删缺失日 pending。"""
    (tmp_path / "kline_daily" / "date=2026-12-14").mkdir(parents=True)
    monkeypatch.setattr(data_integrity, "_trading_calendar", lambda: None)

    assert integrity_check._known_trading_days(tmp_path) == (None, None)
