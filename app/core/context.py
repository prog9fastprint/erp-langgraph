"""Operational timezone helpers for the orchestrator (TASK-Context)."""

from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Dict
from zoneinfo import ZoneInfo

from app.core.config import settings

_FIXED_TIMEZONE_FALLBACKS: Dict[str, tzinfo] = {
    "Asia/Jakarta": timezone(timedelta(hours=7)),
    "Asia/Pontianak": timezone(timedelta(hours=7)),
    "Asia/Makassar": timezone(timedelta(hours=8)),
    "Asia/Jayapura": timezone(timedelta(hours=9)),
    "UTC": timezone.utc,
}


def get_erp_tzinfo() -> tzinfo:
    """Resolve the configured operational timezone with fixed-offset fallback."""
    tz_name = getattr(settings, "APP_TIMEZONE", "Asia/Jakarta") or "Asia/Jakarta"
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return _FIXED_TIMEZONE_FALLBACKS.get(tz_name, timezone(timedelta(hours=7)))


def get_current_erp_datetime() -> datetime:
    """Return current timezone-aware datetime in the configured operational timezone."""
    return datetime.now(get_erp_tzinfo())


def get_current_erp_date() -> date:
    """Return current calendar date in the configured operational timezone."""
    return get_current_erp_datetime().date()
