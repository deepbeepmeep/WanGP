# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""When a scheduled Deepy job is due. A schedule is plain data:

{"unit": "weeks", "every": 1, "weekdays": [0, 2, 4], "start": "2026-12-28T09:00", "time_zone": "Europe/Paris", "end": None, "between": None}

unit: never (no date: runs asked for only), once, minutes (15 at least), hours, days, weeks (weekdays, Monday is 0) or months (day, 1 to 31: a shorter month runs on its last day).
between: ["08:00", "20:00"], for minutes and hours. end: the last date. Minutes and hours count elapsed time from the start; days, weeks and
months keep the clock time across daylight saving changes."""
import calendar
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from shared.deepy.clock import DAYS

UNITS = {"never": 0, "once": 1, "minutes": 60, "hours": 3600, "days": 1, "weeks": 1, "months": 1}
MIN_MINUTES = 15
MAX_EVERY = 1000
LOOKAHEAD = 5000  # periods tried before a schedule is said to have no next date


def _instant(day: date, clock: time, zone: ZoneInfo) -> float:
    """The first of two equal clock times, and the end of the gap for one the clock skips."""
    local = datetime.combine(day, clock, zone)
    stamp = local.timestamp()
    if datetime.fromtimestamp(stamp, zone).replace(tzinfo=None) == local.replace(tzinfo=None):
        return stamp
    low, high = local.replace(fold=1).timestamp(), stamp
    before = datetime.fromtimestamp(low, zone).utcoffset()
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if datetime.fromtimestamp(middle, zone).utcoffset() == before else (low, middle)
    return high


def _periods(schedule, start: datetime, after: date):
    """The dates of days, weeks and months, from the period that holds `after`."""
    every, first = schedule["every"], start.date()
    if schedule["unit"] == "days":
        index = max(0, (after - first).days // every)
        while True:
            yield first + timedelta(days=index * every)
            index += 1
    elif schedule["unit"] == "weeks":
        monday = first - timedelta(days=first.weekday())
        index = max(0, (after - monday).days // (7 * every))
        while True:
            for weekday in sorted(schedule["weekdays"]):
                yield monday + timedelta(days=index * 7 * every + weekday)
            index += 1
    else:
        index = max(0, ((after.year - first.year) * 12 + after.month - first.month) // every)
        while True:
            year, month = divmod(first.year * 12 + first.month - 1 + index * every, 12)
            yield date(year, month + 1, min(schedule["day"], calendar.monthrange(year, month + 1)[1]))
            index += 1


def next_due(schedule: dict, after: float) -> float | None:
    """The first due time later than `after` (UTC seconds), None when there is none."""
    if schedule["unit"] == "never":
        return None
    zone, start = ZoneInfo(schedule["time_zone"]), datetime.fromisoformat(schedule["start"])
    begin = _instant(start.date(), start.time(), zone)
    end = date.fromisoformat(schedule["end"]) if schedule.get("end") else None
    if schedule["unit"] == "once":
        return begin if begin > after else None
    if schedule["unit"] in ("minutes", "hours"):
        step = schedule["every"] * UNITS[schedule["unit"]]
        first = begin + max(0, int((after - begin) // step) + 1) * step
        stamps = (first + index * step for index in range(LOOKAHEAD))
    else:
        days = _periods(schedule, start, datetime.fromtimestamp(after, zone).date())
        stamps = (_instant(day, start.time(), zone) for day, _ in zip(days, range(LOOKAHEAD)) if day >= start.date())
    for stamp in stamps:
        local = datetime.fromtimestamp(stamp, zone)
        if end is not None and local.date() > end:
            return None
        if stamp > after and _between(schedule, local):
            return stamp
    return None


def _between(schedule, local: datetime) -> bool:
    if not schedule.get("between") or schedule["unit"] not in ("minutes", "hours"):
        return True
    low, high, clock = *schedule["between"], f"{local:%H:%M}"
    return low <= clock <= high if low <= high else clock >= low or clock <= high  # over midnight


def last_due(schedule: dict, due: float, until: float) -> float:
    """The latest due time from `due` (one of them) to `until`."""
    while (following := next_due(schedule, due)) is not None and following <= until:
        due = following
    return due


def checked(schedule: dict) -> dict:
    """The schedule with only the keys its unit uses. ValueError says what is wrong."""
    unit = schedule.get("unit")
    if unit not in UNITS:
        raise ValueError("Choose how often the job runs.")
    zone = str(schedule.get("time_zone") or "").strip()
    try:
        ZoneInfo(zone)
    except Exception:
        raise ValueError(f"Unknown time zone: {zone or '(empty)'}. Use a name such as Europe/Paris.") from None
    if unit == "never":
        return {"unit": unit, "time_zone": zone}
    try:
        start = datetime.fromisoformat(str(schedule["start"]).strip()).replace(second=0, microsecond=0, tzinfo=None)
    except ValueError:
        raise ValueError("The start needs a date and a time, such as 2026-12-28 09:00.") from None
    result = {"unit": unit, "every": 1, "start": f"{start:%Y-%m-%dT%H:%M}", "time_zone": zone}
    if unit == "once":
        return result
    every = int(schedule.get("every") or 1)
    if not (MIN_MINUTES if unit == "minutes" else 1) <= every <= MAX_EVERY:
        raise ValueError(f"A job can run every {MIN_MINUTES} minutes at most." if unit == "minutes" and every < MIN_MINUTES else f"The interval must be between 1 and {MAX_EVERY}.")
    result["every"] = every
    if unit == "weeks":
        result["weekdays"] = sorted({int(day) for day in schedule.get("weekdays") or ()})
        if not result["weekdays"] or not set(result["weekdays"]) <= set(range(7)):
            raise ValueError("Choose at least one day of the week.")
    if unit == "months":
        result["day"] = int(schedule.get("day") or start.day)
        if not 1 <= result["day"] <= 31:
            raise ValueError("The day of the month must be between 1 and 31.")
    if schedule.get("end"):
        try:
            result["end"] = f"{datetime.fromisoformat(str(schedule['end']).strip()):%Y-%m-%d}"
        except ValueError:
            raise ValueError("The last date must look like 2026-12-28.") from None
    if schedule.get("between") and unit in ("minutes", "hours"):
        try:
            result["between"] = [f"{time.fromisoformat(str(clock).strip()):%H:%M}" for clock in schedule["between"]]
        except ValueError:
            raise ValueError("The hours must look like 08:00 and 20:00.") from None
    if next_due(result, _instant(start.date(), start.time(), ZoneInfo(zone)) - 1) is None:
        raise ValueError("These settings never give a date: check the hours and the last date.")
    return result


def text(schedule: dict) -> str:
    """The schedule in words."""
    if schedule["unit"] == "never":
        return "Never, only with Run Now"
    start, every, unit = datetime.fromisoformat(schedule["start"]), schedule["every"], schedule["unit"]
    if unit == "once":
        return f"Once, {start:%Y-%m-%d} at {start:%H:%M}"
    line = f"Every {unit[:-1]}" if every == 1 else f"Every {every} {unit}"
    if unit == "weeks":
        line += " on " + ("every day" if len(schedule["weekdays"]) == 7 else ", ".join(DAYS[day][:3] for day in schedule["weekdays"]))
    if unit == "months":
        line += " on the last day" if schedule["day"] == 31 else f" on day {schedule['day']}"
    line += f", {schedule['between'][0]} to {schedule['between'][1]}" if schedule.get("between") else f" at {start:%H:%M}" if unit in ("days", "weeks", "months") else ""
    return line + (f", until {schedule['end']}" if schedule.get("end") else "")
