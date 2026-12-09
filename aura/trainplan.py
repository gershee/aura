"""Pure-stdlib running training plan generator, validator, and exporters.

Generates structured, recovery-aware multi-week running plans using only the Python standard library.

Conservative interpretations & assumptions documented per spec:
1. PlanInputs field ordering preserves the exact spec order; fields after
   ``plan_weeks`` carry safe defaults so both keyword and positional construction
   work cleanly in Python dataclasses.
2. Ramp rounding: build and return-after-cutback targets are rounded to 0.5 mi
   without exceeding ``prev_non_cutback * (1 + max_ramp)`` (floor to 0.5 mi when
   standard rounding would exceed the cap, unless that would stall a tiny <5 mi
   base). Cutback targets round to the nearest 0.5 mi.
3. Acute current-state signals (``status`` and ``debt``):
   - ``status != "clear"`` adapts Week 1 remaining days only (per Rule 8).
   - ``debt >= 50`` or ``prev_weeks`` latest-week ACWR > 1.3 (latest complete
     week divided by the mean of the 4 complete weeks preceding it) tightens
     ``cutback_every`` to 3 (so weeks 1-3 have no quality; weeks 4+ schedule
     quality on non-cutback weeks subject to the daily adaptation rules).
4. Week 1 decimal logged miles: when ``done_this_week`` contains non-0.5-mi
   totals (e.g. 6.8 + 5.8 = 12.6 mi), the final prescribed day in Week 1 absorbs
   the 0.1 mi remainder so ``sum(day miles) == planned_miles == target_miles``
   (unless reduced by late-event trimming or sick-status caps).
5. Cutback suppression immediately before taper (Rule 9): when a scheduled
   cutback week falls on ``taper_start - 1``, it is kept as a peak week because
   the taper week immediately following it already reduces volume to <= 70%.
   ``validate_plan`` recognizes this Rule 9 exception.
6. Monday/Tuesday race dates: the day before a race (rest) and two days before
   a race (easy 3.0 mi) are respected even when they fall at the end of the
   preceding taper week, while keeping that taper week's miles at target.
7. Determinism: no wall-clock calls or unordered set iteration are used; ICS
   ``DTSTAMP`` is derived deterministically from ``plan["start_monday"]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
import math
import re
from typing import Any


DOW_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_DEFAULT_GENERAL_LABEL = "build durable aerobic base and stay healthy"

# Ordered most-specific first so "half marathon" matches before "marathon".
_DISTANCE_PATTERNS: tuple[tuple[str, str, float], ...] = (
    (r"\bhalf[\s-]*marathon\b", "half marathon", 13.109),
    (r"\bfull[\s-]*marathon\b", "marathon", 26.219),
    (r"\bmarathon\b", "marathon", 26.219),
    (r"\bhalf\b", "half marathon", 13.109),
    (r"\bhm\b", "half marathon", 13.109),
    (r"\bfull\b", "marathon", 26.219),
    (r"\b10[\s-]*mile(?:s|r)?\b|\b10[\s-]*mi\b", "10-mile", 10.0),
    (r"\b10[\s-]*k\b", "10K", 6.214),
    (r"\b5[\s-]*k\b", "5K", 3.107),
)


@dataclass
class Goal:
    kind: str  # "general" | "race"
    label: str
    distance_mi: float | None = None
    race_date: date | None = None
    target_time_s: int | None = None


@dataclass
class PlanInputs:
    today: date
    plan_weeks: int = 12
    base_miles: float = 0.0
    done_this_week: dict[date, float] = field(default_factory=dict)
    prev_weeks: list[float] = field(default_factory=list)
    peak_52w: float = 0.0
    longest_recent_run: float = 0.0
    last_long_run: float | None = None
    goal: Goal = field(
        default_factory=lambda: Goal(
            kind="general",
            label=_DEFAULT_GENERAL_LABEL,
            distance_mi=None,
            race_date=None,
            target_time_s=None,
        )
    )
    status: str = "clear"  # "clear" | "watch" | "likely"
    debt: float | None = None
    late_event_dates: set[date] = field(default_factory=set)
    max_ramp: float = 0.10
    cutback_every: int = 4
    cutback_factor: float = 0.80
    long_run_dow: int = 6  # Monday=0 ... Sunday=6
    quality_start_week: int = 3
    recovery_cost_long_mi: float = 8.4
    easy_hr_cap: int = 145
    easy_pace_txt: str = "8:45-9:30/mi"
    quality_pace_txt: str = ""
    long_cap_mi: float | None = None


def _round_half(x: float) -> float:
    return math.floor(x * 2.0 + 0.5) / 2.0


def _floor_half(x: float) -> float:
    return math.floor(x * 2.0 + 1e-9) / 2.0


def _format_duration(seconds: int) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _format_pace(target_time_s: int, distance_mi: float) -> str:
    sec_per_mi = int(round(target_time_s / distance_mi))
    m, s = divmod(sec_per_mi, 60)
    return f"{m}:{s:02d}/mi"


def _parse_date_from_text(text: str) -> tuple[date | None, str]:
    """Extract a date (ISO or 'Apr 12 2027' / 'April 12, 2027') from text."""
    # ISO YYYY-MM-DD
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            parsed = date(y, mo, d)
            remaining = text[: m.start()] + " " + text[m.end() :]
            return parsed, remaining
        except ValueError:
            return None, text

    # Month Day[,] Year  e.g. "Apr 12 2027", "April 12, 2027"
    month_pat = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
    m = re.search(
        rf"\b({month_pat})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,\s*|\s+)(\d{{4}})\b",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        mo = _MONTH_MAP[m.group(1).lower()]
        d, y = int(m.group(2)), int(m.group(3))
        try:
            parsed = date(y, mo, d)
            remaining = text[: m.start()] + " " + text[m.end() :]
            return parsed, remaining
        except ValueError:
            return None, text

    # Day Month Year e.g. "12 April 2027"
    m = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_pat})\.?(?:\s*,\s*|\s+)(\d{{4}})\b",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        d = int(m.group(1))
        mo = _MONTH_MAP[m.group(2).lower()]
        y = int(m.group(3))
        try:
            parsed = date(y, mo, d)
            remaining = text[: m.start()] + " " + text[m.end() :]
            return parsed, remaining
        except ValueError:
            return None, text

    return None, text


def parse_goal(text: str | None, today: date) -> Goal:
    """Parse a free-text training goal into a structured Goal."""
    if text is None:
        return Goal(
            kind="general",
            label=_DEFAULT_GENERAL_LABEL,
            distance_mi=None,
            race_date=None,
            target_time_s=None,
        )

    cleaned = " ".join(text.strip().split())
    lower = cleaned.lower()
    if not cleaned or lower in ("general", "general fitness", "base", "base building", "fitness"):
        return Goal(
            kind="general",
            label=_DEFAULT_GENERAL_LABEL,
            distance_mi=None,
            race_date=None,
            target_time_s=None,
        )

    # 1. Distance
    dist_name: str | None = None
    dist_mi: float | None = None
    work_text = cleaned
    for pat, name, mi in _DISTANCE_PATTERNS:
        m = re.search(pat, work_text, flags=re.IGNORECASE)
        if m:
            dist_name = name
            dist_mi = mi
            work_text = work_text[: m.start()] + " " + work_text[m.end() :]
            break

    # 2. Date
    race_date, work_text = _parse_date_from_text(work_text)
    if race_date is not None and race_date < today:
        raise ValueError(
            f"Race date {race_date.isoformat()} is in the past (today is {today.isoformat()})"
        )

    if dist_name is None or dist_mi is None:
        return Goal(
            kind="general",
            label=cleaned,
            distance_mi=None,
            race_date=None,
            target_time_s=None,
        )

    # 3. Optional target time: H:MM:SS or (H:MM for >10K, MM:SS for <=10K)
    target_time_s: int | None = None
    tm = re.search(r"(?:^|[\s@])(\d{1,2}):(\d{2})(?::(\d{2}))?(?=$|[\s,;])", work_text)
    if tm:
        a = int(tm.group(1))
        b = int(tm.group(2))
        c = int(tm.group(3)) if tm.group(3) is not None else None
        if c is not None:
            if b < 60 and c < 60:
                target_time_s = a * 3600 + b * 60 + c
        else:
            if b < 60:
                if dist_mi <= 6.5:
                    # <= 10K: mm:ss (e.g. "45:00" -> 2700 s)
                    target_time_s = a * 60 + b
                else:
                    # > 10K: h:mm (e.g. "1:45" for half -> 6300 s)
                    if a < 10:
                        target_time_s = a * 3600 + b * 60
                    else:
                        target_time_s = a * 60 + b

    parts = [dist_name]
    if target_time_s is not None:
        parts.append(_format_duration(target_time_s))
    if race_date is not None:
        parts.append(f"on {race_date.isoformat()}")
    label = " ".join(parts)

    return Goal(
        kind="race",
        label=label,
        distance_mi=dist_mi,
        race_date=race_date,
        target_time_s=target_time_s,
    )


def _prev_weeks_acwr(prev_weeks: list[float]) -> float | None:
    """Acute:chronic ratio of the most recent complete week vs the 4 prior weeks."""
    if len(prev_weeks) < 5:
        return None
    chronic = sum(prev_weeks[-5:-1]) / 4.0
    if chronic <= 0.0:
        return None
    return prev_weeks[-1] / chronic


def _effective_cutback_every(inp: PlanInputs) -> tuple[int, str | None]:
    """Return effective cutback cadence and optional reason for tightening to 3."""
    reasons: list[str] = []
    if inp.debt is not None and inp.debt >= 50:
        reasons.append(f"recovery debt {inp.debt:.0f} >= 50")
    acwr = _prev_weeks_acwr(inp.prev_weeks)
    if acwr is not None and acwr > 1.3:
        reasons.append(f"recent weekly ACWR {acwr:.2f} > 1.30")
    if reasons:
        return min(inp.cutback_every, 3), "; ".join(reasons)
    return inp.cutback_every, None


def _compute_ceiling(inp: PlanInputs, weeks_to_race: int | None) -> float:
    goal = inp.goal
    if goal.kind == "race" and goal.distance_mi is not None:
        if goal.distance_mi <= 6.5:
            dist_cap = 30.0
        elif goal.distance_mi <= 14.0:
            dist_cap = 38.0
        else:
            dist_cap = 45.0
        ceiling = min(dist_cap, inp.base_miles * 2.0)
    else:
        ceiling = min(max(inp.peak_52w, inp.base_miles * 1.35), 35.0)

    if (
        goal.kind == "race"
        and goal.race_date is not None
        and weeks_to_race is not None
        and weeks_to_race < 6
    ):
        ceiling = min(ceiling, inp.base_miles * 1.10)

    return max(0.0, ceiling)


def _compute_long_cap(inp: PlanInputs) -> float:
    if inp.long_cap_mi is not None:
        return float(inp.long_cap_mi)
    goal = inp.goal
    if goal.kind == "race" and goal.distance_mi is not None:
        if goal.distance_mi <= 4.0:
            return 8.0
        if goal.distance_mi <= 6.5:
            return 10.0
        if goal.distance_mi <= 11.0:
            return 11.0
        if goal.distance_mi <= 14.0:
            return 13.0
        return 20.0
    return max(8.0, min(inp.longest_recent_run, 12.0))


def _taper_length(goal: Goal) -> int:
    if goal.distance_mi is not None and goal.distance_mi <= 6.5:
        return 1
    return 2


def _assign_macro_phases(
    total_weeks: int,
    goal: Goal,
    race_week_idx: int | None,
    weeks_to_race: int | None,
) -> list[str]:
    """Assign underlying macro-phase ('base'|'build'|'peak'|'taper'|'race') per week (0-based)."""
    if goal.kind != "race" or goal.race_date is None or race_week_idx is None or weeks_to_race is None:
        return ["base" if (i + 1) <= 6 else "build" for i in range(total_weeks)]

    taper_len = _taper_length(goal)
    # Macrocycle covers weeks 1 .. race_week_idx
    pre_race = race_week_idx - 1  # == weeks_to_race
    taper_start = max(1, race_week_idx - taper_len)  # 1-based

    phases_full = ["base"] * race_week_idx
    phases_full[race_week_idx - 1] = "race"

    # Taper weeks (never overwrite race week)
    for w in range(taper_start, race_week_idx):
        phases_full[w - 1] = "taper"

    pre_taper = taper_start - 1  # number of weeks before taper (1..pre_taper)
    if pre_taper > 0:
        if weeks_to_race < 6:
            for w in range(1, pre_taper + 1):
                phases_full[w - 1] = "peak"
        elif race_week_idx > total_weeks:
            # Beyond window: base ~40%, build ~35%, peak ~15%, taper last taper_len
            base_len = max(1, round(pre_race * 0.40))
            peak_len = max(2, min(3, round(pre_race * 0.15)))
            if base_len + peak_len > pre_taper:
                peak_len = max(0, pre_taper - base_len)
            build_len = max(0, pre_taper - base_len - peak_len)
            for w in range(1, pre_taper + 1):
                if w <= base_len:
                    phases_full[w - 1] = "base"
                elif w <= base_len + build_len:
                    phases_full[w - 1] = "build"
                else:
                    phases_full[w - 1] = "peak"
        else:
            # Inside window: 2-3 weeks before taper are peak
            peak_len = min(3 if pre_taper >= 9 else 2, pre_taper)
            rem = pre_taper - peak_len
            base_len = round(rem * 0.55) if rem >= 2 else rem
            build_len = rem - base_len
            for w in range(1, pre_taper + 1):
                if w <= base_len:
                    phases_full[w - 1] = "base"
                elif w <= base_len + build_len:
                    phases_full[w - 1] = "build"
                else:
                    phases_full[w - 1] = "peak"

    return phases_full[:total_weeks]


def _ramp_target(prev_nc: float, factor: float, ceiling: float, max_ramp: float) -> float:
    raw = min(prev_nc * factor, ceiling)
    cap_strict = min(prev_nc * (1.0 + max_ramp), ceiling)
    t = _floor_half(raw)
    # Never exceed strict cap; avoid stalling if prev_nc is tiny and cap allows growth
    if t > cap_strict + 1e-9:
        t = _floor_half(cap_strict)
    return max(0.0, t)


def _quality_workout_label(macro_phase: str, phase_q_count: int, goal: Goal) -> str:
    """Return workout label for the n-th quality session (1-based) in a macro phase."""
    if macro_phase == "taper":
        return "short sharpener 4x2 min"
    if macro_phase == "peak":
        if goal.target_time_s is not None and goal.distance_mi:
            pace = _format_pace(goal.target_time_s, goal.distance_mi)
            return f"goal-pace blocks ({pace})"
        return "goal-pace blocks"
    if macro_phase == "base":
        if phase_q_count <= 1:
            return "strides: 6x20 s relaxed fast, full recovery"
        return "fartlek 6x1 min comfortably hard"
    # build
    build_seq = (
        "tempo 2x10 min at threshold (HR 150-160)",
        "tempo 3x10 min at threshold (HR 150-160)",
        "cruise intervals 4x1 mi",
    )
    return build_seq[min(phase_q_count - 1, len(build_seq) - 1)]


def _short_quality_tag(label: str) -> str:
    low = label.lower()
    if "strides" in low:
        return "strides"
    if "fartlek" in low:
        return "fartlek"
    if "2x10" in low:
        return "tempo 2x10"
    if "3x10" in low:
        return "tempo 3x10"
    if "cruise" in low:
        return "cruise 4x1mi"
    if "goal-pace" in low:
        return "goal-pace"
    if "sharpener" in low:
        return "sharpener"
    return label.split(":")[0][:18]


def _short_race_name(goal: Goal) -> str:
    if goal.distance_mi is None:
        return "race"
    if goal.distance_mi <= 4.0:
        return "5K"
    if goal.distance_mi <= 6.5:
        return "10K"
    if goal.distance_mi <= 11.0:
        return "10-mile"
    if goal.distance_mi <= 14.0:
        return "half"
    return "marathon"


def _distribute_easy(
    miles_to_place: float,
    candidates: list[tuple[int, float, str]],
    preserve_decimal: bool = False,
) -> dict[int, tuple[float, str]]:
    """Distribute easy miles across candidate (dow, cap, run_type) slots.

    Each selected day receives between 3.0 and cap (typically 7.5) miles when
    feasible, split evenly, rounded to 0.5 mi, with any remainder adjusted on
    the last uncapped day.
    """
    if miles_to_place <= 1e-6 or not candidates:
        return {}

    # Choose how many candidates to activate:
    # Start with minimum k needed so capacity >= miles_to_place, and expand k
    # while average remains >= 3.5 mi (keeps easy days comfortably < long run).
    chosen: list[tuple[int, float, str]] = []
    cap_sum = 0.0
    for cand in candidates:
        chosen.append(cand)
        cap_sum += cand[1]
        if cap_sum + 1e-9 >= miles_to_place and miles_to_place / len(chosen) <= 7.5:
            break

    # If still room to split more evenly (each >= 3.5 mi) across the remaining
    # non-overflow candidates passed in, add them.
    while len(chosen) < len(candidates):
        nxt = candidates[len(chosen)]
        if miles_to_place / (len(chosen) + 1) >= 3.5:
            chosen.append(nxt)
        else:
            break

    # Water-filling continuous allocation respecting individual caps
    k = len(chosen)
    caps = [c[1] for c in chosen]
    alloc = [0.0] * k
    rem = min(miles_to_place, sum(caps))

    for _ in range(k + 2):
        if rem <= 1e-9:
            break
        open_idx = [i for i in range(k) if alloc[i] + 1e-9 < caps[i]]
        if not open_idx:
            break
        share = rem / len(open_idx)
        spent = 0.0
        for i in open_idx:
            add = min(share, caps[i] - alloc[i])
            alloc[i] += add
            spent += add
        rem -= spent

    # Round each slot to 0.5 mi without exceeding cap
    rounded = [min(caps[i], _round_half(alloc[i])) for i in range(k)]

    # Reconcile sum to target (up to sum(caps))
    target_total = min(miles_to_place, sum(caps))
    diff = round(target_total - sum(rounded), 4)

    # Adjust in 0.5-mi steps from last day backwards
    while abs(diff) >= 0.499:
        step = 0.5 if diff > 0 else -0.5
        moved = False
        for i in range(k - 1, -1, -1):
            new_v = round(rounded[i] + step, 4)
            if step > 0 and new_v <= caps[i] + 1e-9:
                rounded[i] = new_v
                diff = round(diff - step, 4)
                moved = True
                break
            if step < 0 and new_v >= 0.0:
                rounded[i] = new_v
                diff = round(diff - step, 4)
                moved = True
                break
        if not moved:
            break

    # Handle sub-0.5 remainder (only occurs in Week 1 when done_this_week has
    # decimal miles like 6.8 + 5.8 = 12.6).
    if preserve_decimal and abs(diff) > 1e-4:
        for i in range(k - 1, -1, -1):
            new_v = round(rounded[i] + diff, 2)
            if 0.0 <= new_v <= caps[i] + 1e-9:
                rounded[i] = new_v
                break

    result: dict[int, tuple[float, str]] = {}
    for i, (dow, _cap, rtype) in enumerate(chosen):
        if rounded[i] > 1e-6:
            result[dow] = (round(rounded[i], 2), rtype)
    return result


def generate_plan(inp: PlanInputs) -> dict[str, Any]:
    """Generate a structured multi-week training plan implementing rules 1-10."""
    start_monday = inp.today - timedelta(days=inp.today.weekday())
    goal = inp.goal
    status = (inp.status or "clear").strip().lower()
    notes: list[str] = []

    eff_cutback_every, cutback_reason = _effective_cutback_every(inp)
    if cutback_reason:
        notes.append(f"Cutback cycle tightened to every {eff_cutback_every} weeks ({cutback_reason}).")

    race_date = goal.race_date if goal.kind == "race" else None
    weeks_to_race: int | None = None
    race_week_idx: int | None = None
    if race_date is not None:
        days_to_race = (race_date - start_monday).days
        weeks_to_race = days_to_race // 7
        race_week_idx = weeks_to_race + 1

    if race_week_idx is not None and race_week_idx <= inp.plan_weeks:
        total_weeks = race_week_idx
    else:
        total_weeks = max(1, int(inp.plan_weeks))

    if race_week_idx is not None and race_week_idx > inp.plan_weeks:
        notes.append(
            f"Race is {weeks_to_race} weeks out; this plan covers the first {total_weeks}."
        )
    if weeks_to_race is not None and weeks_to_race < 6:
        notes.append(
            f"Race is {weeks_to_race} weeks out (< 6 weeks): fitness cannot be built in this window, only preserved (no ramp beyond base x 1.10)."
        )
    if status == "likely":
        notes.append(
            "Week 1 adapted for sick check LIKELY: target reduced 10%, Thursday rest, Sunday run capped at <= 6.0 mi easy conditional on a CLEAR check."
        )
    elif status == "watch":
        notes.append(
            "Week 1 adapted for sick check WATCH: target reduced 10%, easy running only, no long run > 8.0 mi."
        )

    ceiling = _compute_ceiling(inp, weeks_to_race)
    long_cap = _compute_long_cap(inp)
    macro_phases = _assign_macro_phases(total_weeks, goal, race_week_idx, weeks_to_race)

    # Week 1 already-done miles (only dates in Week 1 and <= today)
    w1_end = start_monday + timedelta(days=6)
    done_w1_map: dict[date, float] = {}
    for d in sorted(inp.done_this_week.keys()):
        if start_monday <= d <= inp.today and d <= w1_end:
            val = round(float(inp.done_this_week[d]), 2)
            if val > 0:
                done_w1_map[d] = val
    done_miles_w1 = round(sum(done_w1_map.values()), 2)

    # First pass: determine week phases, cutbacks, weekly target miles, and base long runs.
    week_specs: list[dict[str, Any]] = []
    prev_nc_target = 0.0
    peak_nc_target = 0.0
    prev_nc_long = 0.0
    peak_nc_long = 0.0
    prev_was_cutback = False
    taper_index = 0
    taper_len = _taper_length(goal) if race_date is not None else 0

    for idx in range(1, total_weeks + 1):
        macro = macro_phases[idx - 1]
        next_macro = macro_phases[idx] if idx < total_weeks else None

        # Determine if this week is a cutback week:
        # Rule 2: index % eff_cutback_every == 0
        # Rule 9: never in taper/race, and no cutback week immediately before taper.
        is_cutback = False
        if (
            idx > 1
            and macro not in ("taper", "race")
            and (idx % eff_cutback_every == 0)
            and next_macro != "taper"
        ):
            is_cutback = True

        if macro in ("taper", "race"):
            phase = macro
        elif is_cutback:
            phase = "cutback"
        elif prev_was_cutback:
            phase = "return"
        else:
            phase = macro

        # Target miles
        if idx == 1:
            factor = 1.0 if status == "clear" else 0.9
            raw_t1 = _round_half(inp.base_miles * factor)
            t_miles = max(raw_t1, done_miles_w1)
            prev_nc_target = t_miles
            peak_nc_target = max(peak_nc_target, t_miles)
        elif phase == "cutback":
            t_miles = _round_half(inp.cutback_factor * prev_nc_target)
        elif phase == "return":
            t_miles = _ramp_target(prev_nc_target, 1.05, ceiling, inp.max_ramp)
            prev_nc_target = t_miles
            peak_nc_target = max(peak_nc_target, t_miles)
        elif phase == "taper":
            taper_index += 1
            if taper_len == 1:
                tf = 0.65
            else:
                tf = 0.70 if taper_index == 1 else 0.50
            t_miles = _round_half(tf * peak_nc_target)
        elif phase == "race":
            # Computed after race-week days are laid out; placeholder here.
            t_miles = 0.0
        else:
            # base / build / peak
            t_miles = _ramp_target(prev_nc_target, 1.0 + inp.max_ramp, ceiling, inp.max_ramp)
            prev_nc_target = t_miles
            peak_nc_target = max(peak_nc_target, t_miles)

        # Target long run (before status / late-event adjustments)
        if phase == "race":
            l_target = 0.0
        elif idx == 1:
            ref_last = inp.last_long_run if (inp.last_long_run is not None and inp.last_long_run > 0) else 6.0
            l_raw = max(5.0, min(ref_last, 0.35 * t_miles))
            l_target = _round_half(min(l_raw, long_cap))
            prev_nc_long = l_target
            peak_nc_long = max(peak_nc_long, l_target)
        elif phase == "cutback":
            l_target = _round_half(0.75 * prev_nc_long)
        elif phase == "taper":
            tf = 0.65 if taper_len == 1 else (0.70 if taper_index == 1 else 0.50)
            l_target = _round_half(tf * peak_nc_long)
        else:
            l_cap_step = min(0.35 * t_miles, long_cap, prev_nc_long + 1.0)
            l_target = _floor_half(l_cap_step)
            if l_target < 4.5 and l_cap_step >= 4.5:
                l_target = 4.5
            prev_nc_long = l_target
            peak_nc_long = max(peak_nc_long, l_target)

        week_specs.append(
            {
                "index": idx,
                "start_date": start_monday + timedelta(days=(idx - 1) * 7),
                "macro": macro,
                "phase": phase,
                "is_cutback": is_cutback,
                "target_miles": round(t_miles, 2),
                "long_target": round(l_target, 2),
            }
        )
        prev_was_cutback = is_cutback

    # Second pass: build the 7 daily prescriptions per week
    weeks_out: list[dict[str, Any]] = []
    phase_q_counts: dict[str, int] = {}
    prev_week_heavy_long = False
    cross_toggle = False
    hrv_cost_note = (
        f"long runs >= {inp.recovery_cost_long_mi:.1f} mi carry higher next-night recovery cost "
        f"(typically rebounds by night 2)"
    )

    for ws in week_specs:
        idx: int = ws["index"]
        w_start: date = ws["start_date"]
        w_end: date = w_start + timedelta(days=6)
        macro: str = ws["macro"]
        phase: str = ws["phase"]
        is_cutback: bool = ws["is_cutback"]
        target_miles: float = ws["target_miles"]
        long_target: float = ws["long_target"]
        is_current = idx == 1

        days: list[dict[str, Any]] = []
        for dow in range(7):
            d = w_start + timedelta(days=dow)
            days.append(
                {
                    "date": d.isoformat(),
                    "dow": DOW_NAMES[dow],
                    "type": "rest",
                    "miles": 0.0,
                    "label": "rest",
                    "note": "",
                    "_date": d,
                    "_locked": False,
                }
            )

        # Step A: Lock past / already-logged days in Week 1
        if is_current:
            for dow in range(7):
                d = days[dow]["_date"]
                if d < inp.today:
                    mi = done_w1_map.get(d, 0.0)
                    if mi > 0:
                        days[dow]["type"] = "done"
                        days[dow]["miles"] = mi
                        days[dow]["label"] = f"logged {mi:.1f} mi"
                        days[dow]["note"] = "already run"
                    else:
                        days[dow]["type"] = "rest"
                        days[dow]["miles"] = 0.0
                        days[dow]["label"] = "no run logged"
                        days[dow]["note"] = ""
                    days[dow]["_locked"] = True
                elif d == inp.today and d in done_w1_map:
                    mi = done_w1_map[d]
                    days[dow]["type"] = "done"
                    days[dow]["miles"] = mi
                    days[dow]["label"] = f"logged {mi:.1f} mi"
                    days[dow]["note"] = "already run today"
                    days[dow]["_locked"] = True

        # Step B: Special Race Week layout
        if phase == "race" and race_date is not None:
            race_dist = round(goal.distance_mi or 0.0, 1)
            short_dist = _short_race_name(goal)
            if goal.target_time_s is not None and goal.distance_mi:
                pace_txt = _format_pace(goal.target_time_s, goal.distance_mi)
                race_label = f"RACE: {_format_duration(goal.target_time_s)} {short_dist} = {pace_txt}"
            else:
                race_label = f"RACE: {short_dist} ({race_dist:.1f} mi)"

            for dow in range(7):
                if days[dow]["_locked"]:
                    continue
                d = days[dow]["_date"]
                delta = (race_date - d).days
                if delta == 0:
                    days[dow]["type"] = "race"
                    days[dow]["miles"] = race_dist
                    days[dow]["label"] = race_label
                    days[dow]["note"] = "race day"
                    days[dow]["_locked"] = True
                elif delta < 0:
                    days[dow]["type"] = "rest"
                    days[dow]["miles"] = 0.0
                    days[dow]["label"] = "rest / recovery walk"
                    days[dow]["note"] = "post-race recovery"
                    days[dow]["_locked"] = True
                elif delta == 1:
                    days[dow]["type"] = "rest"
                    days[dow]["miles"] = 0.0
                    days[dow]["label"] = "rest (day before race)"
                    days[dow]["note"] = "keep legs fresh"
                    days[dow]["_locked"] = True
                elif delta == 2:
                    days[dow]["type"] = "easy"
                    days[dow]["miles"] = 3.0
                    days[dow]["label"] = "easy 3.0 mi (pre-race shakeout)"
                    days[dow]["note"] = f"HR <= {inp.easy_hr_cap} bpm"
                    days[dow]["_locked"] = True
                else:
                    # 3+ days before race in race week: light easy on Mon/Wed/Thu, rest on Tue/Fri
                    if dow in (0, 2, 3):
                        days[dow]["type"] = "easy"
                        days[dow]["miles"] = 3.0
                        days[dow]["label"] = "easy 3.0 mi (race week)"
                        days[dow]["note"] = f"HR <= {inp.easy_hr_cap} bpm, keep relaxed"
                    else:
                        days[dow]["type"] = "rest"
                        days[dow]["miles"] = 0.0
                        days[dow]["label"] = "rest"
                    days[dow]["_locked"] = True

            # Respect late-event rules on any prescribed easy day in race week
            for dow in range(7):
                d = days[dow]["_date"]
                if days[dow]["type"] == "easy" and (d - timedelta(days=1)) in inp.late_event_dates:
                    days[dow]["miles"] = min(days[dow]["miles"], 4.0)
                    days[dow]["note"] = (
                        "late evening event the night before: keep it short and easy, or take the rest day"
                    )

            planned_miles = round(sum(x["miles"] for x in days), 2)
            target_miles = planned_miles
            prev_week_heavy_long = False
            weeks_out.append(
                _finalize_week(
                    idx=idx,
                    w_start=w_start,
                    w_end=w_end,
                    phase=phase,
                    is_current=is_current,
                    is_cutback=False,
                    target_miles=target_miles,
                    planned_miles=planned_miles,
                    days=days,
                )
            )
            continue

        # Step C: Pre-race boundary days that fall in the final taper week
        # (e.g. when race is on Monday or Tuesday of next week)
        pre_race_locked_miles = 0.0
        if race_date is not None:
            for dow in range(7):
                if days[dow]["_locked"]:
                    continue
                d = days[dow]["_date"]
                delta = (race_date - d).days
                if delta == 1:
                    days[dow]["type"] = "rest"
                    days[dow]["miles"] = 0.0
                    days[dow]["label"] = "rest (day before race)"
                    days[dow]["note"] = "keep legs fresh for race tomorrow"
                    days[dow]["_locked"] = True
                elif delta == 2:
                    days[dow]["type"] = "easy"
                    days[dow]["miles"] = 3.0
                    days[dow]["label"] = "easy 3.0 mi (pre-race shakeout)"
                    days[dow]["note"] = f"HR <= {inp.easy_hr_cap} bpm"
                    days[dow]["_locked"] = True
                    pre_race_locked_miles += 3.0

        # Step D: Week 1 status == "likely" locks Thursday as rest
        if is_current and status == "likely" and not days[3]["_locked"]:
            days[3]["type"] = "rest"
            days[3]["miles"] = 0.0
            days[3]["label"] = "rest (sick check LIKELY)"
            days[3]["note"] = "rest today; reassess on tomorrow's sick check"
            days[3]["_locked"] = True

        already_miles = round(sum(x["miles"] for x in days), 2)
        rem_budget = round(max(0.0, target_miles - already_miles), 2)
        late_trimmed = 0.0

        # Step E: Long run on long_run_dow (Sunday by default)
        l_dow = inp.long_run_dow
        long_assigned = 0.0
        if not days[l_dow]["_locked"] and rem_budget > 0.0:
            l_date = days[l_dow]["_date"]
            l_prev_late = (l_date - timedelta(days=1)) in inp.late_event_dates
            l_same_late = l_date in inp.late_event_dates

            l_mi = min(long_target, rem_budget)
            if not (is_current and done_miles_w1 > 0 and abs(rem_budget - l_mi) < 0.5):
                l_mi = _round_half(l_mi)
                if l_mi > rem_budget:
                    l_mi = _floor_half(rem_budget)
            else:
                l_mi = round(l_mi, 2)

            if is_current and status == "likely":
                # Rule 8: downgraded to <= 6 mi easy with conditional note
                capped = min(l_mi, 6.0)
                if rem_budget <= 6.0:
                    capped = rem_budget
                days[l_dow]["type"] = "easy"
                days[l_dow]["miles"] = round(capped, 2)
                days[l_dow]["label"] = f"easy {capped:.1f} mi (conditional)"
                days[l_dow]["note"] = (
                    "only if tomorrow's sick check is CLEAR; otherwise rest or 20 min walk"
                )
                days[l_dow]["_locked"] = True
                long_assigned = round(capped, 2)
                if l_prev_late:
                    if days[l_dow]["miles"] > 5.0:
                        late_trimmed += round(days[l_dow]["miles"] - 5.0, 2)
                        days[l_dow]["miles"] = 5.0
                        days[l_dow]["label"] = "easy 5.0 mi (conditional)"
                    days[l_dow]["note"] += (
                        "; late evening event the night before: keep <= 5 mi, don't make the miles up"
                    )
                    long_assigned = days[l_dow]["miles"]
            elif is_current and status == "watch":
                # Rule 8: easy only, no long > 8 mi
                capped = min(l_mi, 8.0)
                days[l_dow]["type"] = "easy"
                days[l_dow]["miles"] = round(capped, 2)
                days[l_dow]["label"] = f"easy {capped:.1f} mi (watch status)"
                days[l_dow]["note"] = f"sick check WATCH: easy only (HR <= {inp.easy_hr_cap} bpm), cap <= 8 mi"
                days[l_dow]["_locked"] = True
                long_assigned = round(capped, 2)
                if l_prev_late or l_same_late:
                    if days[l_dow]["miles"] > 5.0:
                        late_trimmed += round(days[l_dow]["miles"] - 5.0, 2)
                        days[l_dow]["miles"] = 5.0
                        days[l_dow]["label"] = "easy 5.0 mi (late-event cap)"
                    days[l_dow]["note"] = (
                        "late evening event the night before: capped at <= 5 mi; don't make the miles up"
                        if l_prev_late
                        else "late evening event today: capped at <= 5 mi; don't make the miles up"
                    )
                    long_assigned = days[l_dow]["miles"]
            elif l_prev_late or l_same_late:
                # Rule 7: demote long run to easy <= 5.0 mi, do NOT redistribute
                demoted = min(l_mi, 5.0)
                if demoted > 0:
                    demoted = _round_half(demoted)
                late_trimmed += round(max(0.0, l_mi - demoted), 2)
                days[l_dow]["type"] = "easy"
                days[l_dow]["miles"] = round(demoted, 2)
                days[l_dow]["label"] = f"easy {demoted:.1f} mi (long run demoted)"
                if l_prev_late:
                    days[l_dow]["note"] = (
                        "late evening event the night before: keep it short and easy (<= 5 mi), "
                        "or take the rest day; don't make the miles up"
                    )
                else:
                    days[l_dow]["note"] = (
                        "late evening event today: long run demoted to easy <= 5 mi; don't make the miles up"
                    )
                days[l_dow]["_locked"] = True
                long_assigned = l_mi  # reserve original l_mi from remaining so lost miles are NOT redistributed
            else:
                if l_mi >= 4.5:
                    days[l_dow]["type"] = "long"
                    days[l_dow]["miles"] = round(l_mi, 2)
                    days[l_dow]["label"] = f"long run {l_mi:.1f} mi (HR <= {inp.easy_hr_cap} bpm)"
                    days[l_dow]["note"] = (
                        hrv_cost_note
                        if l_mi >= inp.recovery_cost_long_mi
                        else f"easy aerobic effort ({inp.easy_pace_txt})"
                    )
                elif l_mi > 0:
                    days[l_dow]["type"] = "easy"
                    days[l_dow]["miles"] = round(l_mi, 2)
                    days[l_dow]["label"] = f"easy {l_mi:.1f} mi"
                    days[l_dow]["note"] = f"HR <= {inp.easy_hr_cap} bpm"
                days[l_dow]["_locked"] = True
                long_assigned = round(l_mi, 2)

        rem_after_long = round(max(0.0, rem_budget - long_assigned), 2)

        # Step F: Quality session on Wednesday (dow = 2)
        q_dow = 2
        q_assigned = 0.0
        wed_near_long = (
            abs(q_dow - l_dow) <= 1
            or (q_dow - l_dow) % 7 == 1
            or (l_dow - q_dow) % 7 == 1
        )
        can_quality = (
            idx >= max(3, inp.quality_start_week)
            and not is_cutback
            and not days[q_dow]["_locked"]
            and not wed_near_long
            and not (is_current and status != "clear")
            and rem_after_long >= 4.0
        )

        if can_quality:
            q_date = days[q_dow]["_date"]
            q_prev_late = (q_date - timedelta(days=1)) in inp.late_event_dates
            q_mi = _round_half(max(4.0, min(0.25 * target_miles, 7.0)))
            q_mi = min(q_mi, _floor_half(rem_after_long))
            if q_mi < 4.0 and rem_after_long >= 4.0:
                q_mi = 4.0

            if q_prev_late:
                # Rule 7: night before late event -> replace quality with easy <= 4.0, do not redistribute
                capped_q = min(q_mi, 4.0)
                late_trimmed += round(max(0.0, q_mi - capped_q), 2)
                days[q_dow]["type"] = "easy"
                days[q_dow]["miles"] = round(capped_q, 2)
                days[q_dow]["label"] = f"easy {capped_q:.1f} mi (quality swapped)"
                days[q_dow]["note"] = (
                    "late evening event the night before: keep it short and easy, or take the rest day"
                )
                days[q_dow]["_locked"] = True
                q_assigned = q_mi
            else:
                phase_q_counts[macro] = phase_q_counts.get(macro, 0) + 1
                q_label = _quality_workout_label(macro, phase_q_counts[macro], goal)
                q_note = "includes 1.5 mi warm-up + 1.5 mi cool-down"
                if inp.quality_pace_txt and macro in ("build", "peak"):
                    q_note = f"{inp.quality_pace_txt}; {q_note}"
                days[q_dow]["type"] = "quality"
                days[q_dow]["miles"] = round(q_mi, 2)
                days[q_dow]["label"] = f"{q_label} ({q_mi:.1f} mi total)"
                days[q_dow]["note"] = q_note
                days[q_dow]["_locked"] = True
                q_assigned = round(q_mi, 2)

        rem_easy = round(max(0.0, rem_after_long - q_assigned), 2)

        # Step G: Easy days allocation (Rule 6)
        # Determine next-day-after-heavy-long constraint
        mon_post_long = prev_week_heavy_long and l_dow == 6
        same_week_post_long_dow: int | None = None
        if (
            l_dow < 6
            and days[l_dow]["type"] == "long"
            and days[l_dow]["miles"] >= inp.recovery_cost_long_mi
        ):
            same_week_post_long_dow = l_dow + 1

        def _day_cap(dow: int) -> float:
            if dow == 5:
                return 3.0
            if dow == 0 and mon_post_long:
                return 3.5
            if same_week_post_long_dow is not None and dow == same_week_post_long_dow:
                return 3.5
            if is_current and status == "likely":
                return 4.0
            return 7.5

        def _day_type(dow: int) -> str:
            return "shakeout" if dow == 5 else "easy"

        if rem_easy > 1e-6:
            # Special case: Week 1 with status == "likely" does not force extra runs on Fri/Sat
            if is_current and status == "likely":
                avail_likely = [
                    (dow, _day_cap(dow), "easy")
                    for dow in (0, 2, 1)
                    if not days[dow]["_locked"]
                ]
                alloc_map = _distribute_easy(rem_easy, avail_likely, preserve_decimal=True)
                for dow, (mi, _rt) in alloc_map.items():
                    days[dow]["type"] = "easy"
                    days[dow]["miles"] = mi
                    days[dow]["label"] = f"easy {mi:.1f} mi (conditional)"
                    days[dow]["note"] = "only if tomorrow's sick check is CLEAR; otherwise rest"
            else:
                # Build preferred candidate order per Rule 6
                sat_allowed = (target_miles >= 28.0) and not days[5]["_locked"]
                tue_allowed = (target_miles >= 32.0) and not days[1]["_locked"]

                # Allocate Saturday 3-mi shakeout first when T >= 28 and enough remaining miles
                sat_pre_mi = 0.0
                if sat_allowed and rem_easy >= 6.0:
                    sat_pre_mi = 3.0
                    days[5]["type"] = "shakeout"
                    days[5]["miles"] = 3.0
                    days[5]["label"] = "shakeout 3.0 mi (easy)"
                    days[5]["note"] = (
                        f"Saturday is worst sleep night: cap at 3.0 mi shakeout (HR <= {inp.easy_hr_cap} bpm)"
                    )
                    days[5]["_locked"] = True
                    rem_easy = round(rem_easy - 3.0, 2)

                has_quality = any(x["type"] == "quality" for x in days)
                if is_cutback:
                    # Cutback week: keep Wednesday in front so strides-only runs on Wed
                    pref_order = [2, 0] if target_miles < 16.0 else [2, 0, 3]
                elif target_miles < 16.0:
                    pref_order = [0, 3] if has_quality else [0, 3, 2]
                elif has_quality:
                    pref_order = [0, 3]
                else:
                    pref_order = [0, 2, 3]

                if tue_allowed and 1 not in pref_order:
                    pref_order.append(1)

                # Primary candidates
                primary = [
                    (dow, _day_cap(dow), _day_type(dow))
                    for dow in pref_order
                    if not days[dow]["_locked"]
                ]
                # Overflow candidates (only added if primary capacity < rem_easy)
                overflow_order = [5, 1, 2, 3, 0, 4]
                cap_primary = sum(c[1] for c in primary)
                candidates = list(primary)
                if cap_primary + 1e-9 < rem_easy:
                    present = {c[0] for c in candidates}
                    for dow in overflow_order:
                        if dow not in present and not days[dow]["_locked"]:
                            candidates.append((dow, _day_cap(dow), _day_type(dow)))
                            present.add(dow)
                            if sum(c[1] for c in candidates) + 1e-9 >= rem_easy:
                                break

                alloc_map = _distribute_easy(
                    rem_easy,
                    candidates,
                    preserve_decimal=(is_current and done_miles_w1 > 0),
                )
                for dow, (mi, rtype) in alloc_map.items():
                    days[dow]["type"] = rtype
                    days[dow]["miles"] = mi
                    if rtype == "shakeout":
                        days[dow]["label"] = f"shakeout {mi:.1f} mi (easy)"
                        days[dow]["note"] = (
                            f"Saturday is worst sleep night: cap at 3.0 mi shakeout (HR <= {inp.easy_hr_cap} bpm)"
                        )
                    elif is_cutback and dow == 2:
                        days[dow]["label"] = f"easy {mi:.1f} mi + strides (6x20 s)"
                        days[dow]["note"] = (
                            f"cutback week: quality dropped to strides only; easy HR <= {inp.easy_hr_cap} bpm"
                        )
                    else:
                        days[dow]["label"] = f"easy {mi:.1f} mi"
                        days[dow]["note"] = f"HR <= {inp.easy_hr_cap} bpm ({inp.easy_pace_txt})"

        # Step H: Apply Monday post-heavy-long-run recovery note (Rule 4)
        if mon_post_long and not (is_current and days[0]["_date"] < inp.today):
            if days[0]["type"] in ("easy", "shakeout"):
                days[0]["note"] = (
                    f"recovery day after >= {inp.recovery_cost_long_mi:.1f} mi long run "
                    f"(<= 3.5 mi easy; {hrv_cost_note})"
                )
            elif days[0]["type"] == "rest":
                days[0]["note"] = (
                    f"recovery rest after >= {inp.recovery_cost_long_mi:.1f} mi long run ({hrv_cost_note})"
                )

        # Step I: Apply Rule 7 late-evening event cap (<= 4.0 mi) to non-long prescribed days
        for dow in range(7):
            if dow == l_dow:
                continue
            d = days[dow]["_date"]
            if is_current and (d < inp.today or (d == inp.today and d in done_w1_map)):
                continue
            if (d - timedelta(days=1)) in inp.late_event_dates:
                if days[dow]["type"] in ("easy", "shakeout"):
                    if days[dow]["miles"] > 4.0:
                        late_trimmed += round(days[dow]["miles"] - 4.0, 2)
                        days[dow]["miles"] = 4.0
                        days[dow]["label"] = "easy 4.0 mi (late-event cap)"
                    days[dow]["type"] = "easy"
                    days[dow]["note"] = (
                        "late evening event the night before: keep it short and easy, or take the rest day"
                    )
                elif days[dow]["type"] == "rest" and not days[dow]["note"]:
                    days[dow]["note"] = "late evening event the night before: rest day"

        # Step J: Label remaining rest/cross days (Rule 6: Tue/Fri default "rest",
        # other non-run days alternate "rest" and "cross")
        for dow in range(7):
            if days[dow]["type"] != "rest":
                continue
            d = days[dow]["_date"]
            if is_current and d < inp.today:
                continue  # keep "no run logged"
            if days[dow]["_locked"]:
                continue  # keep race-day / likely-Thu / pre-race rest labels
            if dow in (1, 4) or (is_current and status == "likely"):
                days[dow]["label"] = "rest"
            else:
                if (d - timedelta(days=1)) in inp.late_event_dates or (dow == 0 and mon_post_long):
                    days[dow]["label"] = "rest"
                else:
                    cross_toggle = not cross_toggle
                    if cross_toggle:
                        days[dow]["type"] = "cross"
                        days[dow]["label"] = "cross: walk/mobility/strength 20-30 min"
                    else:
                        days[dow]["label"] = "rest"

        planned_miles = round(sum(x["miles"] for x in days), 2)
        prev_week_heavy_long = (
            days[l_dow]["type"] == "long"
            and days[l_dow]["miles"] >= inp.recovery_cost_long_mi
        )

        weeks_out.append(
            _finalize_week(
                idx=idx,
                w_start=w_start,
                w_end=w_end,
                phase=phase,
                is_current=is_current,
                is_cutback=is_cutback,
                target_miles=target_miles,
                planned_miles=planned_miles,
                days=days,
            )
        )

    phase_summary = _build_phase_summary(weeks_out)

    plan: dict[str, Any] = {
        "goal": {
            "kind": goal.kind,
            "label": goal.label,
            "distance_mi": goal.distance_mi,
            "race_date": goal.race_date.isoformat() if goal.race_date else None,
            "target_time_s": goal.target_time_s,
        },
        "start_monday": start_monday.isoformat(),
        "weeks": weeks_out,
        "notes": notes,
        "phase_summary": phase_summary,
        "violations": [],
    }
    plan["violations"] = validate_plan(plan, inp)
    return plan


def _finalize_week(
    idx: int,
    w_start: date,
    w_end: date,
    phase: str,
    is_current: bool,
    is_cutback: bool,
    target_miles: float,
    planned_miles: float,
    days: list[dict[str, Any]],
) -> dict[str, Any]:
    clean_days: list[dict[str, Any]] = []
    long_run_mi: float | None = None
    quality_txt: str | None = None
    for x in days:
        if x["type"] == "long":
            long_run_mi = round(float(x["miles"]), 2)
        elif x["type"] == "quality":
            quality_txt = str(x["label"])
        clean_days.append(
            {
                "date": x["date"],
                "dow": x["dow"],
                "type": x["type"],
                "miles": round(float(x["miles"]), 2),
                "label": x["label"],
                "note": x["note"],
            }
        )
    return {
        "index": idx,
        "start": w_start.isoformat(),
        "end": w_end.isoformat(),
        "phase": phase,
        "is_current": is_current,
        "is_cutback": is_cutback,
        "target_miles": round(float(target_miles), 2),
        "planned_miles": round(float(planned_miles), 2),
        "long_run_mi": long_run_mi,
        "quality": quality_txt,
        "days": clean_days,
    }


def _build_phase_summary(weeks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize contiguous or grouped phases across the plan."""
    descriptions = {
        "base": "Aerobic foundation with controlled volume ramp and intro strides/fartlek.",
        "build": "Progressive endurance + threshold tempo/cruise sessions.",
        "peak": "Highest race-specific volume and goal-pace blocks.",
        "taper": "Volume reduction (70% -> 50%) keeping legs sharp for race day.",
        "race": "Race week shakeout, race execution, and post-race recovery.",
        "cutback": "Scheduled recovery week (~80% volume, quality dropped to strides).",
        "return": "Controlled return (+5% vs pre-cutback) after a recovery week.",
    }
    groups: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for w in weeks:
        p = w["phase"]
        if p not in groups:
            groups[p] = []
            order.append(p)
        groups[p].append(w)

    summary: list[dict[str, Any]] = []
    for p in order:
        ws = groups[p]
        summary.append(
            {
                "phase": p,
                "weeks": [w["index"] for w in ws],
                "start": ws[0]["start"],
                "end": ws[-1]["end"],
                "total_miles": round(sum(w["planned_miles"] for w in ws), 1),
                "description": descriptions.get(p, ""),
            }
        )
    return summary


def validate_plan(plan: dict[str, Any], inp: PlanInputs) -> list[str]:
    """Validate a generated plan against rules 1-10; return human-readable violations."""
    violations: list[str] = []
    weeks: list[dict[str, Any]] = plan.get("weeks", [])
    if not weeks:
        return ["Plan has no weeks."]

    eff_cutback_every, _ = _effective_cutback_every(inp)
    status = (inp.status or "clear").strip().lower()

    last_nc_target: float | None = None
    peak_nc_target: float = 0.0
    prev_week_target: float | None = None
    consec_no_cutback = 0

    all_days: list[tuple[int, dict[str, Any]]] = []

    for i, w in enumerate(weeks):
        idx = int(w["index"])
        phase = w["phase"]
        is_cutback = bool(w.get("is_cutback", False)) or phase == "cutback"
        target_mi = float(w["target_miles"])
        planned_mi = float(w["planned_miles"])
        days = w.get("days", [])

        # 1. Sum of day miles == planned_miles (+-0.01)
        day_sum = sum(float(d["miles"]) for d in days)
        if abs(day_sum - planned_mi) > 0.01:
            violations.append(
                f"Week {idx}: sum of day miles ({day_sum:.2f}) != planned_miles ({planned_mi:.2f})"
            )

        # 2. Ramp check vs last non-cutback week (+0.51 rounding tolerance)
        if idx == 1:
            last_nc_target = target_mi
            peak_nc_target = max(peak_nc_target, target_mi)
        elif phase == "taper":
            if prev_week_target is not None and target_mi > prev_week_target + 0.51:
                violations.append(
                    f"Week {idx}: taper ramp violation ({target_mi:.1f} > prior week {prev_week_target:.1f})"
                )
            if peak_nc_target > 0 and target_mi > peak_nc_target + 0.51:
                violations.append(
                    f"Week {idx}: taper exceeds peak ({target_mi:.1f} > {peak_nc_target:.1f})"
                )
        elif phase == "race":
            pass
        elif is_cutback:
            if last_nc_target is not None:
                max_cut = last_nc_target * max(0.85, inp.cutback_factor + 0.05) + 0.51
                if target_mi > max_cut:
                    violations.append(
                        f"Week {idx}: cutback target too high ({target_mi:.1f} > {max_cut:.1f})"
                    )
        else:
            if last_nc_target is not None:
                allowed = last_nc_target * (1.0 + inp.max_ramp) + 0.51
                if target_mi > allowed:
                    violations.append(
                        f"Week {idx}: ramp exceeds +{inp.max_ramp * 100:.0f}% "
                        f"({target_mi:.1f} mi vs prior non-cutback {last_nc_target:.1f} mi, max {allowed:.2f})"
                    )
            last_nc_target = target_mi
            peak_nc_target = max(peak_nc_target, target_mi)

        prev_week_target = target_mi

        # 3. Cutback cadence check (Rule 2 + Rule 9 exception before taper)
        if phase in ("taper", "race") or is_cutback:
            consec_no_cutback = 0
        else:
            consec_no_cutback += 1
            next_phase = weeks[i + 1]["phase"] if (i + 1) < len(weeks) else None
            if consec_no_cutback >= eff_cutback_every:
                if next_phase == "taper" and consec_no_cutback == eff_cutback_every:
                    pass  # Rule 9: cutback immediately before taper is intentionally suppressed
                else:
                    violations.append(
                        f"Week {idx}: missing cutback week (expected at least every {eff_cutback_every} weeks)"
                    )

        # 4. Per-day checks: long run on Sunday, quality count & placement, late events
        q_count = 0
        for d in days:
            all_days.append((idx, d))
            dt = date.fromisoformat(d["date"])
            dtype = d["type"]
            dmi = float(d["miles"])

            if dtype == "long":
                if dt.weekday() != inp.long_run_dow:
                    violations.append(
                        f"Week {idx} ({d['date']}): long run on {d['dow']}, expected {DOW_NAMES[inp.long_run_dow]}"
                    )

            if dtype == "quality":
                q_count += 1
                if idx <= 2:
                    violations.append(f"Week {idx} ({d['date']}): quality session forbidden in weeks 1-2")
                if idx < inp.quality_start_week:
                    violations.append(
                        f"Week {idx} ({d['date']}): quality session before quality_start_week={inp.quality_start_week}"
                    )
                if is_cutback:
                    violations.append(f"Week {idx} ({d['date']}): quality session forbidden in cutback week")
                if idx == 1 and status != "clear":
                    violations.append(f"Week {idx} ({d['date']}): quality session forbidden when status={status}")

            # Late-event checks on prescribed days only
            is_past_or_done = dtype in ("done", "race") or (idx == 1 and dt < inp.today)
            if not is_past_or_done:
                if (dt - timedelta(days=1)) in inp.late_event_dates:
                    if dtype in ("long", "quality"):
                        violations.append(
                            f"Week {idx} ({d['date']}): {dtype} scheduled the day after a late-evening event"
                        )
                    cap = 5.0 if dt.weekday() == inp.long_run_dow else 4.0
                    if dmi > cap + 0.01:
                        violations.append(
                            f"Week {idx} ({d['date']}): {dmi:.1f} mi exceeds {cap:.1f} mi cap after late-evening event"
                        )
                if dt in inp.late_event_dates and dtype == "long":
                    violations.append(
                        f"Week {idx} ({d['date']}): long run scheduled on a late-evening event day"
                    )

        if q_count > 1:
            violations.append(f"Week {idx}: {q_count} quality sessions scheduled (max 1)")

    # 5. Next-day check after any long run >= recovery_cost_long_mi
    for k in range(len(all_days) - 1):
        w_idx, d = all_days[k]
        if d["type"] == "long" and float(d["miles"]) >= inp.recovery_cost_long_mi:
            nxt_w, nxt_d = all_days[k + 1]
            nxt_type = nxt_d["type"]
            nxt_mi = float(nxt_d["miles"])
            if nxt_type == "quality" or nxt_type == "long":
                violations.append(
                    f"Week {nxt_w} ({nxt_d['date']}): {nxt_type} scheduled the day after "
                    f"a {d['miles']:.1f} mi long run (Week {w_idx})"
                )
            elif nxt_type not in ("rest", "cross", "done") and nxt_mi > 3.5 + 0.01:
                violations.append(
                    f"Week {nxt_w} ({nxt_d['date']}): {nxt_mi:.1f} mi exceeds 3.5 mi easy limit "
                    f"the day after a {d['miles']:.1f} mi long run"
                )

    # 6. Acute:chronic ratio check (warn-only string containing "acwr")
    history: list[float] = [float(x) for x in inp.prev_weeks]
    for w in weeks:
        idx = int(w["index"])
        w_mi = float(w["planned_miles"])
        if len(history) >= 4:
            chronic = sum(history[-4:]) / 4.0
            if chronic > 0.0:
                ratio = w_mi / chronic
                if ratio > 1.35:
                    violations.append(
                        f"acwr warning: Week {idx} acute:chronic ratio {ratio:.2f} > 1.35 "
                        f"({w_mi:.1f} mi vs 4-wk mean {chronic:.1f} mi)"
                    )
        history.append(w_mi)

    return violations


def _fmt_date_range(start_iso: str, end_iso: str) -> str:
    s = date.fromisoformat(start_iso)
    e = date.fromisoformat(end_iso)
    if s.month == e.month:
        return f"{s.strftime('%b')} {s.day}-{e.day}"
    return f"{s.strftime('%b')} {s.day}-{e.strftime('%b')} {e.day}"


def week_row_text(week: dict[str, Any]) -> str:
    """Compact one-line phone summary for a single plan week."""
    dr = _fmt_date_range(week["start"], week["end"])
    parts = [f"W{week['index']} {dr}", f"{week['planned_miles']:.1f} mi"]

    days = week.get("days", [])
    race_days = [d for d in days if d["type"] == "race"]
    long_days = [d for d in days if d["type"] == "long"]
    q_days = [d for d in days if d["type"] == "quality"]
    rest_days = [d for d in days if d["type"] in ("rest", "cross")]

    if race_days:
        rd = race_days[0]
        parts.append(f"race {rd['miles']:.1f} {rd['dow']}")
    elif long_days:
        ld = long_days[0]
        parts.append(f"long {ld['miles']:.1f} {ld['dow']}")
    else:
        parts.append("no long")

    if q_days:
        qd = q_days[0]
        parts.append(f"quality {qd['dow']} {_short_quality_tag(qd['label'])}")
    elif week.get("is_cutback"):
        parts.append("cutback (strides)")

    if rest_days:
        parts.append("rest " + ", ".join(d["dow"] for d in rest_days))

    return " | ".join(parts)


def _ics_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )


def plan_to_ics(plan: dict[str, Any], prodid: str = "-//Aura//Training plan//EN") -> str:
    """Render all non-rest days as all-day RFC 5545 VEVENTs (CRLF, never writes to disk)."""
    start_dt = date.fromisoformat(plan["start_monday"])
    dtstamp = start_dt.strftime("%Y%m%d") + "T000000Z"

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        f"PRODID:{prodid}",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
    ]

    for w in plan.get("weeks", []):
        w_idx = w["index"]
        phase = w["phase"]
        for d in w.get("days", []):
            dtype = d["type"]
            if dtype == "rest":
                continue
            dt = date.fromisoformat(d["date"])
            dt_next = dt + timedelta(days=1)
            mi = float(d["miles"])

            if dtype == "cross":
                summary = f"Cross: {d['label']}"
            elif dtype == "done":
                summary = f"Run (done): {mi:.1f} mi"
            elif dtype == "race":
                summary = f"Run: race {mi:.1f} mi"
            else:
                summary = f"Run: {dtype} {mi:.1f} mi"

            desc_parts = [f"Week {w_idx} ({phase})", d["label"]]
            if d.get("note"):
                desc_parts.append(d["note"])
            desc = " - ".join(desc_parts)

            lines.extend(
                [
                    "BEGIN:VEVENT",
                    f"UID:aura-train-{d['date']}-{dtype}@local",
                    f"DTSTAMP:{dtstamp}",
                    f"DTSTART;VALUE=DATE:{dt.strftime('%Y%m%d')}",
                    f"DTEND;VALUE=DATE:{dt_next.strftime('%Y%m%d')}",
                    f"SUMMARY:{_ics_escape(summary)}",
                    f"DESCRIPTION:{_ics_escape(desc)}",
                    "END:VEVENT",
                ]
            )

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def _default_adapt_rules(inp: PlanInputs) -> list[str]:
    return [
        "Sick check WATCH: easy running only, no long run > 8 mi.",
        "Sick check LIKELY: rest or <= 30 min walk/jog; no quality or long run until CLEAR.",
        "Recovery debt >= 50 (strained): swap quality for easy and tighten cutbacks to every 3 weeks.",
        "Recovery debt >= 75 (depleted): take a rest day.",
        "Late-evening event (starts >= 20:00 or ends >= 21:30): next day <= 4 mi easy (or <= 5 mi if long-run day) and do not make the miles up.",
        f"After any long run >= {inp.recovery_cost_long_mi:.1f} mi: next day is rest or <= 3.5 mi easy.",
        "Pain that alters your gait: stop and evaluate before resuming.",
    ]


def plan_to_markdown(
    plan: dict[str, Any],
    inp: PlanInputs,
    extra: dict[str, Any] | None = None,
) -> str:
    """Render a plain-markdown coaching document for terminal or file viewing."""
    extra = extra or {}
    weeks = plan.get("weeks", [])
    start_iso = plan.get("start_monday", "")
    end_iso = weeks[-1]["end"] if weeks else start_iso
    goal_label = plan.get("goal", {}).get("label", inp.goal.label)

    out: list[str] = []
    out.append(f"# Training Plan ({start_iso} to {end_iso})")
    out.append("")
    out.append("> Coaching suggestion, not medical advice.")
    out.append("")
    out.append(f"- **Goal:** {goal_label}")
    out.append(
        f"- **Horizon:** {len(weeks)} weeks | **Base:** {inp.base_miles:.1f} mi/wk | "
        f"**Status:** {inp.status} | **Debt:** {f'{inp.debt:.0f}/100' if inp.debt is not None else 'n/a'}"
    )
    out.append(
        f"- **Easy target:** HR <= {inp.easy_hr_cap} bpm ({inp.easy_pace_txt})"
        + (f" | **Quality:** {inp.quality_pace_txt}" if inp.quality_pace_txt else "")
    )
    out.append("")

    # Optional today / this_week box
    if extra.get("today") or extra.get("this_week"):
        out.append("## Today & This Week")
        out.append("")
        today_box = extra.get("today")
        if isinstance(today_box, dict):
            if today_box.get("headline"):
                out.append(f"**{today_box['headline']}**")
            if today_box.get("do"):
                out.append(f"- **Do:** {today_box['do']}")
            if today_box.get("why"):
                out.append(f"- **Why:** {today_box['why']}")
        elif isinstance(today_box, str):
            out.append(f"- {today_box}")

        this_week = extra.get("this_week")
        if isinstance(this_week, list) and this_week:
            for line in this_week:
                out.append(f"- {line}")
        out.append("")

    # Optional targets box
    targets = extra.get("targets")
    if isinstance(targets, dict) and targets:
        out.append("## Pace & Effort Targets")
        out.append("")
        for k in ("easy_hr_cap", "easy_pace", "quality", "long_run"):
            if k in targets and targets[k] not in (None, ""):
                label = k.replace("_", " ").capitalize()
                out.append(f"- **{label}:** {targets[k]}")
        out.append("")

    # Optional why bullets
    why = extra.get("why")
    if isinstance(why, list) and why:
        out.append("## Why These Guardrails")
        out.append("")
        for item in why:
            out.append(f"- {item}")
        out.append("")

    # Plan notes & violations
    plan_notes = plan.get("notes", [])
    if plan_notes:
        out.append("## Plan Notes")
        out.append("")
        for n in plan_notes:
            out.append(f"- {n}")
        out.append("")

    violations = plan.get("violations", [])
    if violations:
        out.append("## Validation Warnings")
        out.append("")
        for v in violations:
            out.append(f"- {v}")
        out.append("")

    # Weekly overview table
    out.append("## Weekly Schedule")
    out.append("")
    out.append(
        "| Wk | Dates | Phase | Miles | Long (Sun) | Quality (Wed) | Easy days | Rest/cross | Notes |"
    )
    out.append("| --- | --- | --- | ---: | --- | --- | --- | --- | --- |")

    for w in weeks:
        wk_lbl = f"W{w['index']}"
        dates_lbl = _fmt_date_range(w["start"], w["end"])
        phase_lbl = w["phase"]
        if abs(w["planned_miles"] - w["target_miles"]) > 0.05:
            mi_lbl = f"{w['planned_miles']:.1f} (tgt {w['target_miles']:.1f})"
        else:
            mi_lbl = f"{w['planned_miles']:.1f}"

        days = w["days"]
        race_d = [d for d in days if d["type"] == "race"]
        long_d = [d for d in days if d["type"] == "long"]
        if race_d:
            long_col = f"RACE {race_d[0]['miles']:.1f} mi ({race_d[0]['dow']})"
        elif long_d:
            long_col = f"{long_d[0]['miles']:.1f} mi"
        else:
            sun = days[inp.long_run_dow]
            if sun["miles"] > 0:
                long_col = f"{sun['miles']:.1f} mi easy"
            else:
                long_col = "—"

        q_d = [d for d in days if d["type"] == "quality"]
        if q_d:
            q_col = f"{_short_quality_tag(q_d[0]['label'])} ({q_d[0]['miles']:.1f} mi)"
        elif w["is_cutback"]:
            q_col = "strides only"
        else:
            q_col = "—"

        easy_parts: list[str] = []
        rest_parts: list[str] = []
        note_bits: list[str] = []
        for d in days:
            t = d["type"]
            if t == "done":
                easy_parts.append(f"{d['dow']} {d['miles']:.1f}*")
            elif t in ("easy", "shakeout"):
                if d["dow"] == DOW_NAMES[inp.long_run_dow] and not long_d and not race_d:
                    pass  # already shown in Long (Sun) column
                else:
                    tag = " shkt" if t == "shakeout" else ""
                    easy_parts.append(f"{d['dow']} {d['miles']:.1f}{tag}")
            elif t in ("rest", "cross"):
                rest_parts.append(f"{d['dow']}" + (" (x)" if t == "cross" else ""))

            low_n = d["note"].lower()
            if "late evening event" in low_n and "late-event cap" not in note_bits:
                note_bits.append("late-event cap")
            if "only if tomorrow's sick check is clear" in low_n and "conditional on CLEAR" not in note_bits:
                note_bits.append("conditional on CLEAR")
            if "hrv" in low_n and d["type"] == "long" and "HRV -5.6 ms next night" not in note_bits:
                note_bits.append("HRV -5.6 ms next night")

        if w["is_current"] and any(d["type"] == "done" for d in days):
            note_bits.insert(0, "*logged")
        if w["is_cutback"] and "cutback" not in note_bits:
            note_bits.append("cutback")

        easy_col = ", ".join(easy_parts) if easy_parts else "—"
        rest_col = ", ".join(rest_parts) if rest_parts else "—"
        notes_col = "; ".join(note_bits) if note_bits else "—"

        out.append(
            f"| {wk_lbl} | {dates_lbl} | {phase_lbl} | {mi_lbl} | {long_col} | {q_col} | {easy_col} | {rest_col} | {notes_col} |"
        )

    out.append("")

    # Phase summary
    out.append("## Phase Summary")
    out.append("")
    for ps in plan.get("phase_summary", []):
        wks_txt = ", ".join(f"W{x}" for x in ps["weeks"])
        out.append(
            f"- **{ps['phase'].capitalize()}** ({wks_txt}; {ps['total_miles']:.1f} mi total): {ps['description']}"
        )
    out.append("")

    # Per-week day detail
    out.append("## Daily Detail")
    out.append("")
    for w in weeks:
        out.append(f"### {week_row_text(w)}")
        for d in w["days"]:
            mi_s = f"{d['miles']:.1f} mi" if d["miles"] > 0 else "0 mi"
            note_s = f" — {d['note']}" if d["note"] else ""
            out.append(f"- **{d['dow']} {d['date']}** [{d['type']}, {mi_s}]: {d['label']}{note_s}")
        out.append("")

    # Heat rule (if provided)
    if extra.get("heat_rule"):
        out.append("## Heat & Humidity Rule")
        out.append("")
        out.append(str(extra["heat_rule"]))
        out.append("")

    # Adaptation rules
    adapt_rules = extra.get("adapt_rules") or _default_adapt_rules(inp)
    out.append("## Adaptation Rules")
    out.append("")
    for r in adapt_rules:
        out.append(f"- {r}")
    out.append("")

    return "\n".join(out)
