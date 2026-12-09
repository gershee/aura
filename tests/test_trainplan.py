"""Unit tests for aura.trainplan (pure stdlib, no live-data dependencies)."""

from __future__ import annotations

import copy
from datetime import date, timedelta
import json
import unittest

from aura.trainplan import (
    Goal,
    PlanInputs,
    generate_plan,
    parse_goal,
    plan_to_ics,
    plan_to_markdown,
    validate_plan,
    week_row_text,
)


def _base_inputs(**overrides) -> PlanInputs:
    today = overrides.pop("today", date(2027, 6, 9))  # Wednesday
    defaults = dict(
        today=today,
        plan_weeks=12,
        base_miles=19.7,
        done_this_week={date(2027, 6, 8): 6.8, date(2027, 6, 9): 5.8},
        prev_weeks=[19.5, 20.0, 19.0, 20.5, 19.5, 20.0, 19.5, 19.8],
        peak_52w=33.1,
        longest_recent_run=13.1,
        last_long_run=13.1,
        goal=parse_goal(None, today),
        status="clear",
        debt=25.0,
    )
    defaults.update(overrides)
    return PlanInputs(**defaults)


class TestTrainPlan(unittest.TestCase):
    def test_ramp_cap_and_return_after_cutback(self):
        inp = _base_inputs(base_miles=19.7, plan_weeks=12)
        plan = generate_plan(inp)
        self.assertEqual(len(plan["weeks"]), 12)

        prev_nc = plan["weeks"][0]["target_miles"]
        for w in plan["weeks"][1:]:
            if w["is_cutback"]:
                continue
            max_allowed = prev_nc * 1.10 + 0.51
            self.assertLessEqual(
                w["target_miles"],
                max_allowed,
                f"Week {w['index']} ({w['phase']}): {w['target_miles']} > {max_allowed:.2f} (prev_nc={prev_nc})",
            )
            if w["phase"] == "return":
                self.assertLessEqual(
                    w["target_miles"],
                    prev_nc * 1.10 + 0.51,
                    f"Return week {w['index']} exceeded 1.10x pre-cutback {prev_nc}",
                )
            prev_nc = w["target_miles"]

    def test_cutback_weeks_default_and_high_debt(self):
        inp_normal = _base_inputs(debt=25.0)
        plan_normal = generate_plan(inp_normal)
        cutbacks_normal = [w["index"] for w in plan_normal["weeks"] if w["is_cutback"]]
        self.assertEqual(cutbacks_normal, [4, 8, 12])

        prev_nc = plan_normal["weeks"][0]["target_miles"]
        for w in plan_normal["weeks"][1:]:
            if w["is_cutback"]:
                self.assertLessEqual(
                    w["target_miles"],
                    prev_nc * 0.85 + 0.01,
                    f"Cutback week {w['index']} target {w['target_miles']} > 0.85 * {prev_nc}",
                )
            else:
                prev_nc = w["target_miles"]

        inp_debt = _base_inputs(debt=55.0)
        plan_debt = generate_plan(inp_debt)
        cutbacks_debt = [w["index"] for w in plan_debt["weeks"] if w["is_cutback"]]
        self.assertEqual(cutbacks_debt, [3, 6, 9, 12])

    def test_cutback_tightened_when_prev_weeks_acwr_high(self):
        # Last week 28.0 vs prior 4 weeks mean 15.0 -> ACWR 1.87 > 1.3
        inp = _base_inputs(
            debt=20.0,
            prev_weeks=[15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 28.0],
        )
        plan = generate_plan(inp)
        cutbacks = [w["index"] for w in plan["weeks"] if w["is_cutback"]]
        self.assertEqual(cutbacks, [3, 6, 9, 12])

    def test_sunday_long_run_placement_and_restrictions(self):
        sat_w2 = date(2027, 6, 19)  # Saturday of Week 2
        inp = _base_inputs(late_event_dates={sat_w2})
        plan = generate_plan(inp)

        for w in plan["weeks"]:
            for d in w["days"]:
                dt = date.fromisoformat(d["date"])
                if d["type"] == "long":
                    self.assertEqual(dt.weekday(), 6, f"Long run not on Sunday: {d}")
                    if w["index"] == 1:
                        self.assertGreaterEqual(dt, inp.today)
                    self.assertNotIn(
                        dt - timedelta(days=1),
                        inp.late_event_dates,
                        f"Long run scheduled day after late event: {d}",
                    )

        # Week 1 days before today must never be prescribed as long
        for d in plan["weeks"][0]["days"]:
            dt = date.fromisoformat(d["date"])
            if dt < inp.today:
                self.assertNotEqual(d["type"], "long")
                self.assertIn(d["type"], ("done", "rest"))

    def test_quality_rules(self):
        inp = _base_inputs(status="likely", base_miles=22.0)
        plan = generate_plan(inp)

        all_days = []
        for w in plan["weeks"]:
            q_days = [d for d in w["days"] if d["type"] == "quality"]
            self.assertLessEqual(len(q_days), 1, f"Week {w['index']} has >1 quality session")
            if w["index"] in (1, 2):
                self.assertEqual(len(q_days), 0, f"Week {w['index']} must not have quality")
            if w["is_cutback"]:
                self.assertEqual(len(q_days), 0, f"Cutback week {w['index']} must not have quality")
            all_days.extend(w["days"])

        # Never quality the day after a long run >= 8.4
        for i in range(len(all_days) - 1):
            if all_days[i]["type"] == "long" and all_days[i]["miles"] >= 8.4:
                self.assertNotEqual(all_days[i + 1]["type"], "quality")

        # Also verify non-cutback week >= 3 gets quality when status is clear
        plan_clear = generate_plan(_base_inputs(status="clear", base_miles=20.0))
        self.assertTrue(
            any(d["type"] == "quality" for d in plan_clear["weeks"][2]["days"]),
            "Week 3 should include a quality session when clear",
        )

    def test_day_after_heavy_long_run_recovery(self):
        # High enough base so long runs exceed 8.4 mi
        inp = _base_inputs(base_miles=26.0, peak_52w=35.0, last_long_run=10.0)
        plan = generate_plan(inp)
        all_days = [d for w in plan["weeks"] for d in w["days"]]

        heavy_count = 0
        for i in range(len(all_days) - 1):
            d = all_days[i]
            if d["type"] == "long" and d["miles"] >= 8.4:
                heavy_count += 1
                self.assertIn("8.4", d["note"])
                nxt = all_days[i + 1]
                self.assertNotEqual(nxt["type"], "quality")
                self.assertNotEqual(nxt["type"], "long")
                if nxt["type"] not in ("rest", "cross"):
                    self.assertEqual(nxt["type"], "easy")
                    self.assertLessEqual(nxt["miles"], 3.5)

        self.assertGreater(heavy_count, 0, "Fixture should produce >= 8.4 mi long runs")

    def test_late_event_saturday_and_wednesday(self):
        # Week 2: Mon 2027-06-14 .. Sun 2027-06-20
        # Week 3: Mon 2027-06-21 .. Sun 2027-06-27
        sat_w2 = date(2027, 6, 19)
        wed_w3 = date(2027, 6, 23)
        inp = _base_inputs(
            base_miles=22.0,
            late_event_dates={sat_w2, wed_w3},
        )
        plan = generate_plan(inp)

        # Week 2 Sunday (day after Saturday late event)
        w2 = plan["weeks"][1]
        sun_w2 = w2["days"][6]
        self.assertEqual(sun_w2["date"], "2027-06-20")
        self.assertEqual(sun_w2["type"], "easy")
        self.assertLessEqual(sun_w2["miles"], 5.0)
        self.assertIsNone(w2["long_run_mi"])
        self.assertLess(w2["planned_miles"], w2["target_miles"])
        self.assertIn("don't make the miles up", sun_w2["note"].lower())

        # Week 3 Thursday (day after Wednesday late event)
        w3 = plan["weeks"][2]
        thu_w3 = w3["days"][3]
        self.assertEqual(thu_w3["date"], "2027-06-24")
        self.assertNotIn(thu_w3["type"], ("quality", "long"))
        self.assertLessEqual(thu_w3["miles"], 4.0)
        self.assertIn("late evening event", thu_w3["note"].lower())

        self.assertEqual(plan["violations"], [])

    def test_goal_taper_inside_window(self):
        today = date(2027, 6, 9)  # Wed, start_monday = 2027-06-07
        start_monday = today - timedelta(days=today.weekday())
        race_monday = start_monday + timedelta(weeks=10)  # 2027-08-16 (Week 11 Mon)
        goal = parse_goal(f"half 1:45 on {race_monday.isoformat()}", today)
        inp = _base_inputs(today=today, plan_weeks=12, base_miles=20.0, goal=goal)
        plan = generate_plan(inp)

        # Plan ends at race week (Week 11)
        self.assertEqual(len(plan["weeks"]), 11)
        race_week = plan["weeks"][-1]
        self.assertEqual(race_week["phase"], "race")
        self.assertIsNone(race_week["long_run_mi"])
        race_days = [d for d in race_week["days"] if d["type"] == "race"]
        self.assertEqual(len(race_days), 1)
        self.assertEqual(race_days[0]["date"], race_monday.isoformat())
        self.assertIn("8:01/mi", race_days[0]["label"])

        # Two taper weeks immediately before race week (Weeks 9 and 10)
        taper1 = plan["weeks"][-3]
        taper2 = plan["weeks"][-2]
        self.assertEqual(taper1["phase"], "taper")
        self.assertEqual(taper2["phase"], "taper")

        # Week immediately before taper (Week 8, normally 8 % 4 == 0) must NOT be a cutback
        pre_taper = plan["weeks"][-4]
        self.assertFalse(pre_taper["is_cutback"])
        self.assertNotEqual(pre_taper["phase"], "cutback")

        # Peak non-cutback week before taper
        peak_nc = max(
            w["target_miles"]
            for w in plan["weeks"][:-3]
            if not w["is_cutback"]
        )
        self.assertAlmostEqual(taper1["target_miles"], peak_nc * 0.70, delta=1.0)
        self.assertAlmostEqual(taper2["target_miles"], peak_nc * 0.50, delta=1.0)
        self.assertEqual(plan["violations"], [])

    def test_goal_beyond_window(self):
        today = date(2027, 6, 9)
        start_monday = today - timedelta(days=today.weekday())
        race_date = start_monday + timedelta(weeks=17)  # 17 weeks out
        goal = parse_goal(f"half 1:45 on {race_date.isoformat()}", today)
        inp = _base_inputs(today=today, plan_weeks=12, goal=goal)
        plan = generate_plan(inp)

        self.assertEqual(len(plan["weeks"]), 12)
        self.assertTrue(
            any("17 weeks out" in n and "first 12" in n for n in plan["notes"]),
            f"Expected beyond-window note, got: {plan['notes']}",
        )
        self.assertFalse(
            any(w["phase"] in ("taper", "race") for w in plan["weeks"]),
            "No taper or race week should appear inside the 12-week window",
        )
        self.assertEqual(plan["violations"], [])

    def test_parse_goal_variants_and_past_date(self):
        today = date(2027, 6, 9)

        g_half = parse_goal("half 1:45 on 2027-10-12", today)
        self.assertEqual(g_half.kind, "race")
        self.assertAlmostEqual(g_half.distance_mi, 13.109, places=3)
        self.assertEqual(g_half.target_time_s, 6300)
        self.assertEqual(g_half.race_date, date(2027, 10, 12))
        self.assertIn("half", g_half.label.lower())

        g_10k = parse_goal("10k 45:00 on October 12, 2027", today)
        self.assertEqual(g_10k.kind, "race")
        self.assertAlmostEqual(g_10k.distance_mi, 6.214, places=3)
        self.assertEqual(g_10k.target_time_s, 2700)
        self.assertEqual(g_10k.race_date, date(2027, 10, 12))

        g_none = parse_goal(None, today)
        self.assertEqual(g_none.kind, "general")
        self.assertIsNone(g_none.distance_mi)
        self.assertIsNone(g_none.race_date)
        self.assertIsNone(g_none.target_time_s)
        self.assertEqual(g_none.label, "build durable aerobic base and stay healthy")

        g_nodate = parse_goal("half marathon", today)
        self.assertEqual(g_nodate.kind, "race")
        self.assertAlmostEqual(g_nodate.distance_mi, 13.109, places=3)
        self.assertIsNone(g_nodate.race_date)

        with self.assertRaises(ValueError):
            parse_goal("half 1:45 on 2027-05-01", today)

    def test_status_adaptation_likely_and_watch(self):
        inp_likely = _base_inputs(status="likely", debt=43.0)
        plan = generate_plan(inp_likely)
        w1 = plan["weeks"][0]

        remaining = [d for d in w1["days"] if date.fromisoformat(d["date"]) >= inp_likely.today and d["type"] != "done"]
        for d in remaining:
            self.assertNotEqual(d["type"], "quality")
            self.assertNotEqual(d["type"], "long")

        # Thursday must be rest
        self.assertEqual(w1["days"][3]["type"], "rest")

        # Sunday run <= 6 mi easy with conditional CLEAR note
        sun = w1["days"][6]
        self.assertEqual(sun["type"], "easy")
        self.assertLessEqual(sun["miles"], 6.0)
        self.assertIn("only if tomorrow's sick check is CLEAR", sun["note"])

        # Watch status: easy only, Sunday <= 8 mi
        inp_watch = _base_inputs(status="watch", base_miles=28.0, done_this_week={})
        plan_watch = generate_plan(inp_watch)
        sun_w = plan_watch["weeks"][0]["days"][6]
        self.assertEqual(sun_w["type"], "easy")
        self.assertLessEqual(sun_w["miles"], 8.0)

    def test_validate_plan_clean_and_broken(self):
        inp = _base_inputs()
        plan = generate_plan(inp)
        self.assertEqual(validate_plan(plan, inp), [])

        # Break ramp (+25% jump in Week 2)
        broken = copy.deepcopy(plan)
        broken["weeks"][1]["target_miles"] = round(broken["weeks"][0]["target_miles"] * 1.25, 1)
        errs = validate_plan(broken, inp)
        self.assertTrue(any("ramp" in e.lower() for e in errs), f"Expected ramp violation, got: {errs}")

        # Break day sum mismatch
        broken_sum = copy.deepcopy(plan)
        broken_sum["weeks"][1]["days"][0]["miles"] += 2.0
        errs_sum = validate_plan(broken_sum, inp)
        self.assertTrue(any("planned_miles" in e for e in errs_sum), f"Expected sum violation, got: {errs_sum}")

    def test_ics_and_markdown_exports(self):
        inp = _base_inputs()
        plan = generate_plan(inp)

        ics = plan_to_ics(plan)
        self.assertIn("BEGIN:VCALENDAR", ics)
        self.assertIn("END:VCALENDAR", ics)
        self.assertIn("\r\n", ics)
        # Ensure every line uses CRLF (no bare LF)
        self.assertNotIn("\n", ics.replace("\r\n", ""))

        expected_non_rest = sum(
            1 for w in plan["weeks"] for d in w["days"] if d["type"] != "rest"
        )
        self.assertEqual(ics.count("BEGIN:VEVENT"), expected_non_rest)
        self.assertEqual(ics.count("END:VEVENT"), expected_non_rest)

        md = plan_to_markdown(
            plan,
            inp,
            extra={
                "today": {"headline": "Test headline", "do": "Rest", "why": "Testing"},
                "this_week": ["Logged 12.6 mi so far."],
                "heat_rule": "Dew >= 60F: run by HR.",
                "targets": {"easy_hr_cap": "<= 145 bpm", "easy_pace": "8:45-9:30/mi"},
                "why": ["Ramp capped at 10%/wk."],
            },
        )
        self.assertIn("not medical advice", md.lower())
        self.assertIn("| Wk | Dates | Phase | Miles | Long (Sun) | Quality (Wed) | Easy days | Rest/cross | Notes |", md)

        # Single-line phone summary
        row = week_row_text(plan["weeks"][2])
        self.assertNotIn("\n", row)
        self.assertIn("W3", row)

    def test_determinism_and_json_serializable(self):
        inp1 = _base_inputs(late_event_dates={date(2027, 6, 19), date(2027, 6, 23)})
        inp2 = _base_inputs(late_event_dates={date(2027, 6, 23), date(2027, 6, 19)})

        p1 = generate_plan(inp1)
        p2 = generate_plan(inp2)
        self.assertEqual(p1, p2)
        self.assertEqual(plan_to_ics(p1), plan_to_ics(p2))
        self.assertEqual(plan_to_markdown(p1, inp1), plan_to_markdown(p2, inp2))

        # Must be cleanly JSON-serializable
        dumped = json.dumps(p1)
        self.assertEqual(json.loads(dumped), p1)

    def test_race_closer_than_six_weeks_preserves_fitness(self):
        today = date(2027, 6, 9)
        start_monday = today - timedelta(days=today.weekday())
        race_date = start_monday + timedelta(weeks=4, days=6)  # Sunday of Week 5 (4 weeks out)
        goal = parse_goal(f"10k 45:00 on {race_date.isoformat()}", today)
        inp = _base_inputs(today=today, plan_weeks=12, base_miles=20.0, goal=goal)
        plan = generate_plan(inp)

        self.assertEqual(len(plan["weeks"]), 5)
        self.assertTrue(any("preserved" in n.lower() for n in plan["notes"]))
        for w in plan["weeks"][:-1]:
            self.assertLessEqual(w["target_miles"], inp.base_miles * 1.10 + 0.51)
        # 10K gets 1-week taper (Week 4)
        self.assertEqual(plan["weeks"][-2]["phase"], "taper")
        self.assertEqual(plan["weeks"][-1]["phase"], "race")
        self.assertEqual(plan["violations"], [])


if __name__ == "__main__":
    unittest.main()
