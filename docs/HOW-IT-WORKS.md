# How Aura works

```mermaid
flowchart LR
  G[Garmin Connect<br/>your login] -->|aura pull| R[(raw cache<br/>raw/endpoint/date.json.gz)]
  R --> N[normalize<br/>one row per wake date]
  E[events.json<br/>calendar .ics] --> T[tag events<br/>+ timezone travel]
  N --> T
  T --> A[anomaly pass<br/>illness-like windows]
  A --> M[insight modules]
  W[Open-Meteo archive<br/>optional] --> M
  M --> S[sick check<br/>training plan]
  S --> H[HTML report<br/>+ FINDINGS.md]
```

## Data layer

- **Raw cache.** `aura pull` fetches sleep, daily stats, HRV, training readiness, the activity list and per-run detail streams, one gzip file per endpoint per day. A failed day is retried later; one bad day never stops the pull. Re-runs only refresh recent days.
- **Normalized table.** `normalize` turns the cache into one row per **wake date**: row D is the night that ended on the morning of D plus the daytime facts of day D (steps, stress, Body Battery, runs). Daytime columns are prefixed `day_`, `run_` or `load_`, so a daytime exposure on day D is always compared with the night ending D+1.
- **Travel.** Garmin's sleep record carries both GMT and local timestamps, so every night tells Aura the device's UTC offset. Any offset that is not one of your home timezone's (`AURA_TZ`) offsets marks the night `away`; the day either side is a `travel_edge`.
- **Clean home nights.** Not away, not a travel edge, not inside a tagged event (illness, travel, festival, alcohol, aftermath) and not inside an illness-like window found by the anomaly pass. Comparisons run on these nights only.

## Statistics

- Each exposure is compared with the same metric on clean control nights, relative to your own surrounding baseline.
- Uncertainty comes from a 7-day circular **block bootstrap** (nights are autocorrelated, so resampling single nights would be overconfident).
- Within a module, p-values are corrected with **Benjamini-Hochberg** FDR.
- Confidence labels: *high* = n ≥ 15, q < 0.05 and the CI excludes 0; *medium* = q < 0.10, CI excludes 0 and n ≥ 10; *lead* = otherwise with n ≥ 5. Smaller samples are not reported.
- Thresholds use a one-breakpoint piecewise-linear ("hinge") fit and only report a bend when it beats a straight line on BIC.
- Searches that found nothing are reported as "looked, found nothing", so you can see what was tested.

## Sick check

Per night, each signal is turned into a robust z-score against your own baseline: `(value - median) / max(1.4826 * MAD, floor)`, using the previous 45 clean nights and skipping the 2 nights just before (so an illness that builds over a couple of nights can't hide inside its own baseline). The five core signals are resting HR, overnight HRV, breathing rate asleep, heart rate asleep and sleep stress.

- `LIKELY FIGHTING SOMETHING` = 3+ of the 5 core signals at least 2 MADs off your baseline, or 2+ of them on two nights in a row.
- A plausible explanation downgrades a "likely" night to `WATCH` unless 3+ signals are off anyway: bedtime after 1 am, under 5 hours in bed, a 10+ mile run the day before, a late calendar evening the day before, travel, or a tagged event (alcohol, festival, aftermath).
- `WATCH` also = one signal 2 MADs off plus another 1.5 MADs off.
- `CLEAR` otherwise.

It confirms illness on the first bad night more often than it predicts it. Wrist sensors are noisy, so treat it as a nudge, not a diagnosis. Labelling your real sick days in `sick_labels.json` lets Aura show its own track record.

## Insight modules

| Module | Question |
|---|---|
| `anomaly` | Which runs of nights look like illness, and what else could explain them? |
| `lagged` | What does a late bedtime, a hard run or a long run do to the next 0-3 nights? |
| `thresholds` | Where does a relationship bend (bedtime, time in bed, training load)? |
| `recipes` | What do your best nights have in common? |
| `regimes` | Did your resting HR or HRV shift to a new level, and when? |
| `runfit` | Efficiency factor, pace at fixed HR, decoupling, HR reliability per run. |
| `sleeparch` | Sleep stages and awakenings by weekday and season. |
| `calendar_load` | Do late or busy calendar days change bedtime, stress or recovery? |
| `weather` | Heat, dew point and daylight vs. pace and sleep. |
| `travel` | How much a trip costs and how fast you bounce back. |
| `rhythm` | Your ideal week: which days and evenings cost the most. |
| `fitness` | Long-term aerobic fitness trend, heat-adjusted. |
| `recovery` | Recovery debt: how far from normal you are and how long it takes to clear. |
| `training` | Volume, consistency, long-run day and a 12-week plan (coaching, not medical advice). |

Every module returns findings with the effect, n, CI, q-value, a confidence level and plain-English text. One module failing never breaks the report.

## Deep insight cards

Alongside the module tables, `aura.insights` (`aura/insights/dataset.py`, `compute.py`, `render.py`, `stats_utils.py`, wrapped by `aura.deep_insights`) evaluates eight richer cross-signal hypotheses and renders the ones that earn their keep as editorial chart cards in the **Insights** section:

1. **Weekend bedtime gap** (`weekend_bedtime`) — tests whether late bedtimes hurt overnight HRV differently on Sun–Thu weeknights vs. Fri/Sat nights after controlling for time in bed.
2. **Stressor budget** (`stressor_budget`) — derives personal thresholds (late bedtime, high daytime stress, big run) from your clean distributions and tests whether stacking two stressors causes a super-additive HRV crash cliff.
3. **9 PM pre-bed forecaster** (`prebed_forecaster`) — fits a strictly causal Ridge model (using only features known before bed) on the earlier 40% of clean history and scores it blind on the later 60% against a naive persistence baseline.
4. **48h run rebound vs. 72h low-step dip** (`run_couch_wave`) — fits controlled HC3 lag regressions (`D+2` after running and `D+3` after low-step days), split by chronological halves.
5. **Long-term baseline tide** (`baseline_map`) — decomposes monthly HRV and resting HR baselines across rolling 28-day running volume, local daylight hours (when weather is enabled), and daytime stress.
6. **Schedule & recovery** (`calendar_recovery`) — estimates how generic calendar classes (late plans, busy 3+ hour days, work meetings, social events, build sessions, workouts) shift daytime stress and next-night HRV/sleep stress.
7. **Run economy, heat cliff & rest spacing** (`run_economy_cliff`) — tests outdoor HR-reliable runs jointly for thermal cliffs, morning start effects, 2+ rest-day spacing, and whether morning Training Readiness actually predicts run efficiency.
8. **Evening pre-sick warning** (`evening_sick_warning`) — when 3+ distinct illness episodes exist, tests whether unexplained daytime stress elevates the evening before onset (Day -1) and tracks false alarms per month.

### Gating and statistical honesty

- **No hardcoded numbers.** Late-bed, high-stress, big-run, low-step, crash, and hot-weather thresholds come from each person's own empirical quantiles and sample counts.
- **Strict evidence gates.** Every card checks minimum sample sizes, HC3-robust p-values, chronological half-split consistency, or out-of-sample R²/AUC beats. Unsupported or non-significant cards are dropped cleanly—even if all eight drop on a sparse or short history—rather than fabricated.
- **"Early lead" labels.** Cards with a real but thinner or borderline signal (`Early lead` pill) are visibly marked so preliminary findings are not mistaken for ironclad rules.
- **Safe layout & graceful fallback.** The primary report keeps `#insights` compact on phones (`max_visible=6`, folding any 7th–8th cards into a collapsed **Details** drawer) and falls back cleanly to legacy module summary cards if deep insights cannot run or produce zero supported cards.
- **Exact statistics tucked behind disclosure.** Headlines, stories, charts, and *"Do this"* actions stay plain English, while sample counts, regression p-values, CIs, half-splits, and AUCs live inside each card's collapsible **See the numbers** drawer.
