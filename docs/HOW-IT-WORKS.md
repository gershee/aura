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
