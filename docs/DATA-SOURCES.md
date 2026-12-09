# Data sources

## 1. Live sync with the community `garminconnect` client (available now)

`aura login` + `aura pull` use [python-garminconnect](https://github.com/cyberjunky/python-garminconnect) and [garth](https://github.com/matin/garth). They sign in the way the Garmin Connect website does and read your own data.

- **Unofficial.** Not provided, endorsed or supported by Garmin; the endpoints can change at any time and the login flow occasionally breaks until the libraries catch up. Using it may not be sanctioned by Garmin's terms of use, so read them and decide for yourself.
- **Your account only.** Run it on your own machine with your own login. Don't use Aura to collect other people's data, and don't turn it into a hosted service that holds other people's Garmin credentials.
- **What is stored.** Only the OAuth session token (in `AURA_GARMIN_TOKENS`, default `~/.garminconnect`, `chmod 700`). Your password is used once to sign in and is never written to disk.
- **Be gentle.** Aura caches every day and only re-fetches recent days, so after the first pull a daily run is a handful of requests.

Known-good versions: `garminconnect` 0.2.38-0.2.40 with `garth` 0.5.21-0.6.3 (pinned in `pyproject.toml`). If the login breaks after a Garmin change, check the upstream projects for a fix first.

## 2. Garmin Connect Personal API (roadmap)

Garmin offers an official **Personal API** for individuals who want programmatic access to their own data: you create a personal API key in Garmin Connect (Settings → Personal API key), accept Garmin's terms, and exchange the key for short-lived access tokens. It is the cleanest long-term route and the top roadmap item. Contributions welcome: the job is a `pull` backend that writes the same raw cache (or maps straight into the normalized table).

## 3. "Export your data" archive (roadmap)

Garmin lets you request a full export of your account (Account settings → Data management → Export your data). The archive contains JSON files for sleep, daily summaries and activities. An importer that maps it into Aura's normalized table would let people use Aura with no login at all. Not implemented yet.

## 4. Synthetic demo data (available now)

`aura demo-data` / `aura run --demo` generate two years of realistic fake data for "Demo Runner" in the same raw format `aura pull` writes: planted effects (late nights, long runs, hot nights, alcohol nights), a labelled flu, an unlabelled illness the anomaly pass must find, a nine-night trip to Lisbon and a stretch of bad optical HR. It is deterministic for a given seed and end date, and the test suite runs the full pipeline on it.
