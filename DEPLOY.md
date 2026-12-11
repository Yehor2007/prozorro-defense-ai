# Production deployment

## 1. Incremental data updates

`prozorro/etl/update.py` is the nightly-safe counterpart to `prozorro/etl/extract.py`'s
one-time historical backfill — see its module docstring for the full design
(resume cursor, upsert-by-merge, incremental Chroma re-embedding). Two ways
to run it on a schedule; pick one, not both:

**Option A — built in (default).** The bot (`bot/scheduler.py`) already starts an
`AsyncIOScheduler` job at startup (see `scheduled_update_job()`), firing
at each hour in `UPDATE_SCHEDULE_HOURS` (`.env`, default `3,15`, i.e. 03:00 and
15:00) at minute `UPDATE_SCHEDULE_MINUTE`, fetching at most
`MAX_TENDERS_PER_RUN` (default 5,000) tenders per run. Runs never overlap: a
tick that fires while the previous sync is still going is skipped. Nothing to
configure beyond those optional `.env` values — this is what runs when you
`docker compose up -d`.

**Option B — system crontab**, if you'd rather the update run as a fully
separate process (independent logs, independent failure domain from the
bot, works even if the bot container is down):

```cron
# Prozorro incremental update — daily at 3:00 AM
0 3 * * * cd /path/to/prozorro-defense-ai && /path/to/venv/bin/python -m prozorro.etl.update >> update_data.log 2>&1
```

If you use option B, remove/ignore the scheduler inside `bot/scheduler.py`
by setting `UPDATE_SCHEDULE_HOURS`/`MINUTE` doesn't disable it — there's no
env flag to turn the built-in scheduler off short of not running it, so
pick one mechanism and don't run both against the same DuckDB file at
once (the merge step in `prozorro/etl/update.py` isn't designed for two concurrent
writers).

**Cron-style schedulers can silently miss a run.** Confirmed live: a host
sleep/pause (e.g. a Docker Desktop VM suspending on macOS) can cause
`AsyncIOScheduler`'s job to be dropped with zero log output if the miss
exceeds `misfire_grace_time` — already set generously (1 hour) in
`bot/scheduler.py`, but that only shrinks the window, it doesn't guarantee
catching an arbitrarily long pause. The real backstop is a startup
freshness check: if the data is older than `UPDATE_STALE_THRESHOLD_HOURS`
(`.env`, default 30) when the bot starts, it runs a catch-up sync
immediately rather than waiting for the next scheduled tick. This is
mostly a non-issue on a real always-on Linux server (nothing to sleep),
but it's what actually recovered the data after the exact scenario above
during testing — worth knowing it's there.

First run ever: `prozorro.etl.update` refuses to run (exits with an error
rather than an unbounded crawl from 2015) if `data/prozorro.duckdb`
doesn't exist yet or has no tenders. Run the one-time backfill first:

```bash
python -m prozorro.etl.extract && python -m prozorro.etl.store && python -m prozorro.etl.load
```

## 2. LLM provider

Set in `.env`:

```
LLM_PROVIDER=ollama            # default — local, free, needs `ollama serve`
# or
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini       # optional, this is already the default
```

For `ollama` when Ollama isn't on `localhost` (a sibling Docker container,
or a separate GPU box), also set `OLLAMA_HOST` — read natively by the
`ollama` python package, not by this project's own code:

```
OLLAMA_HOST=http://ollama:11434              # sibling container, Compose's internal DNS
OLLAMA_HOST=http://203.0.113.10:11434        # separate GPU host
```

## 3. Docker

```bash
cp .env.example .env   # fill in TELEGRAM_BOT_TOKEN and your chosen LLM_PROVIDER
```

**Cheap VPS + OpenAI** (no GPU, no local model):

```bash
docker compose up -d
```

**GPU host running Ollama, as a sibling container:**

```bash
# .env: LLM_PROVIDER=ollama, OLLAMA_HOST=http://ollama:11434
docker compose --profile local-llm up -d
docker compose exec ollama ollama pull qwen2.5:14b-instruct   # once
```

**GPU host running Ollama, on a separate machine from the bot:**

```bash
# .env: LLM_PROVIDER=ollama, OLLAMA_HOST=http://<gpu-host-ip>:11434
docker compose up -d   # no need for the local `ollama` service at all
```

`data/` and `chroma_db/` are bind-mounted to the host (see
`docker-compose.yml`) so tender data and the vector index survive a
container restart or rebuild — never store them only inside the
container's own writable layer.

Verify the image builds cleanly before deploying:

```bash
docker build -t prozorro-bot .
```

## 4. Raw tender archive (`data/raw/`)

New tenders are stored as gzip-compressed `data/raw/<tender_id>.json.gz` (about 10x smaller than the
indented `.json` files older versions wrote). Both forms are read, so nothing breaks while the two
coexist. To compress an existing archive in place (each file is read back and verified before the
original is removed; a file that fails verification is left untouched):

```bash
docker compose exec bot python -m prozorro.etl.raw_store   # inside the running container
# or, locally:  python -m prozorro.etl.raw_store --raw-dir data/raw
```

## 5. Protecting a public bot (limits, spend cap, health)

The bot answers anyone who finds it, using your OpenAI key. Three layers, all set
in `.env` (defaults shown in `.env.example`):

- **Per-chat rate limit** — one request in flight, 12 per 10 minutes, 60 per UTC day
  (`RATE_LIMIT_*`). Applies to anything that calls the LLM; `/stats`, `/analyze` and
  charts are free and unlimited.
- **Daily spend cap** — `DAILY_LLM_BUDGET_USD` (default 2.0, `0` = off). Estimated from
  the token usage OpenAI reports and kept in `data/llm_usage.json`, so a restart does not
  reset it. At the cap every new LLM request gets a polite refusal until 00:00 UTC.
  At gpt-4o-mini prices a typical answer costs well under a cent.
- **Container limits** — `docker-compose.yml` caps the bot at 3.2 GB (so an out-of-memory
  event kills the bot container, not the neighbour on the same host) and rotates its logs.

**Admin setup.** Send `/id` to the bot, put the number in `ADMIN_IDS=` in `.env`, and
`docker compose up -d` (a restart is enough; no rebuild for `.env` changes). Admins get
`/health`: data age, row counts, memory vs limit, disk, last sync result, today's AI spend.
Non-admins get no reply to `/health`.

## 6. Debugging a flagged answer

The generated/executed SQL for each text-to-SQL attempt is logged at `DEBUG`
level (it used to be unconditional `print()` output). Set `LOG_LEVEL=DEBUG` in
`.env`, restart, then read it with `docker compose logs -f bot`. Never expose
this to end users — the bot deliberately shows only the narrated answer.
