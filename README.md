# Prozorro Defense AI Explorer

<p align="center">
  <em>A hybrid RAG assistant that turns natural-language questions into validated SQL, semantic search, and structured corruption-detection heuristics over 9,000+ real Ukrainian public procurement records — deployed as a production Telegram bot.</em>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white">
  <img alt="Telegram" src="https://img.shields.io/badge/Telegram-Bot%20API-26A5E4?logo=telegram&logoColor=white">
  <img alt="OpenAI" src="https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?logo=openai&logoColor=white">
  <img alt="DuckDB" src="https://img.shields.io/badge/DuckDB-Analytics-FFF000?logo=duckdb&logoColor=black">
  <img alt="ChromaDB" src="https://img.shields.io/badge/ChromaDB-Vector%20Search-6E56CF">
  <img alt="Status" src="https://img.shields.io/badge/Status-Live-brightgreen">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-yellow.svg">
</p>

## 🚀 Try it Live

**[@Prozorro_Defense_AI_bot](https://t.me/Prozorro_Defense_AI_bot)** — open Telegram and ask it something, in Ukrainian or English:

> *"скільки тендерів на генератори було створено у 2024 році?"*
> *"чи є ознаки дроблення тендерів у базі?"*
> *"дрони для розвідки"*

Deployed 24/7 on a production Linux server via Docker, backed by a live, continuously-updated dataset of Ukrainian defense procurement records.

## Elevator Pitch

An anti-corruption investigative assistant for Ukrainian defense procurement data: it decides for itself whether a question needs a database lookup, a semantic search, or a targeted fraud-detection query, then answers grounded in real evidence — with every claim traceable back to a verifiable source record, and every unsafe or ungrounded answer refused rather than guessed.

## Key Features

- **Hybrid Retrieval-Augmented Generation (RAG)** — a router dispatches each query to one of three engines: text-to-SQL analytics, vector similarity search (`ChromaDB` + multilingual sentence embeddings), or hardcoded investigative SQL templates. Clear-cut questions take a keyword fast path; ambiguous ones get a cheap LLM intent check, with the keyword rules as the fallback if that call fails.
- **Search by news** — paste or forward a news article (or use `/news`) and the bot reports what Prozorro holds about it: the companies it names (with their other contracts, single-bidder share and frequent co-bidders), the buyers, and the products — plus an explicit list of what is *not* in the data and why (period not loaded, supplier masked under martial law, direct defense contracts). The LLM only extracts entities as JSON; the queries are fixed and parametrised and the report is assembled deterministically, so no model writes a sentence about a real company. Personal names are never extracted or printed.
- **Conversation memory** — the last few exchanges per chat are used to rewrite a follow-up ("а скільки з них у 2026?") into a standalone question before routing; the history is never fed to the answer prompts, so it cannot leak into the evidence.
- **Charts in Telegram** — a `/charts` menu with nine charts (top buyers and suppliers, CPV divisions, competition, regions, activity over time, budget vs award, …) filterable by period and defense-only, rendered as PNGs with matplotlib; ranking-shaped SQL answers also get an automatic bar chart. No LLM-written plotting code is ever executed.
- **Correctness measured, not assumed** — a golden-query evaluation (46 Ukrainian cases, including three news articles written for the test set, expected numbers computed by reference SQL against the live database) and a unit-test suite guard every change. Supplier identity is by EDRPOU code, not by name, and the price-deviation metric compares like with like (same CPV, procurement type and size band, at least 5 peers).
- **AST-validated text-to-SQL pipeline** — LLM-generated SQL is never executed directly. Every query is parsed and validated at the **abstract syntax tree level** via `sqlglot` (single `SELECT`/`UNION` only, table whitelisting, no file-access functions) before it ever reaches the database, with an automatic self-correction retry loop on validation failure.
- **Zero-injection-surface parameter binding** — the three built-in corruption-detection templates (tender-splitting, supplier-monopoly, and overpricing analysis) never string-interpolate LLM output into SQL; every extracted parameter is bound as a real query parameter.
- **Deterministic evidence linking** — the LLM never generates links itself. Every tender ID cited in a response is cross-checked in code against what was actually retrieved before being turned into a clickable source link, eliminating hallucinated references by construction.
- **Incremental ETL pipeline** — a resumable, idempotent pipeline (extract → store → load) that syncs only new or modified records. DuckDB tables (`tenders`, `items`, `bids`, `lots`) have primary keys and are updated by transactional upsert — a tender and all its child rows are replaced together — and a full rebuild from the raw archive runs in bounded memory.
- **Provider-agnostic LLM abstraction** — a single internal interface (`prozorro/llm/client.py`) switches between a locally-hosted open-weight model (Ollama) and a hosted API (OpenAI) via one environment variable, with zero changes to calling code.
- **Self-healing job scheduler** — data refreshes run twice a day (03:00 and 15:00, up to 5,000 tenders each, sized from measured weekday volume) via `APScheduler`; runs never overlap, and a startup staleness check that automatically triggers a catch-up sync if a scheduled run was silently missed (e.g., after a host restart) — a real production failure mode identified and fixed through live testing.
- **Safe to run in public** — per-chat rate limits, a persistent daily cap on estimated OpenAI spend, an admin-only `/health` (data age, row counts, memory, last sync, today's AI cost), and container memory and log limits.
- **Containerized, production-deployed** — packaged with `Docker` and `docker-compose` (CPU-only PyTorch image, pinned dependencies), running unattended on a cloud VPS, with CI (lint + tests) on every push.

## Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python 3.13 |
| **Database & Analytics** | DuckDB (SQL analytics engine), Pandas (ETL transformation), matplotlib (charts) |
| **Vector Store / Embeddings** | ChromaDB, `sentence-transformers` (`intfloat/multilingual-e5-large`) |
| **LLM Providers** | OpenAI API (`gpt-4o-mini`), Ollama (local open-weight models) |
| **SQL Safety** | `sqlglot` — AST-level query parsing and validation |
| **Bot Framework** | `aiogram` v3 (async Telegram Bot API) |
| **Scheduling** | APScheduler (`AsyncIOScheduler`) |
| **Deployment** | Docker, Docker Compose, Linux VPS |
| **Data Source** | Prozorro Open Contracting API (Ukraine's public procurement registry) |

## Screenshots

<!-- More screenshots welcome here — e.g. a plain lookup/analytics answer, or the /stats command output. -->

![Corruption-investigation template result with evidence links](docs/screenshots/investigation-example.png)

## Architecture

```mermaid
flowchart TD
    U["User question<br/>(Telegram)"] --> LIM{"Rate limit +<br/>daily budget"}
    LIM -->|refused| BUSY["Polite refusal —<br/>no LLM call"]
    LIM -->|ok| NEWS{"Pasted or forwarded<br/>news article?"}
    NEWS -->|yes| NX["LLM extracts companies,<br/>buyers, products (JSON)"]
    NX --> NQ["Fixed SQL: profiles,<br/>co-bidders, coverage gaps"]
    NQ --> NR["Deterministic report<br/>found / more / not in data"]
    NR --> LINK
    NEWS -->|no| FU{"Follow-up that<br/>needs context?"}
    FU -->|yes| MEM["Rewrite as standalone<br/>question (chat memory)"]
    FU -->|no| INV
    MEM --> INV{"Investigation<br/>trigger word?"}

    INV -->|"tender-splitting / monopoly / overpricing"| TPL["Hardcoded SQL template<br/>+ LLM param extraction"]
    INV -->|no| R{"Router: keyword fast path,<br/>LLM intent check if ambiguous"}

    R -->|quantitative| SQLGEN["Text-to-SQL<br/>(LLM, schema-aware)"]
    R -->|qualitative| EMB["Embed query<br/>(multilingual-e5-large)"]

    SQLGEN --> GATE{"sqlglot AST<br/>validation gate"}
    GATE -->|rejected| RETRY["Feed error back to LLM<br/>up to 3 attempts"]
    RETRY --> SQLGEN
    GATE -->|valid| EXEC["Execute read-only<br/>on DuckDB"]
    TPL --> EXEC

    EXEC --> NARRATE["LLM narrator<br/>(anti-corruption persona)"]
    EMB --> SEARCH["Similarity search<br/>ChromaDB"]
    SEARCH --> THRESH{"Relevance threshold"}
    THRESH -->|nothing clears it| REFUSE["Explicit refusal"]
    THRESH -->|clears it| ANSWER["LLM answer, grounded"]

    NARRATE --> LINK["Deterministic linkify —<br/>only verified tender_numbers"]
    ANSWER --> LINK
    LINK --> OUT["Final answer<br/>(+ bar chart for rankings)"]
    REFUSE --> OUT
```

**The router** is a curated keyword list with a cheap LLM check for the ambiguous cases, rather than a trained classifier — a deliberate, documented tradeoff favoring predictability and debuggability over generality. If the LLM check fails, the keyword rules decide.

**The SQL path** never trusts model output directly: every generated query passes through an AST-level validation gate (`sqlglot`) before touching the database, with a bounded self-correction loop on rejection.

**Every cited tender number is a verified, clickable link** — never one the LLM produced unchecked. The model cites plain identifiers; application code cross-references each one against what was actually retrieved before rendering a link, so a garbled or invented ID stays inert plain text.

## Quick Start / Deployment

The application is fully containerized and designed to run unattended in production.

```bash
git clone https://github.com/Yehor2007/prozorro-defense-ai.git
cd prozorro-defense-ai
cp .env.example .env
# edit .env — set TELEGRAM_BOT_TOKEN (from @BotFather) and either:
#   LLM_PROVIDER=openai + OPENAI_API_KEY=sk-...      (no GPU required)
# or
#   LLM_PROVIDER=ollama                              (requires a local/remote Ollama host)

# build the dataset once (extract -> transform -> load)
python -m prozorro.etl.extract
python -m prozorro.etl.store      # flatten raw JSON -> DuckDB (chunked, idempotent)
python -m prozorro.etl.load

# launch
docker compose up -d --build
docker compose logs -f bot
```

Twice-daily incremental data syncs and startup staleness recovery run automatically once the container is live — no manual intervention required post-deployment. See `DEPLOY.md` for GPU/remote-Ollama variants and additional operational detail, and `CONTEXT.md` for the full engineering log of every issue found and fixed through live testing on the deployed system.

## Operating a public bot

Per-chat rate limits, a persistent daily OpenAI spend cap, an admin-only `/health`, and container memory/log limits are described in [DEPLOY.md](DEPLOY.md#5-protecting-a-public-bot-limits-spend-cap-health).

## Project layout

```
prozorro/              the engine (no Telegram dependency)
  config.py            every path, env read and tunable constant
  llm/                 provider-agnostic chat client (Ollama / OpenAI) and the daily spend ledger
  routing/             router (keyword fast path + LLM intent check) and per-chat memory
  db.py                DuckDB access that waits out a sync's merge
  sql/                 prompts, generation, validation gate, execution, narration
  vector/              embedder, retrieval, grounding guards, vector answer
  investigations/      the three hardcoded corruption-pattern templates
  charts/              nine Telegram charts (matplotlib PNGs) + bar chart for ranking-shaped SQL answers
  formatting/          link / markdown helpers (one copy, shared)
  etl/                 extract -> transform (flatten/clean) -> store (schema, upsert, chunked rebuild) -> load (embeddings), incremental update, raw store
bot/                   Telegram interface (python -m bot): handlers, keyboards, rate limits, /health, scheduler
cli.py                 same engine from a terminal
tests/                 unit tests (no network, no LLM, no model download)
tests/eval/            43 golden Ukrainian queries scored against reference SQL (make eval)
```

## Development

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
ruff check .     # lint
pytest           # unit tests (no network, no LLM calls, no model downloads)
make eval        # golden-query evaluation: real LLM + the live database, run by hand
```

CI runs `ruff` and `pytest` on every push and pull request. `make eval` calls the configured LLM (a few cents on OpenAI) and is the regression guard for answer quality: expected numbers come from reference SQL against the same database, so the checks stay valid as the data grows.

## Project Documentation

- **`CONTEXT.md`** — a chronological engineering log documenting every bug found, its root cause, the fix applied, and how it was verified against the live system — including production issues (an unpinned-dependency version conflict, a silently-missed scheduler run) that were caught only through actual deployment, not code review alone.
- **`DEPLOY.md`** — deployment reference covering Docker Compose configuration, GPU/remote-LLM setup, and scheduling.
