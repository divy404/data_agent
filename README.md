# Ola Data Agent

A multi-agent data assistant built with **LangGraph**, **LangChain**, **Google Gemini**, and **PostgreSQL** (running in Docker).

You give it a natural-language request and a router agent sends it to one of two sub-agents:
- **SQL Analyst** — inspects your PostgreSQL schema, writes a Postgres query, checks that it's read-only, runs it, and explains the result.
- **ETL Analyst** — calls an API endpoint to extract data into `src/ola_data_agent/data/extract/`, or generates and runs Pandas code to transform an existing file and save it to `src/ola_data_agent/data/transform/`.

---

## Project Structure

```text
ola_data_agent/
├── docker-compose.yml                  # PostgreSQL 16 container with persistent volume
├── feed_db.py                          # Creates tables, constraints, indexes & loads CSVs via COPY
├── main.py                             # Entry script that invokes the supervisor data_agent
├── pyproject.toml                      # Dependencies and project metadata (managed with uv)
├── uv.lock
├── data_agent_graph.png                # Rendered LangGraph diagram for data_agent
├── etl_analyst_graph.png               # Rendered LangGraph diagram for etl_analyst
├── sql_analyst_graph.png               # Rendered LangGraph diagram for sql_analyst
└── src/ola_data_agent/
    ├── agents/
    │   ├── data_agent.py               # Router agent connecting sql_analyst & etl_analyst
    │   ├── sql_analyst.py              # Text-to-SQL graph (curate -> context -> generate -> judge -> execute -> answer)
    │   ├── etl_analyst.py              # Tool-calling ETL agent (extract_load_tool, transform_load_tool)
    │   └── scratch.py                  # Quick standalone test script for the SQL judge
    ├── data/
    │   ├── users.csv                   # 10,000 rows
    │   ├── vehicles.csv                # 3,000 rows
    │   ├── rides.csv                   # 20,000 rows
    │   ├── payments.csv                # 16,073 rows
    │   ├── ratings.csv                 # 12,000 rows
    │   ├── extract/                    # Output folder for extracted API data
    │   └── transform/                  # Output folder for transformed datasets
    ├── models/
    │   └── schema.py                   # Pydantic state and structured-output schemas
    └── utils/
        ├── database.py                 # DatabaseUtil wrapper (per-call psycopg2 connections, schema dump, query runner)
        ├── etl_tools.py                # EtlTools (API extraction, top-3-row context reader, code executor)
        └── llm_pick.py                 # Gemini model selector (high / medium / low)
```

---

## How the Agents Work

```text
START
  └── router_node (classifies request as "sql" or "etl")
        ├── sql_node  ──► sql_analyst subgraph  ──► END
        └── etl_node  ──► etl_analyst subgraph  ──► END
```

### 1. Router Agent (`data_agent.py`)
Uses structured output (`RouterSchema`) to classify the user's message as either `sql` or `etl`, then forwards it to the matching sub-agent.

### 2. SQL Analyst (`sql_analyst.py`)
1. **`curate_quest`** — rewrites the user question using the `low` model (`gemini-3.5-flash-lite`).
2. **`prompt_query_context`** — connects to Postgres via `DatabaseUtil.schema_details("public")` and builds a prompt containing table names, column types, and 5 sample rows per table.
3. **`generate_sql`** — generates a Postgres query with the `medium` model (`gemini-3.5-flash`) and strips any ```` ```sql ... ``` ```` markdown fences.
4. **`is_safe_sql`** — asks an LLM judge (`JudgeSchema`) whether the query is read-only (`Yes` / `No`).
5. **`execute_sql` / `canceled_sql`** — runs the query against Postgres if approved, or stops and explains why it was rejected.
6. **`represent_final_answer`** — turns the raw query output into a plain-English answer.

Each node returns a partial dict update so LangGraph's `messages` reducer (`operator.add`) doesn't duplicate chat history.

### 3. ETL Analyst (`etl_analyst.py`)
A tool-calling loop (`llm_node` ↔ `tool_node`) backed by two tools in `EtlTools`:
- **`extract_load_tool`** — fetches JSON from an API URL and writes `extracted_data.<format>` (`csv`, `json`, or `parquet`) under `src/ola_data_agent/data/`. Relative paths like `data/extract`, `extract`, or `src/ola_data_agent/data/extract` all resolve cleanly inside `src/ola_data_agent/data/`.
- **`transform_load_tool`** — reads the top 3 rows of an input file for context, asks Gemini for Pandas code, strips markdown fences safely (`removeprefix`/`removesuffix`), and runs the generated code to save the transformed output.

### Database Schema (`public`)
Loaded by `feed_db.py` in foreign-key order: `users` → `vehicles` → `rides` → `payments` → `ratings`.
- **`users`** (`user_id`, name, email, phone, city, province, `user_type`, `signup_date`, `is_active`)
- **`vehicles`** (`vehicle_id`, `driver_id` → `users`, make, model, year, `license_plate`, color, `is_active`)
- **`rides`** (`ride_id`, `rider_id`/`driver_id` → `users`, timestamps, pickup/dropoff lat/lng, `distance_km`, `fare`, `surge_multiplier`, `status`, `cancellation_reason`)
- **`payments`** (`payment_id`, `ride_id` → `rides`, `user_id` → `users`, `amount`, `payment_method`, `payment_status`, `transaction_id`, `payment_time`)
- **`ratings`** (`rating_id`, `ride_id` → `rides`, `rider_id`/`driver_id` → `users`, `rating` 1–5 check constraint, `comment`, `rated_at`)

---

## Setup

### Prerequisites
- Python **3.14+** and [`uv`](https://docs.astral.sh/uv/)
- **Docker Desktop**
- A **Google AI Studio API key** (`GOOGLE_API_KEY`)

### 1. Create `.env` in the project root
```env
GOOGLE_API_KEY=your_gemini_api_key
host=localhost
port=5432
database=ola_db
user=ola_user
password=ola_password
```
*(The lowercase DB keys match what `docker-compose.yml`, `feed_db.py`, `database.py`, and `sql_analyst.py` expect. `.env` is already in `.gitignore`.)*

### 2. Install dependencies
```bash
uv sync
```

### 3. Start PostgreSQL in Docker
```bash
docker compose up -d
docker ps
```
Make sure `ola_postgres` shows status `(healthy)` and `PORTS` includes `0.0.0.0:5432->5432/tcp` — not just `5432/tcp`.

> **Port conflict on macOS:** If you have a native PostgreSQL service already bound to `5432`, Docker may start the container without publishing the host port and Python will hit the wrong Postgres (resulting in `password authentication failed for user "ola_user"`). Either stop the local Postgres service (`sudo launchctl bootout system/postgresql-18` for the EDB installer, or `brew services stop postgresql@...` for Homebrew) or change `port=5433` in `.env` and run `docker compose up -d --force-recreate`.

### 4. Create tables and load the CSVs
```bash
uv run python feed_db.py
```
`feed_db.py` creates the schema, tables, foreign keys, and indexes, truncates existing rows so re-runs stay clean, and bulk-loads all 5 CSVs using Postgres `COPY`.

You can sanity-check the connection with `DatabaseUtil`:
```bash
uv run python -m ola_data_agent.utils.database
```
This writes a schema dump to `test_schema_details.txt`.

---

## Running the Agents

Run the top-level router:
```bash
uv run python main.py
```

Or run any agent directly while iterating:
```bash
uv run python src/ola_data_agent/agents/data_agent.py
uv run python src/ola_data_agent/agents/sql_analyst.py
uv run python src/ola_data_agent/agents/etl_analyst.py
```

Quick check that `EtlTools` can read extracted data:
```bash
uv run python src/ola_data_agent/utils/etl_tools.py
```

---

## Model Configuration

Defined in `src/ola_data_agent/utils/llm_pick.py`:

| Tier | Model |
| --- | --- |
| `high` | `gemini-3.1-pro-preview` |
| `medium` | `gemini-3.5-flash` |
| `low` | `gemini-3.5-flash-lite` |

The agents currently use `medium` and `low` because `gemini-3.1-pro-preview` has a `0` request limit on the Gemini Free Tier.

---

## Limitations & Known Gotchas

- **Gemini Free Tier quotas and latency:** `gemini-3.1-pro-preview` isn't usable without billing (`limit: 0`), and `gemini-3.5-flash` (which routes to `gemini-3.6-flash`) is capped at **20 requests/day** on the Free Tier. Since Gemini 3.x models think by default, a multi-step SQL run can take 30s–2m+. Switching nodes to `low` (`gemini-3.5-flash-lite`) helps with both quota and speed. (It also logs a harmless warning that `temperature` is ignored.)
- **Unsandboxed code execution in `etl_tools.py`:** `EtlTools.execute_code()` runs raw `exec(code)` on LLM-generated Pandas code. That's fine for local experiments with trusted prompts, not for production or untrusted input.
- **LLM-only SQL safety check:** `is_safe_sql` relies on an LLM judge rather than a deterministic SQL parser or a read-only PostgreSQL role, and `DatabaseUtil.execute_sql()` commits after executing whatever query gets through.
- **Single-hop routing & state handling in `data_agent.py`:** The router handles one intent per run (`sql` *or* `etl`, not both chained together). In `data_agent.py`, `etl_node` and `sql_node` also append the full sub-agent result dicts to `state.messages` and return the entire `state` object (which duplicates `messages` under the `operator.add` reducer). Cleaning those up to return partial dicts like `sql_analyst.py` and `etl_analyst.py` would fix that.
- **Import-time network calls:** `data_agent.py` calls `draw_mermaid_png()` at the top level (outside `if __name__ == "__main__":`), which makes a request to `mermaid.ink` every time the module is imported. `etl_analyst.py` does the same inside `__main__`.
- **Assumptions in `extract_load()`:** Expects the API JSON response to have a top-level `results` list (tailored to the PokéAPI test endpoint) and always writes to `extracted_data.<format>`, so repeated extracts to the same folder overwrite the previous file.
- **Parquet & `requests` dependencies:** Writing/reading `.parquet` requires installing `pyarrow` (`uv add pyarrow`). Also, `requests` is imported directly in `etl_tools.py` but isn't explicitly listed in `pyproject.toml` yet — it currently relies on being installed transitively.
- **Over-eager question curation:** `curate_quest` in `sql_analyst.py` asks Gemini to "curate" without telling it to return a single sentence, so the model can output multiple rewrite options with commentary, bloating the prompt sent to `generate_sql`.
- **Hardcoded prompts & destructive reloads:** `main.py` and the agent scripts run hardcoded example prompts (no CLI or web UI yet), and `feed_db.py` runs `TRUNCATE ... CASCADE` on every execution.
- **No automated test suite yet:** Verification so far has been manual runs and ad-hoc checks.
