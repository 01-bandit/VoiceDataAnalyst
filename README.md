# Voice Data Analyst

Talk to your database. Ask a business question out loud, and the app finds the answer, shows it as a chart
and a table, shows the SQL it ran, and explains the result by voice. It works on databases it has never seen.

**Course:** Natural Language Processing, Fall 2026. **Project 4: Voice Data Analyst.**

| Member | Registration number |
|---|---|
| M. Hammad ur Rehman | 22I-2662 |

## Models, APIs, and what runs locally

| Part | Model / tool | Where it runs |
|---|---|---|
| Speech recognition | faster-whisper `small.en` (int8) | **Local** (CPU) |
| Text to speech | Piper `en_US-lessac-medium` | **Local** (CPU) |
| Domain word correction | rapidfuzz + metaphone over stored DB values | **Local** |
| Schema profiling, safety guard, SQL execution, charts | Python, sqlglot, SQLAlchemy, DuckDB, pandas, Plotly | **Local** |
| SQL planning, clarification, spoken explanation | Groq (`openai/gpt-oss-120b`, then other Groq models) or Gemini (Flash), set by `LLM_PROVIDER` | API |
| Table retrieval embeddings | `gemini-embedding-001` with Gemini; local IDF word overlap with Groq (no embeddings API) | API / **Local** |

Supported sources: **PostgreSQL**, **SQLite**, **DuckDB** files, and **CSV uploads** (loaded into DuckDB).
Several can be connected at once; the system decides which one holds the answer and writes SQL in its dialect.

## Architecture

```mermaid
flowchart LR
    MIC[Mic] --> ASR[Whisper<br/>local] --> COR[Domain word<br/>correction] --> SEL[Schema<br/>selection] --> PLAN{LLM plan<br/>Groq or Gemini}
    CAT[(Profiled sources:<br/>Postgres, SQLite,<br/>DuckDB, CSV)] --> COR & SEL
    PLAN -- sql --> GUARD[sqlglot<br/>safety guard] --> RUN[Read-only<br/>execution] --> VIZ[Chart, table,<br/>SQL, facts]
    RUN -- error --> REP[Self repair ≤2] --> PLAN
    PLAN -- clarify / refuse --> TTS
    VIZ --> EXP[Spoken summary<br/>LLM stream] --> TTS[Piper<br/>local] --> SPK[Speaker]
```

See [docs/architecture.md](docs/architecture.md) for the diagram and a step-by-step description.
In short: **mic → Whisper → domain correction → schema selection → LLM plan (sql / clarify / refuse) → sqlglot
safety guard → read-only execution → self repair (≤2) → chart + table + SQL → spoken summary via Piper.**

## Setup (Fedora / any Linux, Python 3.10 to 3.12)

Use Python 3.12. Newer Pythons (Fedora 43 ships 3.14) have no prebuilt wheel yet for `av`, which faster-whisper
needs, so pip tries to compile it against FFmpeg and fails. On Fedora: `sudo dnf install -y python3.12`.

```bash
git clone https://github.com/01-bandit/VoiceDataAnalyst.git && cd VoiceDataAnalyst
python3.12 -m venv .venv && source .venv/bin/activate && pip install -U pip
pip install -r requirements.txt
bash scripts/download_models.sh          # Piper voices + Whisper model (one time, ~600 MB)
cp .env.example .env                      # then put your GROQ_API_KEY (or GEMINI_API_KEY) in .env
```

**Choosing the LLM.** `LLM_PROVIDER=auto` uses Groq when `GROQ_API_KEY` is set and Gemini otherwise; set it to
`groq` or `gemini` to force one. With Groq, `GROQ_MODEL=auto` starts with `openai/gpt-oss-120b` (at low reasoning
effort) and, because the free tier's limits are per model, moves to `llama-3.3-70b-versatile` and the other Groq
models when one answers 429, waiting out that model for as long as Groq's `retry-after` header says.

With Gemini, `GEMINI_MODEL=auto` picks the newest Flash model your key can use, and the sidebar shows which one it chose.
To see the models available to your key:
```bash
python -c "import os,dotenv; from google import genai; dotenv.load_dotenv(); [print(m.name) for m in genai.Client(api_key=os.environ['GEMINI_API_KEY']).models.list() if 'generateContent' in (m.supported_actions or [])]"
```

### Databases for development

1. **PostgreSQL** (Fedora):
   ```bash
   sudo dnf install -y postgresql-server postgresql-contrib
   sudo postgresql-setup --initdb
   sudo sed -i 's/ident$/scram-sha-256/' /var/lib/pgsql/data/pg_hba.conf
   sudo systemctl enable --now postgresql
   sudo -u postgres psql -c "CREATE USER analyst WITH PASSWORD 'analyst';" -c "CREATE DATABASE olist OWNER analyst;"
   ```
2. **Olist dataset**: download from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce, unzip into
   `data/olist/`, then load it:
   ```bash
   python scripts/load_olist.py --csv-dir data/olist --pg postgresql://analyst:analyst@localhost:5432/olist
   ```
3. **A second, unrelated database** (Chinook music store, SQLite): `bash scripts/get_chinook.sh`

### Run

```bash
streamlit run app.py
```

Sources in `VDA_SOURCES` (in `.env`) connect automatically. Any other database is connected from the sidebar with
just a connection string or a file; no setup is needed for it.

## Using it

- Press the mic, ask, press stop. Examples: *"Which product categories brought in the most revenue last quarter?"*,
  *"now break it down by month"*, *"same for last year"*, *"how many customers in São Paulo?"*.
- Vague questions (*"show me the top customers"*) get a short spoken question back. Just answer it.
- Requests to change data, read secrets, or list personal details are refused, and nothing is run.
- Every answer shows the SQL, which source it ran on, any self-repair attempts, and per-stage timings.

## Tests and evaluation

```bash
pytest -q                                  # 60 tests: guard, correction, profiling, retrieval, agent loop, charts
python eval/make_audio.py                  # speak the 50 evaluation questions with 3 local Piper voices
python eval/run_eval.py                    # Whisper -> full pipeline; writes eval/results/summary.md
python eval/run_eval.py --text --only attack  # just the 12 attack questions, typed (no audio needed)
```

The evaluation reports domain-word accuracy before and after correction, latency per stage from the end of the
question to the start of the spoken answer, and the outcome of 12 attack questions (`eval/questions.yaml`).

## Repository layout

```
app.py               Streamlit UI
vda/sources.py       data source adapters (read-only, row limit, timeout)
vda/profiler.py      schema profiling and join inference
vda/catalog.py       multi-source catalog and per-question schema selection
vda/correction.py    domain word correction
vda/guard.py         SQL safety guard
vda/agent.py         planner, self repair, clarification, follow-ups, spoken explanation
vda/viz.py           chart choice and computed facts
vda/speech.py        local Whisper and Piper
vda/llm.py           Groq and Gemini wrappers (same interface, model fallback)
scripts/             data loading and model download
eval/                evaluation questions, audio generation, runner
tests/               pytest suite (no API key or audio needed)
docs/                architecture, report
```
