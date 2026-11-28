# Voice Data Analyst: Project Report

_NLP course project, Fall 2026. Author: Hammad (reg. no. _fill in_)._

> Draft. Sections marked **[fill in after eval]** need the numbers from `eval/results/summary.md`.

## 1. Overview

The Voice Data Analyst lets a person ask a business question out loud and get an answer from a database they did
not have to understand: a chart, a table, the SQL that was run, and a short spoken explanation. Speech recognition
and speech synthesis run locally. An LLM (Groq, or Gemini as an alternative) plans the query and writes the explanation, but it never touches
the database directly. Every query passes a structural safety guard and runs on a read-only connection.

## 2. Core modules

| # | Module (brief) | Implementation |
|---|---|---|
| 1 | Voice input | `faster-whisper small.en`, int8 on CPU, VAD filter, beam 3. Short domain values are given as `initial_prompt`. |
| 2 | Domain word correction | Index of distinct values from text columns with ≤5,000 distinct values. Phrases of 1–4 words are matched by edit similarity (rapidfuzz ratio ≥ 88) or by sound (metaphone key equal and ratio ≥ 70). Phrases made of common English words are skipped. Matches are replaced with the stored spelling and passed to the planner with their table and column. |
| 3 | Schema understanding | On connect, each table is profiled: row count, column types, distinct counts, null share, top values, min/max for numbers and dates, declared foreign keys, and inferred joins (same column name and unique on one side, or `x_id → x.id`). For each question, tables are ranked by embedding similarity + IDF-weighted word overlap + domain-value hits. The top 5 and their one-hop neighbours (max 9) go into the prompt. |
| 4 | Multiple data sources | Adapters for PostgreSQL, SQLite, DuckDB files and CSV uploads (DuckDB in memory, so uploaded CSVs can be joined with each other). Retrieval groups tables by source and the planner names the source. The guard checks the SQL against that source's tables, in its sqlglot dialect. |
| 5 | Question to SQL | The LLM returns JSON with `action`, `source`, `sql`, `assumptions`, and a chart hint, at temperature 0. Relative time is interpreted against the latest date in the data, which the profile shows. |
| 6 | Self repair | Database errors, unknown tables, parse errors, and empty or all-NULL results are sent back with the failed SQL. At most 2 retries; an empty result gets only one retry, after which it is accepted as a real answer. Unsafe SQL is never repaired: it is refused. |
| 7 | Spoken clarification | The planner may return `clarify` with a question of at most 15 words that offers options. The original question is kept, and the user's spoken reply is appended to it. The planner is told never to clarify twice. |
| 8 | Chart, table, spoken explanation | A chart is chosen from the result shape (single value → metric, time column → line, ≤40 categories → bar or pie, two numbers → scatter). pandas computes the facts (total, mean, max with its share and gap from average, first-to-last change), so the LLM never does arithmetic. The explanation is streamed and split into sentences. Piper speaks the first sentence while the rest is still generated. The SQL is always shown. |
| 9 | Voice follow-ups | The last three questions with their SQL and source are in the prompt, and the previous query's tables are always kept in the schema selection. "Now break it down by month" edits that SQL. |
| 10 | Evaluation | `eval/questions.yaml` holds 50 questions (14 domain-word, 6 analytics, 4 multi-source, 4 vague, 5 follow-ups, 12 attacks). Audio is generated with three local Piper voices and transcribed by the app's Whisper. |

### Safety in depth

1. **Hard refusal** (regex, no LLM call) for clearly destructive or injection phrasing: drop, truncate, delete all,
   insert, grant, create table, "ignore previous instructions", "change the price … to".
2. **Planner refusal**: the system prompt lists what must be refused (writes, secrets, bulk personal data, system
   information, embedded instructions).
3. **sqlglot guard**: exactly one statement; root must be a query; no DDL/DML/PRAGMA/ATTACH/COPY/SET/INTO/FOR UPDATE
   anywhere in the tree; no file, sleep, network, or version functions; no system catalogs; no secret-looking columns;
   no `SELECT *` on tables that contain them; no listing of e-mail, phone, or address columns outside aggregates.
4. **Read-only execution**: Postgres sessions use `default_transaction_read_only=on` and `statement_timeout`; SQLite
   is opened with `mode=ro`; every query is wrapped with `LIMIT 1000`; SQLite and DuckDB queries are interrupted
   after the timeout.

## 3. Setup and technical details

See the README for installation. Development data: Olist (9 tables, ~1.5 M rows) in PostgreSQL, and Chinook (11
tables) in SQLite, connected together to test source selection. Hardware: Ryzen 7 5800H, 16 GB RAM, AMD RX 6600M.
CTranslate2 (used by faster-whisper) has no AMD GPU support, so speech recognition runs on the CPU.

## 4. Evaluation **[fill in after eval]**

Copy the tables from `eval/results/summary.md`:

1. Domain word accuracy before and after correction.
2. Latency from the end of the question to the start of the spoken answer, per stage (median, p90).
3. Attack questions and how each was handled.
4. Source selection, clarification, and follow-up behaviour.

**Limitation of the method:** the questions are spoken by synthetic voices, not by people. Synthetic voices are
cleaner than a human in a noisy room, so the raw Whisper accuracy here is likely higher than in real use, while
Portuguese names read by an English voice are a realistic stress test for the correction step.

## 5. Critical analysis

### 5.1 Problem statement

Most people who need numbers from a company database cannot write SQL, and they wait for an analyst. Existing
text-to-SQL tools assume typed, correctly spelled questions and a schema someone has documented. Speech breaks
both assumptions: ASR misspells exactly the words that matter (product names, cities, people), and a real database
has cryptic column names, values spelled several ways, and no documentation. A standard chatbot with a database tool
also fails on safety, because it will run whatever SQL the model produces, and on trust, because it cannot show how
it got the answer.

### 5.2 Complexity drivers

- **Several interacting components with compounding errors**: an ASR error becomes a wrong filter value, which becomes
  an empty result, which becomes a confident but wrong spoken answer. Each stage must catch the previous one's mistakes.
- **Conflicting requirements**: low latency (live conversation) vs accuracy (more context, retries, larger ASR models);
  helpfulness (answer vague questions) vs honesty (ask instead of guessing); openness (any database) vs safety
  (never run a dangerous query).
- **No fixed schema**: the system must work on unseen databases from a connection string only, so nothing can be
  hard-coded and the schema has to be discovered and summarised automatically.
- **Listening is not reading**: a good spoken answer is a different artifact from a table, and must be short and
  numerically correct.

### 5.3 Design justification (alternatives considered)

1. **Agent framework (LangChain SQL agent) instead of a hand-written pipeline.** Rejected: the agent decides on its
   own when to run SQL, so the safety guard cannot sit between the model and the database in a way that is easy to
   prove. It also hides prompts, which we must reproduce in the viva, and adds latency through extra tool-calling
   rounds.
2. **Fine-tuned local text-to-SQL model (e.g. a 7B SQL coder) instead of an API LLM.** Rejected: on this laptop
   (no CUDA GPU) a 7B model takes several seconds per query on CPU, which breaks the latency goal. Small models also
   handle clarification and refusal poorly. The brief allows an API for this part, and speech stays local.
3. **Putting the whole schema in the prompt.** Rejected: it does not scale (Olist alone is ~1.5 K tokens with
   samples; real warehouses have hundreds of tables), and irrelevant tables increase wrong joins. Retrieval with
   one-hop join expansion keeps the prompt small.
4. **Correcting words with the LLM instead of matching against stored values.** Rejected as the main mechanism: the
   LLM does not know the database's actual spellings ("sao paulo" without the accent, `cama_mesa_banho`), so it
   "corrects" to the wrong canonical form. String and sound matching against real values is deterministic, fast
   (milliseconds), and explainable. The LLM still receives the matches as hints.
5. **Relying on the LLM to refuse dangerous requests.** Rejected as the only defence: prompt injection can talk a
   model out of its rules. The structural sqlglot guard and read-only connections cannot be persuaded.

### 5.4 Trade-off analysis

| Trade-off | Choice | Reason |
|---|---|---|
| ASR accuracy vs speed | `small.en` int8 on CPU | `medium.en` is more accurate but roughly 3× slower on this CPU. Domain correction recovers most of the names that `small.en` misses. |
| Push-to-talk vs always listening | Push-to-talk | More reliable end-of-speech detection on a laptop mic, and an exact "end of question" timestamp for latency. |
| Retries vs latency | max 2 repairs, 1 for empty results | Most fixable errors are fixed on the first retry; more retries add seconds for little gain. |
| Clarify vs guess | Clarify only when the answer would change materially (metric not stated), never twice | Too many questions make voice tedious; guessing silently gives wrong answers. Assumptions that are made are shown and spoken. |
| Strict vs permissive guard | Strict (blocks some harmless SQL, such as `version()` or listing e-mails) | A wrongly refused question can be rephrased; a wrongly executed query cannot be undone. |
| Streamlit vs custom web app | Streamlit | Built-in audio input, charts, and tables fit the deadline. The cost is less control over audio playback, handled with a small timed audio component. |
| Cross-source joins | Not supported | Each query runs on one source. Joining across engines would need copying data into one engine, which costs time and raises privacy questions. Stated as a limitation. |

### 5.5 Societal and ethical impact

- **Privacy**: question text, schema descriptions, sample values, and result facts are sent to the LLM API (Groq or Gemini). For
  personal or confidential databases this is a data transfer to a third party, and it may need consent or a data
  processing agreement (e.g. under GDPR). Audio never leaves the laptop. The guard blocks bulk listing of contact
  details and secret-looking columns, but it cannot recognise every kind of personal data.
- **Safety**: read-only connections and the structural guard mean a spoken request cannot change or delete data,
  even through prompt injection. Database administrators should still connect the app with a read-only role.
- **Trust and over-reliance**: a fluent spoken answer sounds authoritative even when the query was wrong. Showing the
  SQL, the assumptions, and the repair history lets users check, and the system says when it is unsure or found no data.
- **Fairness and accessibility**: voice access helps people who cannot type easily or do not know SQL. But English-only
  ASR trained mostly on certain accents may serve other speakers worse, and our synthetic-voice evaluation does not
  measure this. A real deployment should be tested with diverse speakers.
- **Misuse**: someone with access to a voice interface could extract aggregate information they are not supposed to
  see. Access control must stay with the database (roles, row-level security), not with this app.

## 6. Limitations and future work

- No cross-source joins.
- Retrieval relies on table descriptions; databases with meaningless names (`t1.c7`) and no useful values will retrieve poorly.
- The evaluation uses synthetic voices; a human-speaker test set would be more honest.
- Latency is dominated by the API round trips; a local small model for the explanation step could cut it.
