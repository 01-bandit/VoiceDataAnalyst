# Architecture

```mermaid
flowchart LR
    subgraph UI["Streamlit UI (app.py)"]
        MIC["Push-to-talk mic"]
        OUT["Chart + table + SQL<br/>+ spoken answer"]
        SRC["Connect: connection string,<br/>SQLite/DuckDB file, CSV upload"]
    end

    subgraph LOCAL["Runs on the laptop"]
        ASR["faster-whisper small.en<br/>(CPU int8, domain-word hint)"]
        TTS["Piper TTS<br/>(sentence by sentence)"]
        COR["Domain word correction<br/>rapidfuzz + metaphone<br/>vs stored DB values"]
        CAT["Catalog<br/>profiles every source:<br/>tables, columns, samples,<br/>ranges, declared + inferred joins"]
        SEL["Schema selection<br/>embeddings + word overlap<br/>+ value hits, 1-hop joins"]
        GUARD["Safety guard (sqlglot)<br/>one SELECT only, no DDL/DML,<br/>no system tables, no secrets,<br/>no file/sleep functions"]
        RUN["Execute<br/>read-only connection,<br/>row limit, timeout"]
        REP["Self repair<br/>error/empty result -> LLM fix<br/>max 2 retries"]
        VIZ["Chart chooser + facts<br/>(pandas computes the numbers)"]
    end

    subgraph API["LLM API: Claude or Gemini (allowed)"]
        PLAN["Planner: sql | clarify | refuse<br/>+ follow-up editing"]
        EXP["Spoken explanation<br/>(streamed)"]
        EMB["Embeddings"]
    end

    DBS[("PostgreSQL / SQLite /<br/>DuckDB / CSV")]

    SRC --> CAT
    DBS --> CAT
    CAT --> EMB
    MIC --> ASR --> COR --> SEL --> PLAN
    CAT --> COR
    CAT --> SEL
    PLAN -- sql --> GUARD --> RUN --> DBS
    RUN -- error / suspicious --> REP --> PLAN
    PLAN -- clarify --> TTS
    PLAN -- refuse --> TTS
    GUARD -- dangerous --> TTS
    RUN --> VIZ --> EXP --> TTS --> OUT
    VIZ --> OUT
```

## One question, step by step

| Stage | Module | What happens |
|---|---|---|
| 1. Voice input | `vda/speech.py` | Whisper transcribes the recording locally. A list of short domain values (categories, cities) is passed as `initial_prompt` to bias recognition. |
| 2. Domain word correction | `vda/correction.py` | Every 1 to 4 word phrase is compared with the values stored in the databases, by spelling and by sound. "sow paolo" becomes `sao paulo`. The matches also tell the planner which table and column hold each value. |
| 3. Schema selection | `vda/catalog.py` | Each table description is scored against the question (embeddings + weighted word overlap + value hits). The top tables and their join neighbours go into the prompt, grouped by data source. |
| 4. Plan | `vda/agent.py` | The LLM (Claude or Gemini) returns JSON: `sql` (with the source and dialect), `clarify` (a short spoken question), or `refuse`. The last three questions and their SQL are included so follow-ups edit the previous query. |
| 5. Guard | `vda/guard.py` | sqlglot parses the SQL. Only one read-only SELECT over known tables passes. Dangerous SQL is refused, never repaired. |
| 6. Execute | `vda/sources.py` | Read-only connection (Postgres `default_transaction_read_only`, SQLite `mode=ro`), row limit 1000, timeout 15 s. |
| 7. Self repair | `vda/agent.py` | A database error, unknown table, or empty result is sent back to the LLM with the error. At most 2 retries. |
| 8. Answer | `vda/viz.py`, `app.py` | A chart type is picked from the result shape. pandas computes the facts (max, average, share, change). The LLM turns the facts into 1 to 3 spoken sentences, and Piper starts speaking the first sentence while the rest is still being generated. |

## Why the safety guard is not only the LLM

The planner is told to refuse dangerous requests, but an LLM can be talked out of a rule. So three layers
must all fail before anything harmful can happen: a regex refusal for obvious destructive requests (no LLM call),
the sqlglot guard (structural, cannot be persuaded), and a read-only connection with limits.
