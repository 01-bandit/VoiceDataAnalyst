"""Voice Data Analyst: Streamlit UI.  Run:  streamlit run app.py"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import tempfile
import time
import wave
from pathlib import Path

import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from vda.agent import Analyst
from vda.catalog import Catalog
from vda.log import log
from vda.mic import vad_mic
from vda.sources import DuckDBSource, open_source

st.set_page_config(page_title="Voice Data Analyst", page_icon="🎙️", layout="wide")


# ---------------------------------------------------------------- state
@st.cache_resource(show_spinner=False)
def get_llm():
    from vda.llm import make_llm

    return make_llm()


def init_state():
    if "catalog" in st.session_state:
        return
    try:
        llm = get_llm()
        st.session_state.llm_error = None
    except Exception as e:
        llm = None
        st.session_state.llm_error = str(e)
    cat = Catalog(llm)
    st.session_state.catalog = cat
    st.session_state.analyst = Analyst(cat, llm)
    st.session_state.turns = []
    st.session_state.seen_audio = None
    st.session_state.uploads = None
    st.session_state.source_errors = []
    # Optional auto-connect: VDA_SOURCES="olist=postgresql://...;music=data/chinook.sqlite"
    for item in filter(None, os.getenv("VDA_SOURCES", "").split(";")):
        name, _, target = item.partition("=")
        try:
            cat.add_source(open_source(name.strip(), target.strip()))
        except Exception as e:
            st.session_state.source_errors.append(f"{name}: {e}")


init_state()
cat: Catalog = st.session_state.catalog
analyst: Analyst = st.session_state.analyst


# ---------------------------------------------------------------- speech helpers
@st.cache_resource(show_spinner="Loading speech recognition model…")
def warm_whisper():
    from vda import speech

    from vda.config import settings
    speech._whisper(settings.whisper_model, settings.whisper_device, settings.whisper_compute)
    return True


def wav_seconds(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav)) as w:
        return w.getnframes() / float(w.getframerate())


PLAYER = """
<style>
  body {{ margin: 0; font-family: "Source Sans Pro", system-ui, sans-serif; background: transparent; }}
  button {{ font-size: 14px; padding: 6px 14px; border-radius: 18px; border: 1px solid #ff4b4b;
           background: #fff; color: #ff4b4b; cursor: pointer; }}
  button:hover {{ background: #ff4b4b; color: #fff; }}
  @media (prefers-color-scheme: dark) {{ button {{ background: #262730; }} }}
</style>
<audio id="a" src="data:audio/wav;base64,{b64}"></audio>
<button id="stop" style="display:{show}">⏹ Stop speaking</button>
<script>
// Every clip of an answer, and the mic, share one channel. "stop" silences all clips, including
// ones still waiting to start. The newest clip owns the button: when a later clip loads it says
// "busy" and the earlier clip hides its own button, so only one button shows at a time.
const ch = new BroadcastChannel("vda-speech");
const a = document.getElementById("a"), btn = document.getElementById("stop");
const hide = () => {{ btn.style.display = "none"; }};
let stopped = false;
const timer = setTimeout(() => {{ if (!stopped) a.play().catch(hide); }}, {delay_ms});
a.onended = hide;
const stop = () => {{ stopped = true; clearTimeout(timer); a.pause(); hide(); }};
ch.onmessage = (m) => {{
  const type = (m.data || {{}}).type;
  if (type === "stop") stop();
  else if (type === "busy") hide();
}};
btn.onclick = () => {{ ch.postMessage({{ type: "stop" }}); stop(); }};
ch.postMessage({{ type: "busy" }});
</script>
"""


def play(wav: bytes, delay_ms: int = 0, key: str = "", stop_button: bool = False):
    """Autoplay a clip after `delay_ms` (used to queue the rest of the answer after the first sentence).

    With stop_button, the clip shows a "Stop speaking" button (until it ends, or a later clip takes
    over) that silences every clip of the answer, including ones not started yet. The mic stops it too.
    """
    b64 = base64.b64encode(wav).decode()
    components.html(PLAYER.format(b64=b64, key=key, delay_ms=int(delay_ms),
                                  show="inline-block" if stop_button else "none"),
                    height=44 if stop_button else 0)


# ---------------------------------------------------------------- sidebar: data sources
with st.sidebar:
    st.header("Data sources")
    if st.session_state.llm_error:
        st.error(st.session_state.llm_error)
    elif analyst.llm is not None:
        st.caption(f"LLM: {analyst.llm.model}")
    for err in st.session_state.source_errors:
        st.warning(err)
    for name, prof in list(cat.profiles.items()):
        with st.expander(f"**{name}** · {prof.source.kind} · {len(prof.tables)} tables"):
            st.caption(", ".join(sorted(prof.tables)))
            if st.button("Disconnect", key=f"rm_{name}"):
                cat.remove_source(name)
                if st.session_state.uploads is prof.source:
                    st.session_state.uploads = None
                analyst.reset()
                st.rerun()

    with st.form("connect", clear_on_submit=True):
        st.caption("Connect with a connection string or a file path")
        name = st.text_input("Name", placeholder="sales")
        target = st.text_input("Connection", placeholder="postgresql://user:pass@localhost:5432/db  or  data/shop.sqlite")
        if st.form_submit_button("Connect") and target:
            try:
                with st.spinner("Profiling the database…"):
                    p = cat.add_source(open_source(name or f"source{len(cat.profiles) + 1}", target))
                st.success(f"Connected: {len(p.tables)} tables, {len(p.values):,} domain values indexed")
            except Exception as e:
                st.error(f"Could not connect: {e}")

    files = st.file_uploader("Or upload CSV / SQLite / DuckDB files", type=["csv", "db", "sqlite", "sqlite3", "duckdb"],
                             accept_multiple_files=True)
    if files and st.button("Add uploaded files"):
        updir = Path(tempfile.gettempdir()) / "vda_uploads"
        updir.mkdir(exist_ok=True)
        csvs = []
        for f in files:
            path = updir / f.name
            path.write_bytes(f.getvalue())
            if path.suffix.lower() == ".csv":
                csvs.append(path)
            else:
                try:
                    cat.add_source(open_source(path.stem, str(path)))
                except Exception as e:
                    st.error(f"{f.name}: {e}")
        if csvs:
            # All CSVs live together in one DuckDB source so they can be joined.
            old = st.session_state.uploads
            src = DuckDBSource("uploads")
            if old is not None:
                for t in old.tables():
                    src.con.register("_tmp", old.con.table(t).df())
                    src.con.execute(f"CREATE OR REPLACE TABLE {src.quote(t)} AS SELECT * FROM _tmp")
                    src.con.unregister("_tmp")
                cat.remove_source("uploads")
            for c in csvs:
                src.add_csv(c)
            cat.add_source(src)
            st.session_state.uploads = src
        st.rerun()

    st.divider()
    pause_s = st.slider("Stop listening after a pause of (seconds)", 0.8, 3.0, 1.8, 0.1,
                        help="Raise this if the mic cuts you off before you finish.")
    if st.button("New conversation"):
        analyst.reset()
        st.session_state.turns = []
        st.rerun()


# ---------------------------------------------------------------- main
st.title("🎙️ Voice Data Analyst")
st.caption("Ask a business question out loud. Speech recognition and voice run on this laptop.")

if not cat.profiles:
    st.info("Connect a database or upload a CSV in the sidebar to begin.")


def render_turn(turn: dict, idx: int):
    ans = turn["answer"]
    with st.chat_message("user"):
        st.markdown(f"**Heard:** {turn['heard']}")
        if ans.correction and ans.correction.changed:
            fixes = ", ".join(f"“{m.heard}” → **{m.value}**" for m in ans.correction.changed)
            st.caption(f"Corrected using database values: {fixes}")
    with st.chat_message("assistant"):
        icon = {"clarify": "❓", "refuse": "🛑", "error": "⚠️"}.get(ans.kind, "")
        st.markdown(f"{icon} {turn['spoken']}")
        if ans.kind == "result":
            if ans.assumptions:
                st.caption(f"Assumed: {ans.assumptions}")
            spec, df = ans.chart, ans.df
            if spec.kind == "metric":
                st.metric(spec.y, f"{df[spec.y].iloc[0]:,.2f}" if isinstance(df[spec.y].iloc[0], float)
                          else df[spec.y].iloc[0])
            elif spec.kind != "none":
                plot = {"bar": px.bar, "line": px.line, "pie": None, "scatter": px.scatter}[spec.kind]
                fig = (px.pie(df, names=spec.x, values=spec.y) if spec.kind == "pie"
                       else plot(df, x=spec.x, y=spec.y, color=spec.color))
                st.plotly_chart(fig, use_container_width=True, key=f"chart{idx}")
            st.dataframe(df, use_container_width=True, hide_index=True)
            with st.expander(f"SQL ran on **{ans.source}**"
                             + (f" (fixed after {len(ans.attempts) - 1} failed attempt(s))" if len(ans.attempts) > 1 else "")):
                st.code(ans.sql, language="sql")
                for a in ans.attempts[:-1]:
                    st.caption(f"Attempt {a['attempt']} failed: {a.get('error') or str(a.get('rows', 0)) + ' rows'}")
                    st.code(a["sql"], language="sql")
        with st.expander("Timings"):
            st.json({k: round(v, 3) if isinstance(v, float) else v for k, v in turn["timings"].items()})


for i, t in enumerate(st.session_state.turns):
    render_turn(t, i)

if analyst.pending_clarification:
    st.info("Waiting for your answer to the question above. Just say it.")

typed = st.chat_input("…or type a question")
with st.expander("Mic not working? Record manually"):
    manual = st.audio_input("Push to talk", key=f"manual{len(st.session_state.turns)}")


def heard_from(wav: bytes, trailing_silence_s: float = 0.0):
    warm_whisper()
    from vda.speech import transcribe

    with st.spinner("Transcribing…"):
        text, asr_s = transcribe(wav, cat.corrector.asr_hint())
    timings = {"asr": asr_s}
    log.info("HEARD %r (asr %.2fs, %d bytes audio)", text, asr_s, len(wav))
    if trailing_silence_s:
        # Time the VAD waited after the last word before deciding the question was over.
        timings["vad_end_of_speech_wait"] = trailing_silence_s
    if not text:
        st.warning("I didn't catch that. Please try again.")
    return text, timings


question, heard_timings = None, {}
mic_value = st.session_state.get("mic")
if mic_value and mic_value.get("id") != st.session_state.seen_audio:
    st.session_state.seen_audio = mic_value["id"]
    question, heard_timings = heard_from(base64.b64decode(mic_value["wav"]),
                                         mic_value.get("trailing_silence_ms", 0) / 1000)
elif manual is not None:
    data = manual.getvalue()
    h = hashlib.md5(data).hexdigest()
    if h != st.session_state.seen_audio:
        st.session_state.seen_audio = h
        question, heard_timings = heard_from(data)
elif typed:
    question = typed
    log.info("TYPED %r", typed)

def answer(question: str, heard_timings: dict) -> int:
    """Answer one question; returns the mic auto-start delay (ms) or -1."""
    from vda.speech import speak

    t_start = time.perf_counter()
    from vda.llm import LLMUnavailable

    try:
        with st.spinner("Thinking…"):
            ans = analyst.ask(question)
    except LLMUnavailable as e:
        log.warning("LLM unavailable: %s", e)
        st.warning(f"⏳ {e}")
        return -1
    timings = {**heard_timings, **ans.timings}
    spoken, first_audio, clips = [], None, []
    t = time.perf_counter()
    first_slot = st.empty()
    tts_error, started = None, time.perf_counter()
    def sentences():
        # If the LLM is overloaded for the explanation, still show the chart and table.
        try:
            yield from analyst.explain_stream(ans)
        except LLMUnavailable:
            yield "Here is the result. I couldn't write a spoken summary because the language model is busy right now."

    for sentence in sentences():
        spoken.append(sentence)
        if tts_error:
            continue
        try:
            wav = speak(sentence)
        except Exception as e:  # missing voice model etc.: keep the text answer
            tts_error = str(e)
            log.exception("TTS failed")
            continue
        clips.append(wav)
        if first_audio is None:
            first_audio = time.perf_counter()
            timings["explain_first_sentence_llm_plus_tts"] = first_audio - t
            timings["END_OF_QUESTION_TO_FIRST_AUDIO"] = (first_audio - t_start + heard_timings.get("asr", 0)
                                                         + heard_timings.get("vad_end_of_speech_wait", 0))
            with first_slot:
                play(wav, key="first", stop_button=True)
            started = time.perf_counter()
    if tts_error:
        st.warning(f"Voice output unavailable: {tts_error}")
    if len(clips) > 1:
        from vda.speech import concat_wavs

        remaining_ms = max(0, int((wav_seconds(clips[0]) - (time.perf_counter() - started)) * 1000) + 150)
        play(concat_wavs(clips[1:]), delay_ms=remaining_ms, key="rest", stop_button=True)
    timings["total_spoken_answer"] = time.perf_counter() - t_start
    st.session_state.turns.append({"heard": question, "answer": ans, "spoken": " ".join(spoken) or ans.message,
                                   "timings": timings})
    render_turn(st.session_state.turns[-1], len(st.session_state.turns) - 1)
    log.info("SPOKEN %r | timings %s", " ".join(spoken)[:300],
             {k: round(v, 2) for k, v in timings.items() if isinstance(v, float)})
    if ans.kind == "clarify":
        # Listen for the answer as soon as the spoken question has finished playing.
        return int(sum(wav_seconds(c) for c in clips) * 1000) + 400
    return -1



autostart_ms = -1
if question and analyst.llm is None:
    st.error("The LLM is not configured. Add GROQ_API_KEY (or GEMINI_API_KEY) to .env and restart.")
elif question and not cat.profiles:
    st.error("Connect a data source first.")
elif question:
    try:
        autostart_ms = answer(question, heard_timings)
    except Exception as e:  # show the problem instead of failing silently
        log.exception("Failed to answer %r", question)
        st.error(f"Something went wrong: {e}. Details are in logs/vda.log.")
        with st.expander("Error details"):
            st.exception(e)

st.divider()
vad_mic(key="mic", silence_ms=int(pause_s * 1000), autostart_ms=autostart_ms, turn=len(st.session_state.turns))
