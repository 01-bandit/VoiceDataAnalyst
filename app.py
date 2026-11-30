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

import streamlit as st
import streamlit.components.v1 as components

from vda.agent import Analyst
from vda.catalog import Catalog
from vda.log import log
from vda.mic import vad_mic
from vda.sources import DuckDBSource, open_source
from vda.theme import CSS, build_figure, hero, kpi_cards
from vda.viz import compact, insights

st.set_page_config(page_title="Voice Data Analyst", page_icon="🛍️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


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
  button {{ font-size: 15px; padding: 6px 14px; border-radius: 18px; border: 1px solid #c7c9d1;
           background: transparent; color: inherit; cursor: pointer; }}
  button:hover {{ border-color: #dc2626; color: #dc2626; }}
  button:focus-visible {{ outline: 2px solid #0D9488; outline-offset: 2px; }}
  body {{ color: #31333f; }}
  @media (prefers-color-scheme: dark) {{ body {{ color: #fafafa; }} button {{ border-color: #4a4c55; }} }}
</style>
<audio id="a" src="data:audio/wav;base64,{b64}"></audio>
<button id="stop" style="display:{show}" aria-label="Stop the spoken answer">⏹ Stop speaking</button>
<script>
// All clips of an answer, and the mic, share one channel. "stop" silences every clip, including
// ones still waiting to start. Only the first clip shows the button; later clips say "busy" while
// they wait or play and "idle" when done, so the button stays until the whole answer has been read.
const ch = new BroadcastChannel("vda-speech"), me = Math.random().toString(36).slice(2);
const a = document.getElementById("a"), btn = document.getElementById("stop"), others = new Set();
let mineDone = false, stopped = false;
const refresh = () => {{ if (stopped || (mineDone && others.size === 0)) btn.style.display = "none"; }};
const finish = () => {{
  if (mineDone) return;
  mineDone = true; ch.postMessage({{ type: "idle", id: me }});
  setTimeout(refresh, 1500);   // give the rest of the answer a moment to arrive
}};
const timer = setTimeout(() => {{ if (!stopped) a.play().catch(finish); }}, {delay_ms});
a.onended = finish;
const stop = () => {{ stopped = true; clearTimeout(timer); a.pause(); finish(); refresh(); }};
ch.onmessage = (m) => {{
  const d = m.data || {{}};
  if (d.type === "stop") stop();
  else if (d.type === "busy") others.add(d.id);
  else if (d.type === "idle") {{ others.delete(d.id); refresh(); }}
}};
btn.onclick = () => {{ ch.postMessage({{ type: "stop" }}); stop(); }};
ch.postMessage({{ type: "busy", id: me }});
</script>
"""


def play(wav: bytes, delay_ms: int = 0, key: str = "", stop_button: bool = False):
    """Autoplay a clip after `delay_ms` (used to queue the rest of the answer after the first sentence).

    With stop_button, the clip shows a "Stop speaking" button until the whole answer has been read;
    it silences every clip of the answer, including ones not started yet. The mic stops it too.
    """
    b64 = base64.b64encode(wav).decode()
    components.html(PLAYER.format(b64=b64, key=key, delay_ms=int(delay_ms),
                                  show="inline-block" if stop_button else "none"),
                    height=40 if stop_button else 0)


EXAMPLES = [("🏆", "Best sellers", "What are the top 5 products by revenue?"),
            ("📈", "Sales trend", "Show revenue by month for the last year"),
            ("🗺️", "Customers", "How many customers are there in each state?"),
            ("🚚", "Delivery", "What is the average delivery time by state?")]


def confirm(label: str, question: str, action: str, key: str) -> bool:
    """A destructive action behind a popover that asks first (never act on the first click)."""
    with st.popover(label, use_container_width=False):
        st.warning(question, icon=":material/warning:")
        return st.button(action, key=key, type="primary", icon=":material/delete:")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Data sources", anchor=False)
    for err in st.session_state.source_errors:
        st.warning(err, icon=":material/error:")
    if not cat.profiles:
        st.caption("Nothing connected yet.")
    for name, prof in list(cat.profiles.items()):
        with st.expander(f"**{name}** · {prof.source.kind} · {len(prof.tables)} tables", icon=":material/database:"):
            st.markdown(", ".join(f"`{t}`" for t in sorted(prof.tables)))
            if confirm("Disconnect", f"Disconnect **{name}**? You can connect it again later.",
                       "Disconnect", key=f"rm_{name}"):
                cat.remove_source(name)
                if st.session_state.uploads is prof.source:
                    st.session_state.uploads = None
                analyst.reset()
                st.rerun()

    with st.expander("Connect a database", icon=":material/add_link:", expanded=not cat.profiles):
        with st.form("connect", clear_on_submit=True, border=False):
            name = st.text_input("Name", placeholder="sales")
            target = st.text_input("Connection string or file path",
                                   placeholder="postgresql://user:pass@localhost:5432/db")
            st.caption("Also accepts a path such as data/shop.sqlite or data/shop.duckdb.")
            if st.form_submit_button("Connect", type="primary") and target:
                try:
                    with st.spinner("Profiling the database…"):
                        p = cat.add_source(open_source(name or f"source{len(cat.profiles) + 1}", target))
                    st.success(f"Connected: {len(p.tables)} tables, {len(p.values):,} domain values indexed")
                except Exception as e:
                    st.error(f"Could not connect: {e}")

    with st.expander("Upload files", icon=":material/upload_file:"):
        files = st.file_uploader("CSV, SQLite or DuckDB", type=["csv", "db", "sqlite", "sqlite3", "duckdb"],
                                 accept_multiple_files=True)
        if files and st.button("Add uploaded files", type="primary"):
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

    st.subheader("Voice", anchor=False)
    pause_s = st.slider("Stop listening after a pause of (seconds)", 0.8, 3.0, 1.8, 0.1,
                        help="Raise this if the mic cuts you off before you finish.")
    with st.expander("Mic not working? Record manually", icon=":material/mic_external_on:"):
        manual = st.audio_input("Push to talk", key=f"manual{len(st.session_state.turns)}")

    st.subheader("Conversation", anchor=False)
    if st.session_state.turns and confirm("New conversation", "Clear this conversation and start over?",
                                          "Clear and start over", key="reset"):
        analyst.reset()
        st.session_state.turns = []
        st.rerun()
    elif not st.session_state.turns:
        st.caption("Follow-up questions build on earlier answers until you start a new conversation.")


# ---------------------------------------------------------------- main
n = len(cat.profiles)
badges = [(f"LLM · {analyst.llm.model}", "ok") if not st.session_state.llm_error else ("LLM not configured", "bad"),
          (f"{n} data source{'s' if n != 1 else ''} connected", "ok") if n else ("No data source yet", "warn"),
          ("Local Whisper + Piper voice", "plain")]
st.markdown(hero(badges), unsafe_allow_html=True)
turns_so_far = st.session_state.turns
if cat.profiles:
    n_tables = sum(len(p.tables) for p in cat.profiles.values())
    firsts = [t["timings"]["END_OF_QUESTION_TO_FIRST_AUDIO"] for t in turns_so_far
              if t["timings"].get("END_OF_QUESTION_TO_FIRST_AUDIO")]
    answered = sum(t["answer"].kind == "result" for t in turns_so_far)
    st.markdown(kpi_cards([
        ("Data sources", str(n), ", ".join(cat.profiles)[:40]),
        ("Tables", str(n_tables), "profiled and searchable"),
        ("Questions", str(len(turns_so_far)), f"{answered} answered with data"),
        ("First audio", f"{sum(firsts) / len(firsts):.1f} s" if firsts else "–", "average, end of question → voice"),
    ]), unsafe_allow_html=True)
if st.session_state.llm_error:
    st.error(st.session_state.llm_error, icon=":material/error:")

example, intro = None, st.empty()
if not cat.profiles:
    intro.info("Connect a database or upload a CSV in the sidebar to begin.", icon=":material/arrow_back:")
elif not st.session_state.turns:
    box = intro.container(key="examples")
    box.markdown('<div class="vda-section">Press 🎙️ Ask below and speak, or start with one of these</div>',
                 unsafe_allow_html=True)
    cols = box.columns(len(EXAMPLES))
    for col, (icon, tag, q) in zip(cols, EXAMPLES):
        if col.button(f"{icon} **{tag}**\n\n{q}", key=f"ex_{q}", use_container_width=True):
            example = q


STAGES = [("asr", "Speech to text"), ("vad_end_of_speech_wait", "Waiting for the end of speech"),
          ("correction", "Domain word correction"), ("schema_selection", "Schema selection"),
          ("plan_llm", "LLM plan"), ("sql_and_repair", "Run SQL (with any repair)"),
          ("total_to_result", "Question → result"), ("explain_first_sentence_llm_plus_tts", "First spoken sentence"),
          ("END_OF_QUESTION_TO_FIRST_AUDIO", "End of question → first audio"),
          ("total_spoken_answer", "Whole answer")]


def timings_table(timings: dict):
    names = dict(STAGES)
    order = {k: i for i, (k, _) in enumerate(STAGES)}
    keys = sorted((k for k, v in timings.items() if isinstance(v, float) and k != "total"),
                  key=lambda k: order.get(k, 50))
    st.dataframe([{"Stage": names.get(k, k.replace("_", " ")), "Seconds": round(timings[k], 2)} for k in keys],
                 hide_index=True, use_container_width=True)


def render_chart(spec, df, idx):
    if spec.kind == "metric":
        v = df[spec.y].iloc[0]
        full = f"{v:,.2f}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else str(v)
        st.markdown(kpi_cards([(str(spec.y).replace("_", " "), compact(v), full)]), unsafe_allow_html=True)
        return
    cards = insights(df, spec)
    if cards:
        st.markdown(kpi_cards(cards), unsafe_allow_html=True)
    fig = build_figure(spec, df)
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, theme=None, key=f"chart{idx}",
                        config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def render_turn(turn: dict, idx: int):
    ans = turn["answer"]
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(turn["heard"])
        if ans.correction and ans.correction.changed:
            fixes = ", ".join(f"“{m.heard}” → **{m.value}**" for m in ans.correction.changed)
            st.markdown(f":material/spellcheck: Corrected using database values: {fixes}")
    with st.chat_message("assistant", avatar=":material/graphic_eq:"):
        if ans.kind == "refuse":
            st.error(f"**Refused.** {turn['spoken']}", icon=":material/block:")
        elif ans.kind == "clarify":
            st.info(f"**Question for you:** {turn['spoken']}", icon=":material/help:")
        elif ans.kind == "error":
            st.warning(f"**Couldn't answer.** {turn['spoken']}", icon=":material/error:")
        else:
            st.markdown(turn["spoken"])
        if ans.kind == "result":
            if ans.assumptions:
                st.markdown(f":material/info: *Assumed: {ans.assumptions}*")
            render_chart(ans.chart, ans.df, idx)
            st.dataframe(ans.df, use_container_width=True, hide_index=True)
        first = turn["timings"].get("END_OF_QUESTION_TO_FIRST_AUDIO")
        label = " · ".join(filter(None, [
            f"SQL on {ans.source}" if ans.kind == "result" else "Details",
            f"repaired {len(ans.attempts) - 1}×" if len(ans.attempts) > 1 else "",
            f"first audio after {first:.1f} s" if first else ""]))
        with st.expander(label, icon=":material/code:"):
            if ans.sql:
                st.code(ans.sql, language="sql")
            for a in ans.attempts[:-1]:
                st.markdown(f":red-badge[:material/close: Attempt {a['attempt']} failed] "
                            f"{a.get('error') or str(a.get('rows', 0)) + ' rows'}")
                st.code(a["sql"], language="sql")
            timings_table(turn["timings"])


for i, t in enumerate(st.session_state.turns):
    render_turn(t, i)

typed = st.chat_input("…or type a question")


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
elif typed or example:
    question = typed or example
    log.info("TYPED %r", question)
if question and cat.profiles:
    intro.empty()   # the examples have done their job once a question is asked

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
        play(concat_wavs(clips[1:]), delay_ms=remaining_ms, key="rest")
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

if analyst.pending_clarification:
    st.info("Waiting for your answer to the question above. Just say it.", icon=":material/hearing:")
vad_mic(key="mic", silence_ms=int(pause_s * 1000), autostart_ms=autostart_ms, turn=len(st.session_state.turns))
