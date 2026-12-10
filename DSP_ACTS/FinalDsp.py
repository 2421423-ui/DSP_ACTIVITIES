"""CircuitMind: a local agentic AI assistant for computer engineers.

Run:  streamlit run app.py
Needs LM Studio's local server running with a chat model loaded.
"""
import ast
import datetime as dt
import html
import json
import operator
import re
from collections import Counter
from math import log
from pathlib import Path

import streamlit as st
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from openai import OpenAI
from pypdf import PdfReader

API_BASE = "http://127.0.0.1:1234/v1"
API_KEY = "lm-studio"
MAX_STEPS = 8
WORKSPACE = Path("Generated")
WORKSPACE.mkdir(exist_ok=True)

st.set_page_config(page_title="CircuitMind", page_icon="⚡", layout="wide")

# ---------------------------------------------------------------- THEME
# Solder-mask green board, copper traces, silkscreen white text, LED accents.
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500&display=swap');
:root{--mask:#0A2B20;--deep:#06180F;--panel:#0F3A2B;--line:#1E5C45;--copper:#D99A4E;
--gold:#F2C14E;--silk:#EAF5EE;--muted:#8FB5A2;--led:#3DFF9A;--cyan:#5EE7F0;}
html,body,[class*="css"]{font-family:'IBM Plex Sans',sans-serif;}
[data-testid="stAppViewContainer"]{
  background-color:var(--mask);color:var(--silk);
  background-image:radial-gradient(circle,rgba(217,154,78,.22) 1.2px,transparent 1.6px);
  background-size:26px 26px;}
[data-testid="stHeader"]{background:rgba(6,24,15,.85);border-bottom:1px solid var(--line);}
[data-testid="stSidebar"]{background:var(--deep);border-right:2px solid var(--copper);}
[data-testid="stSidebar"] *{color:var(--silk);}
h1,h2,h3{font-family:'Chakra Petch',sans-serif!important;color:var(--silk)!important;}
.hero{display:flex;gap:18px;align-items:center;padding:14px 18px;margin-bottom:14px;
  background:var(--deep);border:1px solid var(--line);border-left:6px solid var(--copper);border-radius:4px;}
.chip{width:58px;height:58px;position:relative;flex:none;background:#111;border-radius:4px;
  border:1px solid #333;display:flex;align-items:center;justify-content:center;
  font:700 13px 'Chakra Petch';color:var(--gold);
  box-shadow:-5px 0 0 -2px var(--copper),5px 0 0 -2px var(--copper),0 -5px 0 -2px var(--copper),0 5px 0 -2px var(--copper);}
.hero .title{font:700 32px 'Chakra Petch';letter-spacing:.04em;color:var(--silk);line-height:1.1;}
.hero .sub{font:400 13px 'IBM Plex Mono';color:var(--muted);margin-top:4px;}
.led{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;}
.led.on{background:var(--led);box-shadow:0 0 8px var(--led);}
.led.off{background:#d9534f;box-shadow:0 0 8px #d9534f;}
.stButton>button{width:100%;text-align:left;background:var(--panel);color:var(--silk);
  border:1px solid var(--line);border-radius:3px;font:400 13px 'IBM Plex Sans';}
.stButton>button:hover{border-color:var(--copper);color:var(--gold);background:#124634;}
[data-testid="stChatMessage"]{background:var(--panel);border:1px solid var(--line);
  border-radius:4px;padding:14px 18px;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
  border-left:4px solid var(--cyan);background:#0C3226;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]){
  border-left:4px solid var(--copper);}
[data-testid="stBottom"],[data-testid="stBottom"]>div{background:var(--deep)!important;}
[data-testid="stChatInput"]{border:1px solid var(--copper)!important;border-radius:4px!important;}
.log{font:400 12.5px 'IBM Plex Mono';padding:5px 10px;margin:4px 0;border-left:3px solid var(--line);
  background:var(--deep);color:var(--silk);white-space:pre-wrap;word-break:break-word;}
.log.plan{border-color:var(--cyan);} .log.tool{border-color:var(--gold);}
.log.result{border-color:var(--led);color:var(--muted);} .log.error{border-color:#d9534f;}
code,pre{font-family:'IBM Plex Mono',monospace!important;}
[data-testid="stCaptionContainer"]{color:var(--muted)!important;}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- LLM
@st.cache_resource
def get_client():
    return OpenAI(base_url=API_BASE, api_key=API_KEY, timeout=180, max_retries=0)


def list_models():
    try:
        models = get_client().with_options(timeout=3).models.list().data
        return [m.id for m in models if "embed" not in m.id.lower()]
    except Exception:
        return []


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


# ---------------------------------------------------------------- DOCUMENT KNOWLEDGE (PDF)
def load_pdf(file):
    chunks = []
    for page_no, page in enumerate(PdfReader(file).pages, start=1):
        text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        for i in range(0, len(text), 750):  # 900-char windows, 150 overlap
            piece = text[i : i + 900]
            if piece:
                chunks.append({"page": page_no, "text": piece})
    return chunks


def search_chunks(query, k=3):
    chunks = st.session_state.chunks
    if not chunks:
        return []
    words = lambda t: re.findall(r"\w+", t.lower())
    docs = [Counter(words(c["text"])) for c in chunks]
    scores = []
    for q in set(words(query)):
        df = sum(1 for d in docs if q in d)
        if df:
            idf = log(1 + len(docs) / df)
            scores.append((q, idf))
    ranked = sorted(
        range(len(chunks)),
        key=lambda i: -sum(docs[i][q] * idf for q, idf in scores),
    )
    return [chunks[i] for i in ranked[:k] if any(docs[i][q] for q, _ in scores)]


# ---------------------------------------------------------------- AGENT TOOLS
OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / ** % are allowed")


def _path(filename):
    name = Path(str(filename)).name  # always inside Generated/
    if not name:
        raise ValueError("filename is empty")
    return WORKSPACE / name


def _font(style, size, color=None, bold=None):
    style.font.name = "Calibri"
    style.font.size = Pt(size)
    if color is not None:
        style.font.color.rgb = color
    if bold is not None:
        style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(a)) is not None:
            del fonts.attrib[qn(a)]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(a), "Calibri")


def tool_save_word_report(filename, title, content):
    teal, gray = RGBColor(0x0A, 0x4D, 0x3A), RGBColor(0x59, 0x59, 0x59)
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Pt(72)
    _font(doc.styles["Normal"], 11)
    _font(doc.styles["Title"], 26, teal, True)
    for p in doc.styles["Title"].element.get_or_add_pPr().findall(qn("w:pBdr")):
        p.getparent().remove(p)
    for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 12)):
        _font(doc.styles[name], size, teal, True)
    _font(doc.styles["List Bullet"], 11)
    doc.add_heading(title, 0)
    sub = doc.add_paragraph()
    run = sub.add_run(dt.datetime.now().strftime("Prepared on %B %d, %Y"))
    run.italic, run.font.size, run.font.color.rgb = True, Pt(10), gray
    for raw in content.splitlines():
        line = raw.strip().replace("**", "").replace("`", "")
        if not line:
            continue
        if line.startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 3)
            doc.add_heading(line.lstrip("#").strip(), level)
        elif line[:2] in ("- ", "* ", "• "):
            doc.add_paragraph(line[2:].strip(), style="List Bullet")
        else:
            doc.add_paragraph(line)
    foot = sec.footer.paragraphs[0]
    r = foot.add_run(f"{title}  |  CircuitMind")
    r.font.size, r.font.color.rgb = Pt(9), gray
    path = _path(Path(filename).stem + ".docx")
    doc.save(path)
    return f"Saved Word report: {path}"


def run_tool(name, args):
    try:
        if name == "write_file":
            path = _path(args["filename"])
            path.write_text(args["content"], encoding="utf-8")
            return f"Saved {path} ({len(args['content'])} characters)"
        if name == "read_file":
            return _path(args["filename"]).read_text(encoding="utf-8")[:4000]
        if name == "list_files":
            files = sorted(p.name for p in WORKSPACE.iterdir() if p.is_file())
            return ", ".join(files) or "(workspace is empty)"
        if name == "calculator":
            return str(_eval(ast.parse(args["expression"], mode="eval").body))
        if name == "search_document":
            hits = search_chunks(args["query"], 3)
            if not hits:
                return "No document loaded, or nothing relevant found."
            return "\n\n".join(f"[page {h['page']}] {h['text']}" for h in hits)
        if name == "save_word_report":
            return tool_save_word_report(args["filename"], args["title"], args["content"])
        if name == "get_time":
            return dt.datetime.now().strftime("%A, %B %d, %Y %I:%M %p")
        return f"Unknown tool: {name}"
    except Exception as e:  # tool errors go back to the model so it can recover
        return f"Tool error: {e}"


def _tool(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
TOOLS = [
    _tool("write_file", "Save text or source code to a file in the workspace.",
          {"filename": S, "content": S}, ["filename", "content"]),
    _tool("read_file", "Read a text file from the workspace.", {"filename": S}, ["filename"]),
    _tool("list_files", "List the files in the workspace.", {}, []),
    _tool("calculator", "Evaluate a math expression such as (5-2)/0.02.",
          {"expression": S}, ["expression"]),
    _tool("search_document", "Search the PDF the user loaded for relevant passages.",
          {"query": S}, ["query"]),
    _tool("save_word_report", "Create a professionally styled Word (.docx) report. "
          "Use '# ' headings, '- ' bullets, blank lines between paragraphs.",
          {"filename": S, "title": S, "content": S}, ["filename", "title", "content"]),
    _tool("get_time", "Get the current date and time.", {}, []),
]

AGENT_PROMPT = (
    "You are CircuitMind, an autonomous AI agent for computer engineering tasks. "
    "You can act by calling tools: write_file, read_file, list_files, calculator, "
    "search_document, save_word_report, get_time. Rules: use tools to do the work "
    "instead of only describing it; save code with write_file using the exact file "
    "name the user asked for; use calculator for every calculation; if a tool errors, "
    "fix the input and retry. When finished, reply with a short summary of what you "
    "did and the file names you created."
)
PLAN_PROMPT = (
    "You are the planner of an AI agent with these tools: write_file, read_file, "
    "list_files, calculator, search_document, save_word_report, get_time. "
    "Write a numbered plan of at most 5 short steps for the user's task. No code."
)


def run_agent(model, history, task, log):
    client = get_client()
    plan = strip_think(client.chat.completions.create(
        model=model, temperature=0.2, max_tokens=300,
        messages=[{"role": "system", "content": PLAN_PROMPT}, {"role": "user", "content": task}],
    ).choices[0].message.content)
    log("plan", "PLAN\n" + plan)
    messages = [{"role": "system", "content": AGENT_PROMPT + "\n\nPlan:\n" + plan}]
    messages += history + [{"role": "user", "content": task}]
    for step in range(1, MAX_STEPS + 1):
        msg = client.chat.completions.create(
            model=model, messages=messages, tools=TOOLS, temperature=0.2
        ).choices[0].message
        if not msg.tool_calls:
            return strip_think(msg.content) or "Done."
        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": t.id, "type": "function",
                            "function": {"name": t.function.name,
                                         "arguments": t.function.arguments or "{}"}}
                           for t in msg.tool_calls],
        })
        for t in msg.tool_calls:
            try:
                args = json.loads(t.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            shown = {k: (v[:70] + "…" if isinstance(v, str) and len(v) > 70 else v)
                     for k, v in args.items()}
            log("tool", f"STEP {step}: {t.function.name}({json.dumps(shown, ensure_ascii=False)})")
            result = run_tool(t.function.name, args)
            log("result", result[:300])
            messages.append({"role": "tool", "tool_call_id": t.id, "content": result})
    return "Stopped after reaching the step limit. Check the files created so far."


def stream_chat(model, history, question):
    system = "You are CircuitMind, a clear and friendly assistant for computer engineering students."
    hits = search_chunks(question, 4)
    if hits:
        system += "\nUse this document context when relevant and mention page numbers:\n" + \
                  "\n\n".join(f"[page {h['page']}] {h['text']}" for h in hits)
    stream = get_client().chat.completions.create(
        model=model, temperature=0.4, stream=True,
        messages=[{"role": "system", "content": system}] + history
                 + [{"role": "user", "content": question}],
    )
    for ev in stream:
        if ev.choices and ev.choices[0].delta.content:
            yield ev.choices[0].delta.content


# ---------------------------------------------------------------- STATE
st.session_state.setdefault("messages", [])
st.session_state.setdefault("chunks", [])
st.session_state.setdefault("doc_name", None)
st.session_state.setdefault("mode", "AGENT")


def queue(text):
    st.session_state.pending, st.session_state.mode = text, "AGENT"


# ---------------------------------------------------------------- SIDEBAR
models = list_models()
with st.sidebar:
    st.markdown("### Control panel")
    led = "on" if models else "off"
    label = "LM Studio connected" if models else "LM Studio offline"
    st.markdown(f"<span class='led {led}'></span>{label}", unsafe_allow_html=True)
    model = st.selectbox("Model", models) if models else None
    if not models:
        st.caption("Open LM Studio, load a chat model, and start the server on port 1234.")
    st.radio("Mode", ["AGENT", "CHAT"], key="mode",
             help="Agent plans and uses tools to create files. Chat answers directly.")
    st.divider()
    st.markdown("### Knowledge")
    up = st.file_uploader("Load a PDF", type=["pdf"], label_visibility="collapsed")
    if up and up.name != st.session_state.doc_name:
        with st.spinner("Reading the PDF..."):
            st.session_state.chunks = load_pdf(up)
            st.session_state.doc_name = up.name
    if st.session_state.doc_name:
        st.caption(f"{st.session_state.doc_name}: {len(st.session_state.chunks)} sections loaded")
    st.divider()
    st.markdown("### Try the agent")
    st.button("Arduino sensor sketch", on_click=queue, args=(
        "Write an Arduino sketch that reads a potentiometer on A0 every 500 ms using millis(), "
        "and prints JSON like {\"sensor\": \"potentiometer\", \"value\": 123} at 115200 baud. "
        "Save it as sensor_node.ino.",))
    st.button("Python serial logger", on_click=queue, args=(
        "Write a Python script with a SerialHandler class (pyserial, 115200 baud) that parses "
        "JSON lines, prints timestamped logs and exits cleanly on Ctrl+C. "
        "Save it as serial_monitor.py.",))
    st.button("LED resistor calculation", on_click=queue, args=(
        "I power a red LED (2 V forward voltage, 20 mA) from 5 V. Calculate the resistor value "
        "and the power it dissipates, then save a short Word report called led_resistor.",))
    st.button("AI report (Word)", on_click=queue, args=(
        "Explain the difference between generative AI and agentic AI in a short report "
        "and save it as a Word document named ai_comparison.",))
    st.divider()
    n_files = len([p for p in WORKSPACE.iterdir() if p.is_file()])
    st.caption(f"Workspace: {n_files} files in ./{WORKSPACE}")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------- MAIN
st.markdown(
    "<div class='hero'><div class='chip'>CPE</div><div>"
    "<div class='title'>CircuitMind</div>"
    "<div class='sub'>Agentic AI assistant. Plans, writes code, calculates and builds reports, "
    "all on your own computer.</div></div></div>",
    unsafe_allow_html=True,
)


def render_trace(trace):
    for kind, text in trace:
        st.markdown(f"<div class='log {kind}'>{html.escape(text)}</div>", unsafe_allow_html=True)


def render_files(files, key):
    for name in files:
        p = WORKSPACE / name
        if p.exists():
            st.download_button(f"Download {name}", p.read_bytes(), file_name=name, key=f"{key}_{name}")


if not st.session_state.messages:
    st.info("Pick an example in the sidebar, or type a task below. In Agent mode, "
            "CircuitMind plans the work, calls tools, and saves real files you can download.")

for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("trace"):
            with st.expander("Agent log"):
                render_trace(m["trace"])
        render_files(m.get("files", []), f"h{i}")

pending = st.session_state.pop("pending", None)
prompt = st.chat_input("Describe a task or ask a question...") or pending

if prompt:
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages[-8:]]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        if not model:
            reply = "I can't reach LM Studio. Load a chat model and start the server, then try again."
            st.error(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        elif st.session_state.mode == "AGENT":
            trace, before = [], {p.name: p.stat().st_mtime for p in WORKSPACE.iterdir()}
            try:
                with st.status("Agent working...", expanded=True) as status:
                    def log(kind, text):
                        trace.append((kind, text))
                        render_trace([(kind, text)])
                    reply = run_agent(model, history, prompt, log)
                    status.update(label="Task complete", state="complete", expanded=False)
                st.markdown(reply)
                files = [p.name for p in WORKSPACE.iterdir()
                         if before.get(p.name) != p.stat().st_mtime]
                render_files(files, "new")
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "trace": trace, "files": files})
            except Exception as e:
                reply = f"The agent stopped: {e}. Check that the model is loaded and supports tool calling."
                st.error(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            try:
                reply = st.write_stream(stream_chat(model, history, prompt))
                st.session_state.messages.append({"role": "assistant", "content": reply})
            except Exception as e:
                reply = f"Something went wrong: {e}"
                st.error(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
