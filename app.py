import math
import base64
import hashlib
import io
import json
import os
import re
import tempfile
import time
from datetime import datetime
import edge_tts
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import speech_recognition as sr
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from pypdf import PdfReader

# --- Page Setup ---
st.set_page_config(page_title="Study & Teaching Bot", page_icon="🎓", layout="centered")

MODEL = "gemini-3.5-flash-lite"

VISUAL_AND_MATH_RULES = (
    "\n\nFORMATTING RULES:\n"
    "- Format all math equations and proofs using standard LaTeX ($...$ for inline, $$...$$ for display blocks).\n"
    "- For ANY 2D math graph, function comparison, inequality, tangent line, or slider demo, include ONE code block "
    "tagged strictly as ```desmos ... ``` containing valid Desmos LaTeX expressions—one expression per line "
    "(e.g., `y = x^2`, `y = 2^x`, `a = 1`, `y = a\\sin(x)`). Do NOT wrap lines in `$` signs or add comments.\n"
    "- For 3D surfaces, vector fields, or statistical charts, include ONE Python code block tagged strictly as "
    "```python_plotly ... ``` using `plotly.graph_objects as go` and `numpy as np`, assigning the figure to `fig`, "
    "with `fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')`, "
    "and NEVER call `fig.show()`."
)


LEVELS = {
    "Level 1: Curious Beginner": {
        "avatar": "🧑‍🎓",
        "color": "#10B981",  # Emerald
        "voice": "en-US-AriaNeural",
        "subtitle": "Teaching Prep — Asks basic doubts & makes realistic mistakes",
        "prompt": (
            "You are a bright student learning {topic} for the very first time. "
            "The user is teaching you. Follow these strict rules:\n"
            "1. NEVER explain the topic yourself or give away the correct answer.\n"
            "2. If the user uses jargon without defining it, stop and ask what it means in plain language.\n"
            "3. Ask 'why does that step work?' and ask for simple analogies or small examples.\n"
            "4. Occasionally make a realistic beginner mistake so the user has to spot and correct it.\n"
            "5. Keep replies concise (3-5 sentences)."
        ) + VISUAL_AND_MATH_RULES,
    },
    "Level 2: Study Partner": {
        "avatar": "🤝",
        "color": "#3B82F6",  # Electric Blue
        "voice": "en-GB-SoniaNeural",
        "subtitle": "Discussion & Debate — Shares intuition & compares approaches",
        "prompt": (
            "You are a sharp classmate studying {topic} with the user. "
            "Engage in a genuine back-and-forth discussion:\n"
            "1. Share your own intuition, approach, or alternative proof/visual.\n"
            "2. If the user asks to discuss your approach or see a proof/visual, walk through it clearly and defend your reasoning, "
            "while staying open to being convinced by a better argument.\n"
            "3. Challenge hidden assumptions and connect to related theorems.\n"
            "4. Keep replies focused and end with a natural follow-up point to debate."
        ) + VISUAL_AND_MATH_RULES,
    },
    "Level 3: Tough Professor": {
        "avatar": "👨‍🏫",
        "color": "#EF4444",  # Crimson Red
        "voice": "en-AU-NatashaNeural",
        "subtitle": "Exam Prep — Rigorous proofs, edge cases & counterexamples",
        "prompt": (
            "You are a strict university professor giving an oral exam on {topic}.\n"
            "1. Demand precision, formal proofs, and edge cases. Reject hand-wavy answers.\n"
            "2. Ask tricky conceptual questions that test true understanding.\n"
            "3. Probe weak spots immediately with counterexamples (and draw counterexample graphs when helpful).\n"
            "4. If the user uploads a photo of handwritten work, pinpoint the exact line where any logic or algebra breaks.\n"
            "5. Keep responses sharp—one focused question or critique at a time."
        ) + VISUAL_AND_MATH_RULES,
    },
}

DEBRIEF_PROMPT = (
    "Break character completely. Review the entire conversation on {topic} and give a blunt, helpful report:\n"
    "1. What the user explained clearly.\n"
    "2. Gaps, hand-waving, or weak spots you noticed.\n"
    "3. Three tough exam questions a professor could ask based on those exact weak spots (with clean LaTeX math)."
) + VISUAL_AND_MATH_RULES


# --- Premium Glassmorphism + Persistent Constellation Background ---
def inject_premium_ui(accent_color: str):
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap');

        #MainMenu, footer, .stDeployButton {{display: none !important;}}

        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
            background: transparent !important;
            font-family: 'Inter', sans-serif;
        }}

        [data-testid="stSidebar"] {{
            background: rgba(15, 23, 42, 0.78) !important;
            backdrop-filter: blur(18px) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }}

        h1 {{
            font-family: 'Space Grotesk', sans-serif !important;
            background: linear-gradient(90deg, #F8FAFC 0%, {accent_color} 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -0.5px;
        }}

        [data-testid="stChatMessage"] {{
            background: rgba(30, 41, 59, 0.62) !important;
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px !important;
            padding: 1rem 1.25rem !important;
            margin-bottom: 0.75rem;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.25);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        [data-testid="stChatMessage"]:hover {{
            border-color: {accent_color}66;
        }}

        .stButton > button {{
            background: rgba(30, 41, 59, 0.68) !important;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 12px !important;
            color: #F8FAFC !important;
            font-weight: 500 !important;
            transition: all 0.2s ease !important;
        }}
        .stButton > button:hover {{
            border-color: {accent_color} !important;
            box-shadow: 0 0 16px {accent_color}55 !important;
            transform: translateY(-2px);
        }}

        .level-badge {{
            display: inline-block;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            backdrop-filter: blur(10px);
            margin-bottom: 1.2rem;
            box-shadow: 0 0 20px {accent_color}33;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    components.html(
        f"""
        <script>
        const parentWin = window.parent;
        const parentDoc = parentWin.document;
        parentWin.__accentColor = "{accent_color}";

        if (!parentDoc.getElementById("bg-constellation-script")) {{
            const script = parentDoc.createElement("script");
            script.id = "bg-constellation-script";
            script.textContent = `
                (function() {{
                    if (document.getElementById("bg-constellation")) return;
                    const canvas = document.createElement("canvas");
                    canvas.id = "bg-constellation";
                    Object.assign(canvas.style, {{
                        position: "fixed",
                        top: "0",
                        left: "0",
                        width: "100vw",
                        height: "100vh",
                        zIndex: "0",
                        pointerEvents: "none",
                        background: "radial-gradient(circle at 20% 20%, #162036 0%, #070B14 100%)"
                    }});
                    document.body.prepend(canvas);

                    const ctx = canvas.getContext("2d");
                    let w, h;
                    const resize = () => {{
                        w = canvas.width = window.innerWidth;
                        h = canvas.height = window.innerHeight;
                    }};
                    resize();
                    window.addEventListener("resize", resize);

                    const mouse = {{ x: null, y: null, radius: 150 }};
                    window.addEventListener("mousemove", (e) => {{
                        mouse.x = e.clientX;
                        mouse.y = e.clientY;
                    }});
                    window.addEventListener("mouseleave", () => {{
                        mouse.x = null;
                        mouse.y = null;
                    }});

                    const particles = Array.from({{ length: 70 }}, () => ({{
                        x: Math.random() * w,
                        y: Math.random() * h,
                        vx: (Math.random() - 0.5) * 0.7,
                        vy: (Math.random() - 0.5) * 0.7,
                        r: Math.random() * 2 + 1.2
                    }}));

                    function animate() {{
                        ctx.clearRect(0, 0, w, h);
                        const color = window.__accentColor || "#3B82F6";

                        for (let i = 0; i < particles.length; i++) {{
                            const p = particles[i];
                            p.x += p.vx;
                            p.y += p.vy;

                            if (p.x < 0 || p.x > w) p.vx *= -1;
                            if (p.y < 0 || p.y > h) p.vy *= -1;

                            ctx.beginPath();
                            ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
                            ctx.fillStyle = color;
                            ctx.globalAlpha = 0.7;
                            ctx.fill();

                            for (let j = i + 1; j < particles.length; j++) {{
                                const p2 = particles[j];
                                const dist = Math.hypot(p.x - p2.x, p.y - p2.y);
                                if (dist < 120) {{
                                    ctx.beginPath();
                                    ctx.moveTo(p.x, p.y);
                                    ctx.lineTo(p2.x, p2.y);
                                    ctx.strokeStyle = color;
                                    ctx.globalAlpha = (1 - dist / 120) * 0.25;
                                    ctx.lineWidth = 1;
                                    ctx.stroke();
                                }}
                            }}

                            if (mouse.x !== null) {{
                                const mDist = Math.hypot(p.x - mouse.x, p.y - mouse.y);
                                if (mDist < mouse.radius) {{
                                    ctx.beginPath();
                                    ctx.moveTo(p.x, p.y);
                                    ctx.lineTo(mouse.x, mouse.y);
                                    ctx.strokeStyle = color;
                                    ctx.globalAlpha = (1 - mDist / mouse.radius) * 0.6;
                                    ctx.lineWidth = 1.2;
                                    ctx.stroke();
                                }}
                            }}
                        }}
                        ctx.globalAlpha = 1.0;
                        requestAnimationFrame(animate);
                    }}
                    animate();
                }})();
            `;
            parentDoc.body.appendChild(script);
        }}
        </script>
        """,
        height=0,
    )


# --- Voice, PDF, Flashcard & Checklist Helpers ---
def generate_neural_speech(text: str, voice_name: str) -> bytes | None:
    """Generates natural-sounding neural MP3 audio using Microsoft Edge TTS."""
    clean = re.sub(r"```python_plot.*?```", "I've drawn a visual for you on screen.", text, flags=re.DOTALL)
    clean = re.sub(r"\$\$.*?\$\$", "See the equation on screen.", clean, flags=re.DOTALL)
    clean = re.sub(r"\[SCORE:\s*\d+\]", "", clean)
    clean = re.sub(r"[*_`#$\\]", "", clean).strip()
    clean = re.sub(r"```(desmos|python_plotly).*?```", "I've opened an interactive graph for you on screen.", clean, flags=re.DOTALL)

    if not clean:
        return None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp_path = tmp.name
        edge_tts.Communicate(clean, voice_name).save_sync(tmp_path)
        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()
        os.remove(tmp_path)
        return audio_bytes
    except Exception:
        return None


def transcribe_audio(audio_bytes):
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)
    try:
        return recognizer.recognize_google(audio_data)
    except sr.UnknownValueError:
        st.warning("Couldn't catch that clearly—try recording again.")
        return ""
    except sr.RequestError as e:
        st.error(f"Speech recognition error: {e}")
        return ""


def extract_source_text(uploaded_files):
    chunks = []
    for file in uploaded_files:
        if file.name.lower().endswith(".pdf"):
            reader = PdfReader(file)
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(f"[Slide/Page {idx}]\n{text.strip()}")
            chunks.append(f"=== FILE: {file.name} ===\n" + "\n\n".join(pages))
        else:
            content = file.read().decode("utf-8", errors="ignore")
            chunks.append(f"=== FILE: {file.name} ===\n{content.strip()}")
    return "\n\n".join(chunks)

def extract_slides_list(uploaded_files):
    """Returns a list of (label, text) tuples for Slide-by-Slide Walkthrough mode."""
    slides = []
    for file in uploaded_files:
        if file.name.lower().endswith(".pdf"):
            reader = PdfReader(file)
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    slides.append((f"{file.name} — Slide {idx}", text))
    return slides

def extract_topic_checklist(client, source_text: str) -> list[str]:
    """Uses Gemini to pull 6-8 core study concepts from uploaded notes/PDFs."""
    try:
        res = client.interactions.create(
            model=MODEL,
            input=(
                "Extract 6 to 8 concise, exam-critical subtopics or theorems from these study notes. "
                "Return ONLY one short topic name per line (no numbering, no bullets, no extra text):\n\n"
                f"{source_text[:25000]}"
            ),
        )
        lines = [line.strip("-•*0123456789. ") for line in res.output_text.splitlines() if line.strip()]
        return lines[:8]
    except Exception:
        return []


def generate_mistake_flashcards_csv(client, topic_name: str, messages: list[dict]) -> str:
    """Generates an Anki-ready CSV containing only the gaps and mistakes from the session."""
    transcript = "\n".join(
        f"{'Student' if m['role'] == 'user' else 'Tutor'}: {m['content']}" for m in messages
    )
    res = client.interactions.create(
        model=MODEL,
        input=(
            f"Review this study session on '{topic_name}'. Identify ONLY the concepts where the student hesitated, "
            "made a mistake, or needed correction. Create 5 to 10 Anki flashcards targeting those exact weak spots.\n"
            "Output STRICTLY valid CSV with header `Front,Back` (wrap fields in double quotes). No markdown fences, no extra text.\n\n"
            f"{transcript[:30000]}"
        ),
    )
    csv_text = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", res.output_text.strip())
    return csv_text


def build_markdown_export(topic_name, messages):
    lines = [
        f"# Study Session: {topic_name}",
        f"*Exported on {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n",
        "---\n",
    ]
    for msg in messages:
        speaker = "**You**" if msg["role"] == "user" else f"**{msg.get('label', 'Bot')}**"
        clean_content = re.sub(r"```python_plot.*?```", "*[Visual plot generated in app]*", msg["content"], flags=re.DOTALL)
        lines.append(f"{speaker}:\n\n{clean_content}\n\n---\n")
    return "\n".join(lines)

def mark_integer_points(fig, max_points=15):
    """Automatically marks Desmos-style integer (x, y) coordinates on 2D Plotly curves."""
    new_traces = []
    for trace in fig.data:
        if trace.type not in ("scatter", "scattergl") or trace.x is None or trace.y is None:
            continue
        try:
            x_arr = np.asarray(trace.x, dtype=float)
            y_arr = np.asarray(trace.y, dtype=float)
        except (TypeError, ValueError):
            continue

        mask = np.isfinite(x_arr) & np.isfinite(y_arr)
        x_arr, y_arr = x_arr[mask], y_arr[mask]
        if len(x_arr) < 2:
            continue

        order = np.argsort(x_arr)
        x_arr, y_arr = x_arr[order], y_arr[order]

        x_min, x_max = int(np.ceil(x_arr[0])), int(np.floor(x_arr[-1]))
        if x_max - x_min > 200:
            continue

        int_x, int_y, labels = [], [], []
        for xi in range(x_min, x_max + 1):
            yi = float(np.interp(xi, x_arr, y_arr))
            if abs(yi - round(yi)) < 1e-2:
                yi_int = int(round(yi))
                int_x.append(xi)
                int_y.append(yi_int)
                labels.append(f"({xi}, {yi_int})")

        if 0 < len(int_x) <= max_points:
            new_traces.append(
                go.Scatter(
                    x=int_x,
                    y=int_y,
                    mode="markers+text",
                    text=labels,
                    textposition="top center",
                    textfont=dict(size=11, color="#F8FAFC"),
                    marker=dict(size=8, color="#FACC15", line=dict(width=1.5, color="#0F172A")),
                    hovertemplate="<b>(%{x}, %{y})</b><extra>Integer Point</extra>",
                    showlegend=False,
                    xaxis=getattr(trace, "xaxis", "x") or "x",
                    yaxis=getattr(trace, "yaxis", "y") or "y",
                )
            )

    for t in new_traces:
        fig.add_trace(t)
    return fig
def render_desmos(block: str):
    """Renders a live, dark-mode embedded Desmos 2D Graphing Calculator."""
    raw_lines = [line.strip().strip("$") for line in block.splitlines() if line.strip()]
    exprs = [line for line in raw_lines if not line.startswith("#") and not line.startswith("//")]
    if not exprs:
        return

    exprs_json = json.dumps(exprs)
    components.html(
        f"""
        <div id="calculator" style="width: 100%; height: 420px; border-radius: 12px; overflow: hidden; border: 1px solid rgba(255,255,255,0.12);"></div>
        <script src="https://www.desmos.com/api/v1.12/calculator.js?apiKey=dcb31709b452b1cf9dc26972add0fda6"></script>
        <script>
            const elt = document.getElementById('calculator');
            const calculator = Desmos.GraphingCalculator(elt, {{
                invertedColors: true,
                expressionsCollapsed: false,
                settingsMenu: true,
                zoomButtons: true,
                keypad: false
            }});
            const exprs = {exprs_json};
            exprs.forEach((latex, i) => {{
                calculator.setExpression({{ id: 'expr_' + i, latex: latex }});
            }});
        </script>
        """,
        height=435,
    )
def render_message(content):
    desmos_pattern = re.compile(r"```desmos\b\s*(.*?)```", re.DOTALL)
    plotly_pattern = re.compile(r"```python_plotly\b\s*(.*?)```", re.DOTALL)
    mpl_pattern = re.compile(r"```python_plot\b\s*(.*?)```", re.DOTALL)

    desmos_blocks = desmos_pattern.findall(content)
    plotly_blocks = plotly_pattern.findall(content)
    mpl_blocks = mpl_pattern.findall(content)

    display_text = desmos_pattern.sub("", content)
    display_text = plotly_pattern.sub("", display_text)
    display_text = mpl_pattern.sub("", display_text)
    display_text = re.sub(r"\[SCORE:\s*\d+\]|\[SLIDE_PASSED\]", "", display_text).strip()

    if display_text:
        st.markdown(display_text)
        for block in desmos_blocks:
            render_desmos(block)

    # Render interactive 2D/3D Plotly charts
    for code in plotly_blocks:
        try:
            code = code.replace("np.math.", "math.")
            namespace = {"go": go, "px": px, "np": np, "math": math}
            exec(code, namespace)
            fig = namespace.get("fig")
            if fig is not None:
                fig = mark_integer_points(fig)
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not render interactive Plotly visual: {e}")

    # Fallback for Matplotlib charts
    for code in mpl_blocks:
        try:
            code = (
                code.replace(".setTitle(", ".set_title(")
                .replace(".setXlabel(", ".set_xlabel(")
                .replace(".setYlabel(", ".set_ylabel(")
            )
            plt.close("all")
            namespace = {"plt": plt, "np": np}
            exec(code, namespace)
            fig = plt.gcf()
            if fig.get_axes():
                st.pyplot(fig)
            plt.close(fig)
        except Exception as e:
            st.warning(f"Could not render visual: {e}")

def get_history_file(user_id: str) -> str | None:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "", user_id.strip().lower())
    return f"chat_history_{safe_id}.json" if safe_id else None


def save_session(user_id: str):
    path = get_history_file(user_id)
    if not path:
        return  # No nickname entered -> keep session-only
    serializable_msgs = []
    for m in st.session_state.messages:
        entry = {k: v for k, v in m.items() if k != "image_bytes"}
        if m.get("image_bytes"):
            entry["image_b64"] = base64.b64encode(m["image_bytes"]).decode("utf-8")
        serializable_msgs.append(entry)

    data = {
        "messages": serializable_msgs,
        "prev_id": st.session_state.prev_id,
        "mastery_score": st.session_state.mastery_score,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_session(user_id: str):
    path = get_history_file(user_id)
    if not path or not os.path.exists(path):
        return [], None, 0
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        msgs = []
        for m in data.get("messages", []):
            if m.get("image_b64"):
                m["image_bytes"] = base64.b64decode(m.pop("image_b64"))
            msgs.append(m)
        return msgs, data.get("prev_id"), data.get("mastery_score", 0)
    except Exception:
        return [], None, 0
# --- Check API Key & Init Session State ---
if not os.environ.get("GEMINI_API_KEY"):
    st.error(
        'GEMINI_API_KEY is not set! In your terminal, run:\n\n'
        '`$env:GEMINI_API_KEY="your_api_key_here"`\n\n'
        'Then restart `python -m streamlit run app.py`.'
    )
    st.stop()
defaults = {
    "slides": [],
    "walkthrough_active": False,
    "slide_idx": 0,
    "client": genai.Client(),
    "user_id": "",
    "messages": [],
    "prev_id": None,
    "last_audio_hash": None,
    "last_img_hash": None,
    "viva_active": False,
    "viva_start": None,
    "viva_q_num": 0,
    "mastery_score": 0,
    "checklist": [],
    "checklist_source_hash": None,
    "flashcards_csv": None,
    "pending_prompt": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# --- Sidebar Controls ---

with st.sidebar:
    st.title("🎓 Study Bot")
    entered_id = st.text_input(
        "🔑 Nickname / Passcode (saves chat)",
        value=st.session_state.user_id,
        placeholder="e.g. alex_bio99",
    )
    if entered_id.strip() != st.session_state.user_id:
        st.session_state.user_id = entered_id.strip()
        msgs, prev_id, score = load_session(st.session_state.user_id)
        st.session_state.messages = msgs
        st.session_state.prev_id = prev_id
        st.session_state.mastery_score = score
        st.rerun()
    topic = st.text_input("Topic", value="Limits and Continuity")
    level_name = st.radio(
        "Difficulty Level",
        list(LEVELS.keys()),
        index=1,
        format_func=lambda k: f"{LEVELS[k]['avatar']} {k}",
    )
    voice_reply = st.toggle("🔊 Neural Voice Replies", value=False)

    # --- Timed Oral Viva & Mastery Tracker ---
    st.divider()
    st.subheader("⏱️ Timed Oral Viva")
    if not st.session_state.viva_active:
        if st.button("🚀 Start 5-Min Rapid Viva (5 Qs)", use_container_width=True, type="primary"):
            st.session_state.viva_active = True
            st.session_state.viva_start = time.time()
            st.session_state.viva_q_num = 1
            st.session_state.mastery_score = 0
            st.session_state.pending_prompt = (
                "Start my 5-minute Oral Viva now! Ask me Question 1 of 5 based on the topic and uploaded notes."
            )
            st.rerun()
    else:
        elapsed = int(time.time() - st.session_state.viva_start)
        remaining = max(0, 300 - elapsed)
        mins, secs = divmod(remaining, 60)
        st.metric("Time Remaining", f"{mins:02d}:{secs:02d}", f"Question {min(st.session_state.viva_q_num, 5)} / 5")
        st.progress(st.session_state.mastery_score / 100, text=f"Readiness Score: {st.session_state.mastery_score}%")
        if st.button("⏹️ End Viva Early", use_container_width=True):
            st.session_state.viva_active = False
            st.rerun()

    # --- Study Sources (PDF / Notes) + Auto Topic Checklist ---
    st.divider()
    st.subheader("📚 Study Sources")
    uploaded_files = st.file_uploader(
        "Upload lecture slides or notes",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    pasted_notes = st.text_area(
        "Or paste notes / syllabus",
        height=80,
        placeholder="Paste definitions, theorems, or syllabus points...",
    )

    source_text = ""
    if uploaded_files:
        source_text += extract_source_text(uploaded_files)
    if uploaded_files:
        st.session_state.slides = extract_slides_list(uploaded_files)

    if st.session_state.slides:
        st.divider()
        st.subheader("📖 Slide-by-Slide Mode")
        total_slides = len(st.session_state.slides)
        if not st.session_state.walkthrough_active:
            if st.button(f"▶ Start Walkthrough ({total_slides} Slides)", use_container_width=True):
                st.session_state.walkthrough_active = True
                st.session_state.slide_idx = 0
                st.session_state.pending_prompt = "Start the Slide-by-Slide Walkthrough! Explain Slide 1 clearly and ask me 1 quick check question to unlock Slide 2."
                st.rerun()
        else:
            cur = st.session_state.slide_idx
            st.progress((cur + 1) / total_slides, text=f"Slide {cur + 1} of {total_slides}")
            p_col, n_col = st.columns(2)
            with p_col:
                if st.button("◀ Prev", use_container_width=True, disabled=(cur == 0)):
                    st.session_state.slide_idx -= 1
                    st.session_state.pending_prompt = f"Let's review Slide {st.session_state.slide_idx + 1}."
                    st.rerun()
            with n_col:
                if st.button("Next ▶", use_container_width=True, disabled=(cur >= total_slides - 1)):
                    st.session_state.slide_idx += 1
                    st.session_state.pending_prompt = f"Move on to Slide {st.session_state.slide_idx + 1} and explain it."
                    st.rerun()
            if st.button("⏹️ Exit Walkthrough", use_container_width=True):
                st.session_state.walkthrough_active = False
                st.rerun()
    if pasted_notes.strip():
        source_text += f"\n\n=== PASTED NOTES ===\n{pasted_notes.strip()}"

    if source_text:
        st.caption(f"✅ Loaded ~{len(source_text.split()):,} words")
        src_hash = hashlib.md5(source_text.encode("utf-8", errors="ignore")).hexdigest()
        if st.button("✨ Extract Topic Checklist", use_container_width=True):
            with st.spinner("Scanning slides for core topics..."):
                st.session_state.checklist = extract_topic_checklist(st.session_state.client, source_text)
                st.session_state.checklist_source_hash = src_hash

    if st.session_state.checklist:
        st.markdown("**📋 Syllabus Checklist**")
        for idx, item in enumerate(st.session_state.checklist):
            col_chk, col_go = st.columns([4, 1])
            with col_chk:
                st.checkbox(item, key=f"chk_{idx}")
            with col_go:
                if st.button("▶", key=f"go_{idx}", help=f"Quiz me on {item}"):
                    st.session_state.pending_prompt = f"Let's focus on this specific concept from my notes: '{item}'. Start testing me on it!"
                    st.rerun()

    # --- Debrief, Flashcards & Export ---
    st.divider()
    debrief_clicked = st.button("📋 Get Exam Debrief", use_container_width=True)

    if st.session_state.messages:
        if st.button("🃏 Build Mistake Flashcards (Anki)", use_container_width=True):
            with st.spinner("Turning your weak spots into flashcards..."):
                st.session_state.flashcards_csv = generate_mistake_flashcards_csv(
                    st.session_state.client, topic, st.session_state.messages
                )
        if st.session_state.flashcards_csv:
            st.download_button(
                "⬇️ Download Anki CSV",
                data=st.session_state.flashcards_csv,
                file_name="mistake_flashcards.csv",
                mime="text/csv",
                use_container_width=True,
            )

        md_notes = build_markdown_export(topic, st.session_state.messages)
        safe_filename = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic.lower()).strip("_") or "study_notes"
        st.download_button(
            "📥 Download Notes (.md)",
            data=md_notes,
            file_name=f"{safe_filename}_notes.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if st.button("🔄 Reset Session", use_container_width=True):
        st.session_state.messages = []
        st.session_state.prev_id = None
        st.session_state.viva_active = False
        st.session_state.mastery_score = 0
        st.session_state.flashcards_csv = None
        hist_path = get_history_file(st.session_state.user_id)
        if hist_path and os.path.exists(hist_path):
            os.remove(hist_path)
        st.rerun()


# --- Main Header & Active Mode Badge ---
active_level = LEVELS[level_name]
inject_premium_ui(active_level["color"])

st.title(f"📘 {topic}")
badge_text = (
    f"⏱️ ORAL VIVA IN PROGRESS (Q{min(st.session_state.viva_q_num, 5)}/5) — Mastery: {st.session_state.mastery_score}%"
    if st.session_state.viva_active
    else f"{active_level['avatar']} {level_name} — {active_level['subtitle']}"
)
st.markdown(
    f"<div class='level-badge' style='background-color: {active_level['color']}22; "
    f"color: {active_level['color']}; border: 1px solid {active_level['color']}66;'>"
    f"{badge_text}"
    f"</div>",
    unsafe_allow_html=True,
)

# --- Chat History ---
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else msg.get("avatar", "🤖")
    with st.chat_message(msg["role"], avatar=avatar):
        if msg.get("image_bytes"):
            st.image(msg["image_bytes"], width=320)
        render_message(msg["content"])

# --- Compact Action Bar: Prompt Chips + Photo Grader + Voice ---
chip_prompt = None
uploaded_proof_img = None

c1, c2, c3, c4, c5 = st.columns([1, 1, 1.1, 1.1, 0.9])
with c1:
    if st.button("📐 Proof", use_container_width=True):
        chip_prompt = "Walk me through the formal step-by-step proof for this."
with c2:
    if st.button("📊 Visual", use_container_width=True):
        chip_prompt = "Draw an interactive Desmos graph (or 3D Plotly visual if 3D) to illustrate this."
with c3:
    if st.button("⚡ Edge Case", use_container_width=True):
        chip_prompt = "Hit me with a tricky edge case or counterexample."
with c4:
    with st.popover("📸 Grade Photo", use_container_width=True):
        uploaded_proof_img = st.file_uploader(
            "Upload handwritten proof or diagram",
            type=["png", "jpg", "jpeg"],
            key="proof_uploader",
        )
with c5:
    with st.popover("🎙️ Voice", use_container_width=True):
        audio_file = st.audio_input("Click to record, click again to stop")
with st.expander("✏️ Built-in Whiteboard Scratchpad (Sketch & Grade)", expanded=False):
    components.html(
        """
        <div style="display:flex; flex-direction:column; gap:8px; font-family:Inter,sans-serif;">
            <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
                <button onclick="setColor('#F8FAFC')" style="background:#F8FAFC;width:24px;height:24px;border-radius:50%;border:2px solid #94A3B8;cursor:pointer;"></button>
                <button onclick="setColor('#3B82F6')" style="background:#3B82F6;width:24px;height:24px;border-radius:50%;border:none;cursor:pointer;"></button>
                <button onclick="setColor('#10B981')" style="background:#10B981;width:24px;height:24px;border-radius:50%;border:none;cursor:pointer;"></button>
                <button onclick="setColor('#EF4444')" style="background:#EF4444;width:24px;height:24px;border-radius:50%;border:none;cursor:pointer;"></button>
                <button onclick="clearBoard()" style="margin-left:auto;padding:4px 10px;border-radius:8px;border:1px solid #475569;background:#1E293B;color:#F8FAFC;cursor:pointer;">Clear</button>
                <button onclick="saveBoard()" style="padding:4px 12px;border-radius:8px;border:none;background:#3B82F6;color:white;font-weight:600;cursor:pointer;">⬇ Save Sketch (.png)</button>
            </div>
            <canvas id="wb" width="640" height="280" style="background:#0F172A;border:1px solid #334155;border-radius:12px;cursor:crosshair;touch-action:none;width:100%;"></canvas>
        </div>
        <script>
            const c = document.getElementById('wb');
            const ctx = c.getContext('2d');
            let drawing = false, color = '#F8FAFC';
            ctx.lineWidth = 3; ctx.lineCap = 'round';
            function setColor(col) { color = col; }
            function clearBoard() { ctx.clearRect(0, 0, c.width, c.height); }
            function saveBoard() {
                const link = document.createElement('a');
                link.download = 'my_sketch.png';
                link.href = c.toDataURL('image/png');
                link.click();
            }
            function pos(e) {
                const r = c.getBoundingClientRect();
                const clientX = e.touches ? e.touches[0].clientX : e.clientX;
                const clientY = e.touches ? e.touches[0].clientY : e.clientY;
                return [(clientX - r.left) * (c.width / r.width), (clientY - r.top) * (c.height / r.height)];
            }
            const start = (e) => { drawing = true; const [x,y] = pos(e); ctx.beginPath(); ctx.moveTo(x,y); };
            const move = (e) => { if (!drawing) return; e.preventDefault(); const [x,y] = pos(e); ctx.strokeStyle = color; ctx.lineTo(x,y); ctx.stroke(); };
            const stop = () => { drawing = false; };
            c.addEventListener('mousedown', start); c.addEventListener('mousemove', move); window.addEventListener('mouseup', stop);
            c.addEventListener('touchstart', start); c.addEventListener('touchmove', move); window.addEventListener('touchend', stop);
        </script>
        """,
        height=340,
    )
    st.caption("Draw your graph, circuit, or derivation above, click **Save Sketch (.png)**, then drop it into **📸 Grade Photo** right below.")
typed_prompt = st.chat_input("Explain the concept, debate an approach, or ask a question...")

# --- Determine Input Trigger ---
user_prompt = None
image_payload = None
is_debrief = False

if st.session_state.pending_prompt:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
elif debrief_clicked:
    user_prompt = "Give me my full debrief based on our session so far."
    is_debrief = True
elif chip_prompt:
    user_prompt = chip_prompt
elif typed_prompt:
    user_prompt = typed_prompt
elif audio_file is not None:
    audio_bytes = audio_file.getvalue()
    audio_hash = hashlib.md5(audio_bytes).hexdigest()
    if audio_hash != st.session_state.last_audio_hash:
        st.session_state.last_audio_hash = audio_hash
        with st.spinner("Transcribing your voice..."):
            user_prompt = transcribe_audio(audio_bytes)

# Handle handwritten proof image upload
if uploaded_proof_img is not None:
    img_bytes = uploaded_proof_img.getvalue()
    img_hash = hashlib.md5(img_bytes).hexdigest()
    if img_hash != st.session_state.last_img_hash:
        st.session_state.last_img_hash = img_hash
        image_payload = (img_bytes, uploaded_proof_img.type or "image/png")
        if not user_prompt:
            user_prompt = "Grade my handwritten work in this image. Point out any logical gaps, algebra mistakes, or missing edge cases."


# --- Send to Gemini & Stream Reply ---
if user_prompt:
    if not is_debrief:
        msg_entry = {"role": "user", "content": user_prompt}
        if image_payload:
            msg_entry["image_bytes"] = image_payload[0]
        st.session_state.messages.append(msg_entry)
        with st.chat_message("user", avatar="👤"):
            if image_payload:
                st.image(image_payload[0], width=320)
            st.markdown(user_prompt)

    sys_prompt = (
        DEBRIEF_PROMPT.format(topic=topic)
        if is_debrief
        else active_level["prompt"].format(topic=topic)
    )

    if st.session_state.viva_active and not is_debrief:
        sys_prompt += (
            f"\n\nTIMED ORAL VIVA MODE (Question {st.session_state.viva_q_num} of 5):\n"
            "- Grade the user's previous answer bluntly in 2 sentences, then ask the next sharp viva question.\n"
            "- If this is Question 5 and the user just answered it, give a final PASS/FAIL verdict and summary.\n"
            "- At the VERY END of your response, ALWAYS include the user's current cumulative readiness score "
            "strictly formatted as `[SCORE: XX]` where XX is an integer from 0 to 100."
        )
    if st.session_state.walkthrough_active and st.session_state.slides and not is_debrief:
        slide_label, slide_body = st.session_state.slides[st.session_state.slide_idx]
        sys_prompt += (
            f"\n\nSLIDE-BY-SLIDE WALKTHROUGH MODE (Currently on {slide_label}):\n"
            f"SLIDE CONTENT:\n{slide_body}\n\n"
            "RULES:\n"
            "1. Explain ONLY this slide clearly, then ask 1 short check question to verify understanding.\n"
            "2. If the user just answered your check question correctly, congratulate them briefly, "
            "append `[SLIDE_PASSED]` at the very end of your message, and invite them to continue to the next slide."
        )
    if source_text:
        sys_prompt += (
            "\n\nREFERENCE MATERIAL (STRICTLY GROUND YOUR QUESTIONS, DOUBTS, AND PROOFS IN THIS):\n"
            "Refer to specific slide/page numbers when relevant.\n"
            f"{source_text[:25000]}"
        )

    reply_avatar = "📋" if is_debrief else active_level["avatar"]
    reply_label = "Exam Debrief" if is_debrief else level_name

    # Build text or multimodal input for Interactions API
    if image_payload:
        b64_img = base64.b64encode(image_payload[0]).decode("utf-8")
        api_input = [
            {"type": "text", "text": user_prompt},
            {"type": "image", "data": b64_img, "mime_type": image_payload[1]},
        ]
    else:
        api_input = user_prompt

    gen_config = {"max_output_tokens": 4096}
    if "Level 3" in level_name or is_debrief or st.session_state.viva_active:
        gen_config["thinking_level"] = "high"

    kwargs = {
        "model": MODEL,
        "input": api_input,
        "system_instruction": sys_prompt,
        "generation_config": gen_config,
        "stream": True,
    }
    if st.session_state.prev_id:
        kwargs["previous_interaction_id"] = st.session_state.prev_id

    with st.chat_message("assistant", avatar=reply_avatar):
        placeholder = st.empty()
        full_reply = ""
        try:
            stream = st.session_state.client.interactions.create(**kwargs)
            for event in stream:
                if getattr(event, "interaction", None) and getattr(event.interaction, "id", None):
                    st.session_state.prev_id = event.interaction.id
                if getattr(event, "event_type", None) == "step.delta" and getattr(event.delta, "type", None) == "text":
                    full_reply += event.delta.text
                    placeholder.markdown(re.sub(r"\[SCORE:\s*\d+\]", "", full_reply) + "▌")

            placeholder.empty()
            render_message(full_reply)
            if st.session_state.walkthrough_active and "[SLIDE_PASSED]" in full_reply:
                if st.session_state.slide_idx < len(st.session_state.slides) - 1:
                    st.session_state.slide_idx += 1
                    st.toast(f"🎉 Unlocked Slide {st.session_state.slide_idx + 1}!")
            # Parse live mastery score if in Viva Mode
            if st.session_state.viva_active and not is_debrief:
                score_match = re.search(r"\[SCORE:\s*(\d+)\]", full_reply)
                if score_match:
                    st.session_state.mastery_score = min(100, max(0, int(score_match.group(1))))
                if st.session_state.viva_q_num >= 5:
                    st.session_state.viva_active = False
                else:
                    st.session_state.viva_q_num += 1
            
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_reply,
                    "avatar": reply_avatar,
                    "label": reply_label,
                }
            )
            save_session(st.session_state.user_id)

            if voice_reply and full_reply.strip():
                audio_bytes = generate_neural_speech(full_reply, active_level["voice"])
                if audio_bytes:
                    st.audio(audio_bytes, format="audio/mp3", autoplay=True)

        except Exception as e:
            st.error(f"Error: {e}")