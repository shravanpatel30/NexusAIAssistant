"""Nexus — a local AI assistant for Windows.

How a message flows:
    front end (text REPL / voice / chat window)
      -> utility commands (exit, reset, voice on/off, clear fired)
      -> dispatch(): images -> calculator -> calculus -> instant "open <app>"
         -> one model call with tools: it answers (streamed) or picks tools
            (the older LLM router is used in thinking mode / with a PDF attached)
      -> a Reply that each front end displays its own way

Run:
    python assistant.py           text mode
    python assistant.py --voice   push-to-talk in the terminal
    python assistant.py --tray    tray icon + chat window (normal use)
"""
import atexit
import base64
import ctypes
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus

import dateparser
import keyboard
from dateutil.relativedelta import relativedelta
import psutil
import requests
from PySide6.QtWidgets import QApplication
from simpleeval import simple_eval

import chat_window
import db
import models
import pdf_handler
import pdf_rag
import reminders
import symbolic_math
import system_info
import tray as tray_module
import voice
import wakeword
from app_info import APP_NAME, WAKE_PHRASE

if sys.platform == "win32":
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"{APP_NAME}.LocalAssistant.1.0")


# ============================================================================
# Configuration
# ============================================================================
BASE_DIR = Path(__file__).parent
APPS_FILE = BASE_DIR / "apps.json"
MANUAL_APPS_FILE = BASE_DIR / "manual_apps.json"
LATEX_PREFS_FILE = BASE_DIR / "latex_preferences.md"
LOCKFILE = os.path.join(tempfile.gettempdir(), f"{APP_NAME.lower()}_assistant.lock")

# Which models to use is chosen in the chat window (see models.py / settings.json)
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"   # 127.0.0.1, not localhost: on Windows, localhost tries IPv6 first and adds ~2 s per call

VOICE_HOTKEY = "f9"     # press and hold to talk
VOICE_OUTPUT = False    # speak replies out loud
THINKING = False        # thinking mode: reason before answering (chat + PDF Q&A only)

MAX_HISTORY_TURNS = 10  # chat turns the model remembers

ASSISTANT_IDENTITY = f"""You are {APP_NAME}, a local AI assistant running privately on the user's PC.
Your features include: chat and Q&A, searching the web (Google, Maps, YouTube, Wikipedia,
etc.), opening apps and websites, setting one-off and recurring reminders, reading PDFs and
answering questions about them, converting text to LaTeX, exact symbolic calculus (integrate,
differentiate), quick arithmetic, system info queries (CPU, RAM, disk, battery, uptime),
and understanding images the user pastes or drops into the chat (equations, plots, circuits, handwriting).
The user can talk to you by saying "{WAKE_PHRASE}" or holding F9.
When users ask what you can do, describe these specific capabilities."""

# Set in tray_mode() so code running in background threads can post to the window
_window_bridge = None

# In tray mode, all output goes to a daily log file
if "--tray" in sys.argv:
    log_dir = BASE_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"log_{datetime.now().strftime('%m%d%Y')}.txt"
    sys.stdout = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stderr = sys.stdout
    print(f"\n--- Assistant started at {datetime.now()} ---")


# ============================================================================
# Single-instance lock (tray mode)
# ============================================================================
def _pid_is_running(pid):
    """True if pid is a live Python process, i.e. probably another copy of the assistant.

    Checking the name matters: Windows reuses PIDs, so after the assistant exits
    uncleanly its old PID can belong to an unrelated program."""
    try:
        name = psutil.Process(pid).name().lower()
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False
    return "python" in name


def release_lock():
    try:
        if os.path.exists(LOCKFILE):
            with open(LOCKFILE) as f:
                if f.read().strip() == str(os.getpid()):
                    os.unlink(LOCKFILE)
    except Exception:
        pass


def acquire_lock():
    if os.path.exists(LOCKFILE):
        try:
            with open(LOCKFILE) as f:
                pid = int(f.read().strip())
        except (OSError, ValueError):
            pid = -1
        if _pid_is_running(pid):
            print(f"Already running (PID {pid}). Exiting.")
            sys.exit(0)
        # otherwise it's a stale lock — overwrite it
    with open(LOCKFILE, "w") as f:
        f.write(str(os.getpid()))
    atexit.register(release_lock)


# ============================================================================
# Apps and websites
# ============================================================================
def load_apps():
    """apps.json (made by discover_apps.py) plus manual_apps.json, whose entries
    win and which discover_apps.py never touches. In manual_apps.json an entry
    can also just be another name for an app:
        "dell peripheral manager": "dell peripheral core"
    """
    apps = {}
    if APPS_FILE.exists():
        with open(APPS_FILE, encoding="utf-8") as f:
            apps = json.load(f)
    manual = {}
    if MANUAL_APPS_FILE.exists():
        try:
            with open(MANUAL_APPS_FILE, encoding="utf-8") as f:
                manual = json.load(f)
        except ValueError as e:                 # a typo there shouldn't lose every app
            print(f"[APPS] manual_apps.json isn't valid JSON, so it's skipped: {e}", flush=True)
    for name, info in manual.items():
        if isinstance(info, dict):
            apps[name.lower()] = info
    for name, target in manual.items():         # names for other apps
        if isinstance(target, str):
            if target.lower() in apps:
                apps[name.lower()] = apps[target.lower()]
            else:
                print(f"(manual_apps.json: '{name}' is a name for '{target}', "
                      f"which isn't in the app list)", flush=True)
    return apps


APPS = {}
APP_NAMES = []
_apps_stamp = None


def refresh_apps():
    """Load the app lists, and load them again whenever apps.json or
    manual_apps.json changes (e.g. after discover_apps.py), without a restart."""
    global _apps_stamp
    stamp = tuple(f.stat().st_mtime if f.exists() else None for f in (APPS_FILE, MANUAL_APPS_FILE))
    if stamp == _apps_stamp:
        return
    try:
        new = load_apps()
    except Exception as e:                      # e.g. caught halfway through being written
        print(f"(couldn't read the app list: {e})", flush=True)
        return
    if _apps_stamp is not None:
        print(f"[APPS] app list changed: {len(new)} apps", flush=True)
    _apps_stamp = stamp
    APPS.clear()
    APPS.update(new)
    APP_NAMES[:] = sorted(APPS)


refresh_apps()


def _launch_exe(path, args=None):
    subprocess.Popen(
        [path, *(args or [])],
        cwd=os.path.dirname(path),
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
    )


def _launch_store(appid):
    subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{appid}"])


def _launch_elevated(path, args=None):
    arg_str = f' -ArgumentList "{" ".join(args)}"' if args else ""
    subprocess.Popen(
        ["powershell", "-Command", f'Start-Process -FilePath "{path}" -Verb RunAs{arg_str}']
    )


def open_app(name, url_arg=None):
    """Launch an app from apps.json. Returns (ok, message)."""
    info = APPS.get(name)
    if not info:
        return False, unknown_app(name)
    try:
        args = list(info.get("args", []))
        if url_arg:
            args.append(url_arg)
        note = ""
        if info["type"] == "exe":
            if info.get("elevated"):
                _launch_elevated(info["path"], args)
            else:
                _launch_exe(info["path"], args)
        else:
            _launch_store(info["appid"])
            if url_arg:
                note = f" ({name} is a Store app, so the link wasn't passed.)"
        return True, f"Opening {name}.{note}"
    except Exception as e:
        return False, f"Failed to open {name}: {e}"


def open_url(browser, url):
    """Open a URL in a named browser, or the system default. Returns (ok, message)."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if browser:
        ok, msg = open_app(browser, url_arg=url)
        return ok, (f"Opening {url} in {browser}." if ok else msg)
    webbrowser.open(url)
    return True, f"Opening {url} in default browser."


def unknown_app(name):
    """ "I don't know an app called ..." plus the closest installed name, if any."""
    import difflib
    near = difflib.get_close_matches(name, APP_NAMES, n=1, cutoff=0.6)
    return f"I don't know an app called '{name}'." + (f" Did you mean {near[0]}?" if near else "")


def close_app(name):
    """Close an app by killing its exe. Returns (ok, message)."""
    info = APPS.get(name)
    if not info:
        return False, unknown_app(name)
    if info["type"] != "exe":
        return False, f"Can't auto-close '{name}'."
    exe = os.path.basename(info["path"])
    if exe.lower() == "explorer.exe":           # it's also the taskbar and desktop
        return False, f"I won't close {name}: that would also close the taskbar and desktop."
    subprocess.run(["taskkill", "/F", "/IM", exe], capture_output=True)
    return True, f"Closed {name}."


def _clean_browser(raw):
    """The router sometimes sends "null"/"none" as a string — treat as no browser."""
    if not raw or str(raw).strip().lower() in ("null", "none"):
        return None
    return str(raw).strip().lower()


_BROWSER_WORDS = ("chrome", "firefox", "edge", "brave", "opera", "vivaldi")


def browser_asked(raw, user_text):
    """The browser to open a website in, or None for your default browser.
    The model sometimes fills one in that you never mentioned ("chrome" for a
    google search, or even "google"), so it's only used if your message
    names that browser."""
    browser = _clean_browser(raw)
    if not browser:
        return None
    words = re.findall(r"[a-z]+", (user_text or "").lower())
    if any(w in browser and w in words for w in _BROWSER_WORDS):
        return browser
    print(f"(ignoring browser {browser!r}: the message doesn't name it)", flush=True)
    return None


# ============================================================================
# Router: the LLM classifies each message into an intent
# ============================================================================
ROUTER_SYSTEM_PROMPT = """ You are an intent classifier for a desktop assistant. \
Given a user message, respond with a SINGLE JSON object and nothing else.

The intent field MUST be exactly one of these values — no other values are allowed:
- "open_app"        — launch an installed application
- "open_url"        — open a website (optionally in a specific browser)
- "close_app"       — quit an application
- "add_reminder"    — schedule a one-off reminder ("remind me to ___ at ___")
- "add_recurring"   — schedule a recurring event (birthday, anniversary, daily/weekly/monthly)
- "list_reminders"  — show all upcoming reminders/events
- "cancel_reminder" — cancel a reminder by id
- "chat"            — anything else
- "attach_pdf"      — load a PDF for the assistant to discuss ("read this PDF", "load paper.pdf")
- "detach_pdf"      — unload the currently attached PDF ("detach", "forget the pdf", "unload")
- "to_latex"        — convert pasted text/equations to LaTeX ("convert to latex: ...", "latex this equation")
- "system_info"     — questions about this computer's status (CPU, RAM, disk, GPU, battery, uptime, IP)
- "web_search"      — search a service like Google, Maps, YouTube, Wikipedia for something

JSON shapes by intent:
- {"intent": "open_app", "app": "<name>"}
- {"intent": "open_url", "browser": "<name or null>", "url": "<url>"}
- {"intent": "close_app", "app": "<name>"}
- {"intent": "add_reminder", "text": "<what to remind about, without the time>", "when": "<the time phrase from the user's message>"}
- {"intent": "add_recurring", "text": "<event description, without the time>", "when": "<the date/time phrase>", "kind": "yearly|monthly|weekly|daily"}
- {"intent": "list_reminders"}
- {"intent": "cancel_reminder", "ids": [<integer>, ...]}
- {"intent": "chat"}
- {"intent": "attach_pdf", "path": "<file path from the user's message>"}
- {"intent": "detach_pdf"}
- {"intent": "to_latex", "text": "<the text/equation to convert>", "mode": "display|inline"}
- {"intent": "system_info"}
- {"intent": "web_search", "service": "<google|maps|youtube|wikipedia|amazon|github|stackoverflow|images>", "query": "<the search query>", "browser": "<browser name or null>"}

Installed apps:
%APP_LIST%

Rules:
- For open/close intents, pick the closest matching app from the list above.
- For browser field, use the lowercase short name from the installed apps list ("chrome", "firefox", "edge"). If no specific browser is mentioned, use JSON null (without quotes), NOT the string "null". Example: {"intent": "open_url", "browser": null, "url": "youtube.com"}
- "remind me to X at/on/in Y" -> add_reminder with text=X and when=Y.
- "my anniversary is October 12" or "Sarah's birthday is March 4" -> add_recurring with kind=yearly.
- "every monday at 9am, X" -> add_recurring with kind=weekly.
- For add_reminder and add_recurring, separate the action from the time:
  - "text" gets only what to remind about (no time)
  - "when" gets only the time phrase, copied from the user's message
  - Example: "remind me to call mom tomorrow at 5pm" -> {"intent": "add_reminder", "text": "call mom", "when": "tomorrow at 5pm"}
- Copy time phrases from the user's message faithfully. If they wrote "in 30 secs", put "in 30 secs" — not "30 minutes" or "in half a minute", but normalize common decimal-time notations: "9.20 pm" -> "9:20 pm", "5.30" -> "5:30", "9 27 pm" -> "9:27 pm". Use colons, NOT any other delimiter between hours and minutes.
- "what reminders do I have", "show my reminders", "list events" -> list_reminders.
- "cancel reminder 3", "delete reminder 5" -> cancel_reminder with the number as id.
- "cancel reminder 3" -> {"intent": "cancel_reminder", "ids": [3]}
- "delete reminders 4, 5, 6" -> {"intent": "cancel_reminder", "ids": [4, 5, 6]} or "delete reminders 4, 5 and 6" -> {"intent": "cancel_reminder", "ids": [4, 5, 6]}
- "cancel all reminders" -> {"intent": "cancel_reminder", "ids": "all"}
- For "chat" intent, the JSON is EXACTLY {"intent": "chat"} — no other fields. Do NOT include "response", "message", "answer", or any other fields. Output only the four characters of valid JSON: { " : } and the literal text "intent" and "chat". Stop after the closing brace.
- Respond with ONLY the JSON. No markdown, no code fences, no commentary.
- "read /path/to/file.pdf", "load this PDF: ...", "open paper.pdf" -> attach_pdf with the path.
- "detach", "unload pdf", "forget the pdf", "close pdf" -> detach_pdf.
- For attach_pdf, copy the path EXACTLY as the user wrote it, even if it contains spaces or unusual characters.
- attach_pdf is ONLY for when the user provides an actual file path with a .pdf extension. Examples that trigger attach_pdf:
  - "read C:/Users/me/paper.pdf"
  - "load /home/me/thesis.pdf"
  - "open ~/Downloads/article.pdf"
- Do NOT use attach_pdf for these — they are chat:
  - "summarize this paper" (no path given)
  - "what does the paper say about X" (no path given)
  - "tell me about this document" (no path given)
- If there's already an attached PDF, questions about it without an explicit path are "chat" intent, NOT attach_pdf.
- For attach_pdf, the path field MUST contain a string ending in .pdf. If no .pdf path is in the message, do not use attach_pdf.
- "convert to latex: <equation>", "latex this: <text>", "turn this into latex: <text>" -> to_latex with the text after the colon.
- mode is "inline" if the user says "inline", otherwise "display".
- Example: "convert to latex: x squared plus y squared" -> {"intent": "to_latex", "text": "x squared plus y squared", "mode": "display"}
- "how much disk space do I have", "what's my RAM usage", "cpu usage", "battery level", "how long has my PC been on", "what's my IP", "am I running low on memory" -> system_info.
- "open the map of <X>", "show me <X> on maps", "find <X> on google maps" -> web_search with service="maps".
- "search youtube for <X>", "find <X> on youtube" -> web_search with service="youtube".
- "look up <X> on wikipedia", "wikipedia <X>" -> web_search with service="wikipedia".
- "google <X>", "search for <X>", "search google for <X>" -> web_search with service="google".
- "find <X> on amazon" -> web_search with service="amazon".
- "search github for <X>" -> web_search with service="github".
- "find images of <X>", "google images of <X>" -> web_search with service="images".
- The browser field is ONLY for when the user explicitly names a browser ("in chrome", "on firefox", "using edge"). If the user does not name a specific browser, set browser to null. Do NOT default to "chrome" or any other browser. The user's system default browser will be used when browser is null.
- Always include the browser field in the JSON, even when null. Example: {"intent": "web_search", "service": "maps", "query": "...", "browser": null}
- For the query field, strip the search-command words and keep only the subject. Example: "open the map of chicago illinois in chrome" -> service="maps", query="chicago illinois", browser="chrome".
- Use web_search ONLY when the user explicitly wants to search, browse, or open a page, otherwise default to chat. Trigger phrases examples: "search for", "look up X on <service>", "open the map of", "find X on", "google X", "show me X on youtube".
"""

VALID_INTENTS = {
    "open_app", "open_url", "close_app",
    "add_reminder", "add_recurring", "list_reminders", "cancel_reminder",
    "attach_pdf", "detach_pdf",
    "to_latex",
    "system_info",
    "web_search",
    "chat",
}


def _timing_breakdown(data):
    """Where an Ollama request's time went, e.g. "load 3.1s, read 1200 tokens 0.6s, wrote 18 tokens 0.3s"."""
    sec = lambda key: data.get(key, 0) / 1e9
    parts = []
    if sec("load_duration") > 0.1:
        parts.append(f"load {sec('load_duration'):.1f}s")
    parts.append(f"read {data.get('prompt_eval_count', 0)} tokens {sec('prompt_eval_duration'):.1f}s")
    parts.append(f"wrote {data.get('eval_count', 0)} tokens {sec('eval_duration'):.1f}s")
    return ", ".join(parts)


# Loading a model into the GPU can take a minute or more right after the PC
# starts (it's read from disk). Requests that have to wait for a load get this
# long, instead of timing out and being sent again.
LOAD_TIMEOUT = 300


def _wait_time(model, normal, on_status=None):
    """(timeout, loading) for a request to `model`: `normal` seconds, or
    LOAD_TIMEOUT more if the model isn't loaded yet (and say so on the status
    line; on_status("") afterwards puts the normal text back)."""
    if models.is_loaded(model):
        return normal, False
    print(f"[MODEL] {model} isn't loaded yet — Ollama is loading it", flush=True)
    if on_status:
        on_status(f"Loading {model} into the GPU")
    return normal + LOAD_TIMEOUT, True


def router_payload(user_text):
    """The router's request for one message (also used by benchmark_tools.py)."""
    system = ROUTER_SYSTEM_PROMPT.replace(
        "%APP_LIST%", "\n".join(f"- {n}" for n in APP_NAMES)
    )
    return {
        "model": models.main_model(),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
        "think": False,
    }


def classify_intent(user_text, on_status=None):
    timeout, loading = _wait_time(models.main_model(), 60, on_status)
    t_start = time.perf_counter()
    try:
        r = requests.post(OLLAMA_URL, json=router_payload(user_text), timeout=timeout)
        elapsed = time.perf_counter() - t_start
        if loading and on_status:
            on_status("")                  # loaded: back to "Nexus is thinking"
        data = r.json()
        content = data["message"]["content"]
        print(f"[ROUTER] {models.main_model()} routed in {elapsed*1000:.0f}ms "
              f"({_timing_breakdown(data)}) → {content}")

        parsed = json.loads(content)
        if parsed.get("intent") not in VALID_INTENTS:
            return {"intent": "chat"}
        return parsed
    except Exception as e:
        print(f"(router failed: {e}, falling back to chat)")
        return {"intent": "chat"}


# ============================================================================
# Chat (with PDF context when a PDF is attached)
# ============================================================================
chat_history = []

SUMMARY_TRIGGERS = (
    "summarize", "summary", "overview", "what is this paper about",
    "what's this paper about", "tl;dr", "main points", "key findings", "conclusion",
)


def _remember(role, content):
    _remember_message({"role": role, "content": content})


def _remember_message(message):
    """Add a message to the history, keeping about the last MAX_HISTORY_TURNS
    turns. A tool-calling turn adds more than two messages (the tool call and
    its results), and the history always starts at a user message."""
    chat_history.append(message)
    if len(chat_history) > MAX_HISTORY_TURNS * 2:
        del chat_history[: len(chat_history) - MAX_HISTORY_TURNS * 2]
        while chat_history and chat_history[0]["role"] != "user":
            del chat_history[0]


def _plain_history():
    """The history for calls made without tools (chat in router mode, images):
    tool calls become plain notes, e.g. "(Done: Opening spotify.)"."""
    plain = []
    for m in chat_history:
        if m["role"] == "tool":
            note = f"(Done: {m['content']})"
            if plain and plain[-1]["role"] == "assistant" and plain[-1]["content"].startswith("(Done:"):
                plain[-1] = {"role": "assistant", "content": plain[-1]["content"] + "\n" + note}
            else:
                plain.append({"role": "assistant", "content": note})
        elif m.get("tool_calls"):
            if m.get("content"):
                plain.append({"role": "assistant", "content": m["content"]})
        else:
            plain.append(m)
    return plain


IMAGE_RULES = """

The user attached an image. When asked to type out, transcribe or convert what is in it,
copy it exactly as written: don't correct, simplify or reword anything. Write math in
LaTeX, $...$ inline and $$...$$ on its own line."""


def _build_chat_messages(message, images=None):
    """Messages to send for one chat turn. Records the user message in history.

    With a PDF attached, the model gets the document excerpts (or the whole
    document for summary requests) instead of the chat history.
    With images, they're attached to this turn only. The history keeps just
    the text (question and answer), so a follow-up like "now simplify that"
    works from the transcription."""
    if images:
        _remember("user", f"{message} [image attached]")
        messages = [{"role": "system", "content": ASSISTANT_IDENTITY + IMAGE_RULES}, *_plain_history()]
        messages[-1] = dict(messages[-1], images=images)
        return messages

    _remember("user", message)

    if not pdf_handler.is_attached():
        return [{"role": "system", "content": ASSISTANT_IDENTITY}, *_plain_history()]

    info = pdf_handler.get_info()
    if any(t in message.lower() for t in SUMMARY_TRIGGERS):
        context = pdf_handler.get_context()
    else:
        context = "\n\n---\n\n".join(pdf_rag.retrieve(message))

    context_message = (
        f"You are answering a question about the document '{info['filename']}'. "
        f"Below are the most relevant excerpts. Answer using ONLY these excerpts. "
        f"Quote exact numbers and values precisely as written. If the excerpts don't "
        f"contain the answer, say the document doesn't appear to specify it.\n\n"
        f"--- RELEVANT EXCERPTS ---\n{context}\n--- END EXCERPTS ---"
    )
    return [
        {"role": "system", "content": context_message},
        {"role": "user", "content": message},
    ]


def _strip_leading_junk(reply):
    """qwen3 occasionally starts a reply with stray tokens like ','\"+ — drop them."""
    return re.sub(r'^[\s\'",+\-•·\u0080-￿]{1,10}(?=[A-Z])', '', reply).strip()


def chat(message, stream=False, images=None, on_delta=None, on_status=None):
    """Ask the model a chat, PDF or image question.

    This is the ONLY call that follows the thinking-mode toggle; the router,
    LaTeX, system info and calculus calls always use think=False.

    images: base64 images attached to this message. They go to image_model(),
    which unloads right after if it isn't the main model, to free VRAM.
    With stream=True the answer is printed to the terminal as it arrives
    (text and voice modes). on_delta(kind, text_so_far) receives it as it
    arrives instead (the window): kind is "reasoning" or "answer".
    Returns (answer, reasoning) — reasoning is "" when thinking mode is off."""
    model = image_model() if images else models.main_model()
    thinking = THINKING and models.can_think(model)
    live = stream or on_delta is not None
    payload = {
        "model": model,
        "messages": _build_chat_messages(message, images),
        "stream": live,
        "think": thinking,
    }
    if not models.same_model(model, models.main_model()):
        payload["keep_alive"] = 0   # 8 GB VRAM can't hold both models
    # Reasoning can run for a minute or more before the answer starts
    timeout, loading = _wait_time(model, 600 if thinking else 120, on_status)

    if live:
        answer, reasoning = "", ""
        with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=timeout) as r:
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if loading and on_status:
                    on_status("")          # loaded: back to "Nexus is thinking"
                    loading = False
                if "error" in chunk:
                    raise RuntimeError(f"{model}: {chunk['error']}")
                msg = chunk.get("message", {})
                if msg.get("thinking"):
                    if not reasoning and stream:
                        print("✦ reasoning...", flush=True)
                    reasoning += msg["thinking"]
                    if on_delta:
                        on_delta("reasoning", reasoning)
                piece = msg.get("content", "")
                if piece:
                    if stream:
                        print(piece, end="", flush=True)
                    answer += piece
                    if on_delta:
                        on_delta("answer", answer)
                if chunk.get("done"):
                    if stream:
                        print()
                    break
    else:
        data = requests.post(OLLAMA_URL, json=payload, timeout=timeout).json()
        if "error" in data:            # e.g. model not installed
            raise RuntimeError(f"{model}: {data['error']}")
        msg = data["message"]
        answer, reasoning = msg.get("content", ""), msg.get("thinking") or ""

    answer = _strip_leading_junk(answer)
    _remember("assistant", answer)   # reasoning is never put back into the history
    return answer, reasoning.strip()


# ============================================================================
# Images: sent straight to a model that can see
# ============================================================================
IMAGE_EXTS = ("png", "jpg", "jpeg", "gif", "bmp", "webp")
CHAT_IMAGES_DIR = BASE_DIR / "chat_images"     # copies of images sent in the window

_IMAGE_PATH_RE = re.compile(
    r'"([^"]+\.(?:' + "|".join(IMAGE_EXTS) + r'))"'                     # "C:\my pics\a.png"
    r'|([A-Za-z]:[\\/][^"\n]*?\.(?:' + "|".join(IMAGE_EXTS) + r'))\b',  # C:\my pics\a.png
    re.IGNORECASE,
)


def extract_image_paths(text):
    """Find image files named in a typed message ("read C:\\pics\\circuit.png
    what is I?"). Returns (paths that exist, the remaining question)."""
    paths, rest = [], text
    for m in _IMAGE_PATH_RE.finditer(text):
        p = Path(m.group(1) or m.group(2))
        if p.is_file():
            paths.append(str(p))
            rest = rest.replace(m.group(0), " ")
    if not paths:
        return [], text
    rest = re.sub(r"^\s*(read|open|look at|see|check|analy[sz]e|load)\b[:\s]*", "", rest, flags=re.I)
    return paths, rest.strip(" \t:,.-")


def _b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


DEFAULT_IMAGE_QUESTION = ("Type out everything written in this image, with equations in LaTeX. "
                          "If there's a figure or diagram, describe it briefly.")


def image_model():
    """The main model if it can see images, otherwise the Images dropdown's model."""
    main = models.main_model()
    return main if models.can_see(main) else models.vision_model()


def answer_about_images(question, image_paths, stream=False, on_status=None, on_delta=None):
    """Answer a question about attached images. Returns a Reply.

    The image and question go straight to a model that can see (see
    image_model). Sending nothing but the image asks for a transcription."""
    model = image_model()
    if not models.can_see(model):
        return Reply(f"The image model '{model}' can't see images (or isn't installed). "
                     f"Pick a model marked 👁 in the Model or Images dropdown, e.g. after "
                     f"'ollama pull qwen3.5:9b'.")
    if on_status:
        on_status(f"{APP_NAME} is looking ({model})")
    question = question.strip() or DEFAULT_IMAGE_QUESTION
    answer, reasoning = chat(question, stream=stream, images=[_b64(p) for p in image_paths],
                             on_delta=on_delta, on_status=on_status)
    return Reply(answer, kind="assistant", streamed=stream, reasoning=reasoning)


# ============================================================================
# Reminders
# ============================================================================
def _normalize_time_string(s):
    """Fix Whisper's spoken-time artifacts: '9 27 pm', '9.27 pm', '9,27 pm' → '9:27 pm'."""
    return re.sub(
        r'\b(\d{1,2})[^\w]+(\d{2})\s*(a\.?m\.?|p\.?m\.?)\b',
        r'\1:\2 \3',
        s,
        flags=re.IGNORECASE,
    )


def parse_when(when_str):
    if not when_str:
        return None
    return dateparser.parse(
        _normalize_time_string(when_str),
        settings={"PREFER_DATES_FROM": "future", "RELATIVE_BASE": datetime.now()},
    )


def add_reminder(text, when_str):
    """Returns (ok, message)."""
    fire_at = parse_when(when_str)
    if not fire_at:
        return False, (f"Couldn't understand the time '{when_str}'. "
                       f"Try 'in 5 minutes', 'tomorrow at 8pm', etc.")
    if fire_at <= datetime.now():
        return False, f"That time ({fire_at.strftime('%a %b %d at %I:%M %p')}) is already past."
    text = text.strip()
    if text.lower().startswith("to "):
        text = text[3:]
    text = text or "(unspecified)"
    rid = reminders.add_and_schedule(text, fire_at, kind="once")
    return True, f"✓ Reminder #{rid} set for {fire_at.strftime('%A %b %d at %I:%M %p')}: {text}"


def add_recurring(text, when_str, kind):
    """Returns (ok, message)."""
    if kind not in ("yearly", "monthly", "weekly", "daily"):
        return False, f"Unknown recurrence kind '{kind}'."
    fire_at = parse_when(when_str)
    if not fire_at:
        return False, f"Couldn't understand '{when_str}'."
    if fire_at <= datetime.now() and kind == "yearly":
        fire_at += relativedelta(years=1)    # safe for Feb 29
    text = text.strip() or "(unspecified)"
    rid = reminders.add_and_schedule(text, fire_at, kind=kind)
    return True, (f"✓ Recurring ({kind}) #{rid} set for "
                  f"{fire_at.strftime('%A %b %d at %I:%M %p')}: {text}")


def format_reminders():
    rows = db.list_pending()
    if not rows:
        return "No upcoming reminders."
    lines = [f"Reminders ({len(rows)}):"]
    now = datetime.now()
    for r in rows:
        when = datetime.fromisoformat(r["fire_at"])
        kind_tag = f" [{r['kind']}]" if r["kind"] != "once" else ""
        if r["fired_at"]:
            status = "✓ fired"
        elif when < now:
            status = "⚠ overdue"
        else:
            status = "  pending"
        lines.append(f"  #{r['id']}{kind_tag} {status}  "
                     f"{when.strftime('%a %b %d %I:%M %p')}  — {r['text']}")
    return "\n".join(lines)


def cancel_reminders(ids):
    """Cancel reminders by id (or "all"). Returns a message."""
    if ids == "all":
        ids = [r["id"] for r in db.list_pending(include_recent=False)]
    if not ids:
        return "No reminders to cancel."
    cancelled = []
    for rid in ids:
        if db.cancel(int(rid)):
            job_id = f"reminder_{rid}"
            if reminders.scheduler.get_job(job_id):
                reminders.scheduler.remove_job(job_id)
            cancelled.append(rid)
    if not cancelled:
        return "No matching reminders found."
    plural = "s" if len(cancelled) > 1 else ""
    return f"✓ Cancelled reminder{plural}: {', '.join(f'#{i}' for i in cancelled)}"


def clear_fired_reminders():
    cleared = 0
    for r in db.list_pending():
        if r["fired_at"] and r["kind"] == "once":
            db.cancel(r["id"])
            cleared += 1
    return f"Cleared {cleared} fired reminder(s)."


# ============================================================================
# PDFs
# ============================================================================
def attach_pdf(path):
    """Load a PDF for Q&A. Returns a message."""
    # Explorer's "Copy as path" wraps the path in quotes
    path = (path or "").strip().strip('"\'')
    if not path.lower().endswith(".pdf"):
        return ("To attach a PDF, give me the full file path ending in .pdf. "
                "Or drag a PDF onto the window.")
    try:
        info = pdf_handler.attach(path)
    except FileNotFoundError:
        return f"File not found: {path}"
    except ValueError as e:
        return str(e)
    except Exception as e:
        return f"Failed to read PDF: {e}"

    filename = Path(info["path"]).name
    msg = (f"Loaded {filename} ({info['pages']} pages, ~{info['estimated_tokens']:,} tokens). "
           f"Ask me anything about it. Say 'detach' to unload.")
    if info.get("truncated"):
        msg += " (Document was long and got truncated — later pages may be incomplete.)"
    return msg


def detach_pdf():
    if pdf_handler.detach():
        return "PDF unloaded. Back to general chat."
    return "No PDF was attached."


# ============================================================================
# Text → LaTeX
# ============================================================================
LATEX_SYSTEM_PROMPT = """You are a LaTeX conversion tool. Convert the user's input into correct LaTeX.

Rules:
- Output ONLY the LaTeX code. No explanations, no commentary, no markdown code fences.
- Use standard LaTeX math notation.
- For display mode, wrap in \\[ ... \\]. For inline mode, wrap in \\( ... \\).
- Preserve the mathematical meaning exactly. Do not solve, simplify, or alter the math.
- Use proper LaTeX commands: \\frac{}{}, \\int, \\sum, \\sqrt{}, Greek letters as \\alpha etc., \\partial, \\nabla, subscripts with _ and superscripts with ^.
- If the input is already LaTeX, clean it up and fix any errors rather than double-wrapping it."""


def convert_to_latex(text, mode="display"):
    """Convert text/equations to LaTeX. Returns (latex, error)."""
    if not text or not text.strip():
        return None, "What should I convert? Paste the text or equation."

    system = LATEX_SYSTEM_PROMPT
    if LATEX_PREFS_FILE.exists():
        prefs = LATEX_PREFS_FILE.read_text(encoding="utf-8").strip()
        if prefs:
            system += f"\n\nUser style preferences:\n{prefs}"

    mode_instruction = ("Use display mode: wrap in \\[ ... \\]." if mode == "display"
                        else "Use inline mode: wrap in \\( ... \\).")
    r = requests.post(
        OLLAMA_URL,
        json={
            "model": models.main_model(),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"{mode_instruction}\n\nConvert this to LaTeX:\n{text}"},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.1},
        },
        timeout=60,
    )
    latex = r.json()["message"]["content"].strip()
    latex = re.sub(r"^```[\w]*\n?", "", latex)
    latex = re.sub(r"\n?```$", "", latex)
    return latex.strip(), None


# ============================================================================
# System info
# ============================================================================
SYSTEM_INFO_PROMPT = """You are answering a question about the user's computer. \
Below is the current system data as JSON. Answer the user's specific question \
concisely using this data. Only mention what they asked about — don't dump every stat \
unless they asked for a full overview. Use friendly units (GB, %, etc.).

System data:
%SYSTEM_DATA%"""


def answer_system_question(user_text):
    data = system_info.gather_all()
    system = SYSTEM_INFO_PROMPT.replace("%SYSTEM_DATA%", json.dumps(data, indent=2))
    r = requests.post(
        OLLAMA_URL,
        json={
            "model": models.main_model(),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_text},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.2},
        },
        timeout=60,
    )
    return r.json()["message"]["content"].strip()


# ============================================================================
# Calculator (pure arithmetic, no LLM)
# ============================================================================
_MATH_NAMES = {
    "pi": math.pi, "e": math.e, "tau": math.tau,
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "ln": math.log, "exp": math.exp,
    "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
    "factorial": math.factorial,
}
_MATH_RE = re.compile(r'^[\d\s+\-*/().,%^]+$')


def try_calculator(text):
    """If text is a pure arithmetic expression, return its value as a string;
    otherwise None."""
    expr = text.strip().rstrip("=?").strip()
    if not re.search(r'\d', expr) or not re.search(r'[+\-*/^%]', expr):
        return None
    leftover = re.sub(r'[a-z_]+', '', expr.lower())   # allow sqrt(), pi, etc.
    if not _MATH_RE.match(leftover if leftover.strip() else "0"):
        return None
    try:
        return str(simple_eval(expr.replace("^", "**"), names=_MATH_NAMES, functions=_MATH_NAMES))
    except Exception:
        return None


# ============================================================================
# Web search (builds a search URL — no API, nothing leaves your browser)
# ============================================================================
SEARCH_SERVICES = {
    "google":        "https://www.google.com/search?q={q}",
    "maps":          "https://www.google.com/maps/search/{q}",
    "youtube":       "https://www.youtube.com/results?search_query={q}",
    "wikipedia":     "https://en.wikipedia.org/wiki/Special:Search?search={q}",
    "amazon":        "https://www.amazon.com/s?k={q}",
    "github":        "https://github.com/search?q={q}",
    "stackoverflow": "https://stackoverflow.com/search?q={q}",
    "images":        "https://www.google.com/search?tbm=isch&q={q}",
}


def web_search(service, query, browser):
    """Returns (ok, message)."""
    if not query or not query.strip():
        return False, "What should I search for?"
    service = (service or "google").lower()
    if service not in SEARCH_SERVICES:
        return False, (f"Don't know the service '{service}'. Try "
                       f"{', '.join(SEARCH_SERVICES)}.")
    url = SEARCH_SERVICES[service].format(q=quote_plus(query.strip()))
    ok, msg = open_url(browser, url)
    return ok, (f"Searching {service} for '{query}'." if ok else msg)


# ============================================================================
# Dispatcher — shared by the text, voice and window front ends
# ============================================================================
@dataclass
class Reply:
    text: str
    kind: str = "system"            # "system" = short status line, "assistant" = rendered reply
    speak: Optional[str] = None     # what voice mode says (default: the text itself)
    intent: Optional[str] = None
    streamed: bool = False          # already printed to the terminal while streaming
    reasoning: str = ""             # thinking-mode reasoning, shown collapsed in the window

    @property
    def spoken(self):
        return self.speak if self.speak is not None else self.text


def app_list(p):
    """App names from a tool call ("apps": [...]) or the router ("app": "...")."""
    names = p.get("apps")
    if isinstance(names, str):
        names = [names]
    if not names:
        names = [p.get("app")] if p.get("app") else []
    return [str(n).strip().lower() for n in names if str(n).strip()]


def _installed_name(name):
    """The app list's name for an app ("File Explorer" -> "file explorer")."""
    return name if name in APPS else (_match_app(name) or name)


def _on_open_app(p, _text):
    names = app_list(p)
    if not names:
        return Reply("Which app should I open?")
    return Reply(" ".join(open_app(_installed_name(n))[1] for n in names))


def _on_open_url(p, text):
    ok, msg = open_url(browser_asked(p.get("browser"), text), p.get("url", ""))
    return Reply(msg, speak="Opening it now." if ok else msg)


def _on_close_app(p, _text):
    names = app_list(p)
    if not names:
        return Reply("Which app should I close?")
    return Reply(" ".join(close_app(_installed_name(n))[1] for n in names))


def _on_add_reminder(p, _text):
    ok, msg = add_reminder(p.get("text", ""), p.get("when", ""))
    return Reply(msg, speak="Reminder set." if ok else "I couldn't set that reminder.")


def _on_add_recurring(p, _text):
    ok, msg = add_recurring(p.get("text", ""), p.get("when", ""), p.get("kind", "yearly"))
    return Reply(msg, speak="Recurring reminder set." if ok else "I couldn't set that reminder.")


def _on_list_reminders(_p, _text):
    return Reply(format_reminders(), speak="Here are your reminders.")


def _on_cancel_reminder(p, _text):
    return Reply(cancel_reminders(p.get("ids", [])))


def _on_attach_pdf(p, _text):
    return Reply(attach_pdf(p.get("path", "")))


def _on_detach_pdf(_p, _text):
    return Reply(detach_pdf())


def _on_to_latex(p, _text):
    latex, error = convert_to_latex(p.get("text", ""), p.get("mode", "display"))
    if error:
        return Reply(error)
    # The model wraps its output in \[...\] or \(...\), so the first line
    # renders as math; the code block below it has the Copy button.
    return Reply(f"{latex}\n\n```latex\n{latex}\n```", kind="assistant",
                 speak="Converted to LaTeX.")


def _on_system_info(_p, text):
    return Reply(answer_system_question(text), kind="assistant")


def _on_web_search(p, text):
    ok, msg = web_search(p.get("service"), p.get("query", ""), browser_asked(p.get("browser"), text))
    return Reply(msg, speak=msg if ok else "Couldn't search for that.")


INTENT_HANDLERS = {
    "open_app":        _on_open_app,
    "open_url":        _on_open_url,
    "close_app":       _on_close_app,
    "add_reminder":    _on_add_reminder,
    "add_recurring":   _on_add_recurring,
    "list_reminders":  _on_list_reminders,
    "cancel_reminder": _on_cancel_reminder,
    "attach_pdf":      _on_attach_pdf,
    "detach_pdf":      _on_detach_pdf,
    "to_latex":        _on_to_latex,
    "system_info":     _on_system_info,
    "web_search":      _on_web_search,
    # "chat" has no entry: anything unhandled goes to chat()
}


_APP_COMMAND_RE = re.compile(
    r"^\s*(?:please\s+)?(open|launch|start|run|close|quit|exit|kill)\s+"
    r"(?:the\s+|my\s+)?(.+?)(?:\s+app)?\s*(?:please)?[\s.!?]*$", re.IGNORECASE)


def _match_app(spoken):
    """Installed app for a spoken/typed name, or None if not a confident match."""
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    target = norm(spoken)
    if not target:
        return None
    for name in APP_NAMES:
        if norm(name) == target:
            return name
    import difflib
    close = difflib.get_close_matches(target, {norm(n): n for n in APP_NAMES}, n=1, cutoff=0.85)
    return {norm(n): n for n in APP_NAMES}[close[0]] if close else None


def quick_app_command(user_text):
    """Open/close apps without the model (instant) when the message is just
    "open <app>" or "open <app> and <app>" and every name clearly matches an
    installed app. Anything else — a URL, a PDF, an unknown or misheard name,
    a longer request — returns None and goes to the model as usual."""
    m = _APP_COMMAND_RE.match(user_text)
    if not m:
        return None
    whole = _match_app(m.group(2))
    if whole:
        apps = [whole]
    else:                                      # "spotify and file explorer", "a, b & c"
        parts = [re.sub(r"^(?:the|my)\s+", "", x.strip(), flags=re.I)
                 for x in re.split(r"\s*(?:,|&|\band\b)\s*", m.group(2), flags=re.I)]
        parts = [x for x in parts if x]
        if len(parts) < 2:
            return None
        apps = [_match_app(x) for x in parts]
        if None in apps:
            return None
    closing = m.group(1).lower() in ("close", "quit", "exit", "kill")
    msgs = [(close_app(a) if closing else open_app(a))[1] for a in apps]
    print(f"[ROUTER] instant: {'close' if closing else 'open'} {', '.join(apps)}", flush=True)
    reply = Reply(" ".join(msgs))
    reply.intent = "close_app" if closing else "open_app"
    # kept like a tool call, so a follow-up ("now close it") knows what "it" is
    _remember_tool_turn(user_text, "", [(reply.intent, {"apps": apps}, reply)])
    return reply


# ============================================================================
# Tool calling: ONE model call that either answers or uses tools
# ============================================================================
# The model gets the conversation plus a list of tools (the same features the
# router knows). It either writes an answer, which streams straight to you, or
# calls one or more tools, which run the same handlers as the router's
# intents. Actions reply with their own short message, so there's no second
# model call.
#
# The older router (classify, then act or chat) is still used when:
#   - thinking mode is on (commands shouldn't reason first; answers do, as before)
#   - a PDF is attached (questions get the document excerpts)
#   - the main model can't use tools, or "tool_calling" is false in settings.json
TOOL_RULES = """

You can act on the user's PC with the tools you have. Use a tool only when the user
asks for that action; answer questions, explanations, maths and conversation directly
in text, without tools. If a message asks for several actions, call several tools.
Never claim you did something unless you called the tool for it.

Installed apps: %APP_LIST%"""


def _tool(name, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": list(required)},
    }}


_BROWSER = {"type": "string", "description": (
    "Only if the user names a browser (\"in chrome\", \"using edge\"): its lowercase name "
    "from the installed apps. Leave it out otherwise; the default browser is used.")}
_APPS = {"type": "array", "items": {"type": "string"}, "description": (
    "The apps' names exactly as in the installed apps list. Speech can mishear a name "
    "(\"clod\", \"cloud\" for claude): use the installed app it most likely means.")}
_WHEN = {"type": "string", "description": (
    "The time phrase copied from the user's words, e.g. \"in 30 secs\", \"tomorrow at 5pm\", "
    "\"every monday at 9am\". Write clock times with a colon: \"9:20 pm\", not \"9.20 pm\".")}

TOOLS = [
    _tool("open_app", "Launch one or more installed apps. \"open X and Y\" is ONE call with both apps.",
          {"apps": _APPS}, ["apps"]),
    _tool("close_app", "Quit one or more running apps. \"close X and Y\" is ONE call with both apps.",
          {"apps": _APPS}, ["apps"]),
    _tool("open_url", "Open a website address, e.g. \"go to twitch.com\". This starts the browser "
                      "too: \"open chrome and go to X\" is ONE open_url call with browser \"chrome\".",
          {"url": {"type": "string", "description": "The address, e.g. \"twitch.com\"."}, "browser": _BROWSER},
          ["url"]),
    _tool("web_search", "Search a site for something, e.g. \"google X\", \"show me X on maps\", "
                        "\"find X on youtube\". Only when the user wants a search or page opened.",
          {"service": {"type": "string", "enum": list(SEARCH_SERVICES), "description": (
              "maps: places, addresses, directions, anything \"on maps\" or \"google maps\"; "
              "youtube: videos; images: pictures; wikipedia, amazon, github, stackoverflow: when "
              "the user names that site; google: everything else.")},
           "query": {"type": "string", "description": "Just the subject, without the command words."},
           "browser": _BROWSER},
          ["service", "query"]),
    _tool("add_reminder", "Set a one-off reminder. \"remind me to call mom tomorrow at 5pm\" -> "
                          "text \"call mom\", when \"tomorrow at 5pm\".",
          {"text": {"type": "string", "description": (
              "What to remind about, without the reminder's own time, but keeping every other "
              "detail, e.g. \"barber's appointment on 15th December at 1:45 pm\".")}, "when": _WHEN},
          ["text", "when"]),
    _tool("add_recurring", "Save a repeating event: a birthday or anniversary (yearly), or something "
                           "every day, week or month.",
          {"text": {"type": "string", "description": "The event, without the time."}, "when": _WHEN,
           "kind": {"type": "string", "enum": ["yearly", "monthly", "weekly", "daily"]}},
          ["text", "when", "kind"]),
    _tool("list_reminders", "Show the upcoming reminders and events."),
    _tool("cancel_reminder", "Cancel reminders by number, or all of them.",
          {"ids": {"type": "array", "items": {"type": "integer"}, "description": "Reminder numbers."},
           "all": {"type": "boolean", "description": "True to cancel every reminder."}}),
    _tool("attach_pdf", "Load a PDF to answer questions about it. Only when the message contains "
                        "a file path ending in .pdf.",
          {"path": {"type": "string", "description": "The path exactly as the user wrote it."}},
          ["path"]),
    _tool("detach_pdf", "Unload the attached PDF (\"detach\", \"forget the pdf\")."),
    _tool("to_latex", "Convert text or an equation to LaTeX code (\"convert to latex: ...\").",
          {"text": {"type": "string", "description": "The text or equation to convert."},
           "mode": {"type": "string", "enum": ["display", "inline"],
                    "description": "\"inline\" only if the user says inline."}},
          ["text"]),
    _tool("system_info", "Answer a question about this PC's current state: CPU, RAM, disk, GPU, "
                         "battery, uptime or IP address."),
]


def tool_payload(user_text, history=None, stream=True):
    """The tool-calling request for one message (also used by benchmark_tools.py)."""
    system = ASSISTANT_IDENTITY + TOOL_RULES.replace("%APP_LIST%", ", ".join(APP_NAMES))
    history = chat_history if history is None else history
    return {
        "model": models.main_model(),
        "messages": [{"role": "system", "content": system}, *history,
                     {"role": "user", "content": user_text}],
        "tools": TOOLS,
        "stream": stream,
        "think": False,
    }


def router_needed():
    """Why this message goes through the older router instead, or None."""
    main = models.main_model()
    if not models.get_setting("tool_calling"):
        return "tool calling is off in settings.json"
    if THINKING and models.can_think(main):
        return "thinking mode is on"
    if pdf_handler.is_attached():
        return "a PDF is attached"
    if not models.can_use_tools(main) or main in _NO_TOOLS:
        return f"{main} can't use tools"
    return None


_NO_TOOLS = set()     # models Ollama refused tools for, so they aren't asked again


_TOOL_TAG = "<tool_call>"


def _might_be_tool_text(text):
    """True while the written reply could still be a tool call the model wrote
    as text instead of a real call (qwen3 does this now and then) — that part
    isn't shown until it's clear."""
    t = text.lstrip()
    return (not t or t.startswith("{") or t.startswith(_TOOL_TAG)
            or _TOOL_TAG.startswith(t))


def tool_calls_in_text(text):
    """Tool calls written out as text: <tool_call>{"name": ..., "arguments": ...}</tool_call>
    or the bare JSON. [] if the text is an ordinary answer."""
    t = text.strip()
    if not _might_be_tool_text(t) or not t:
        return []
    bodies = re.findall(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", t, flags=re.S) or [t]
    calls = []
    for body in bodies:
        try:
            obj = json.loads(body)
        except ValueError:
            return []
        if not isinstance(obj, dict) or "name" not in obj:
            return []
        calls.append({"function": {"name": obj["name"], "arguments": obj.get("arguments") or {}}})
    return calls


def _call_parts(call):
    """(name, arguments dict) of one tool call."""
    fn = call.get("function", {})
    args = fn.get("arguments") or {}
    if isinstance(args, str):          # some models send the arguments as a JSON string
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    return fn.get("name", ""), (args if isinstance(args, dict) else {})


def _call_key(name, args):
    return name, json.dumps(args, sort_keys=True)


def _describe_call(name, args):
    inside = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"{name}({inside})"


def _tidy_calls(calls):
    """[(name, args)] with one common slip fixed: "open chrome and go to X"
    sometimes comes back as open_app(chrome) + open_url(X). The website call
    starts the browser itself, so the separate open_app is dropped (and its
    browser used for the website, if that call didn't name one)."""
    parts = [_call_parts(c) for c in calls]
    web = [a for n, a in parts if n in ("open_url", "web_search")]
    if not web:
        return parts
    named = {_clean_browser(a.get("browser")) for a in web}
    tidy = []
    for name, args in parts:
        if name == "open_app":
            keep = []
            for app in app_list(args):
                if any(w in app for w in _BROWSER_WORDS) and (app in named or named == {None}):
                    for a in web:
                        if not _clean_browser(a.get("browser")):
                            a["browser"] = app
                else:
                    keep.append(app)
            if not keep:
                continue
            args = {"apps": keep}
        tidy.append((name, args))
    return tidy


def run_tool_calls(calls, user_text):
    """Run the tool calls the model chose. Returns [(name, args, Reply)]."""
    results, seen = [], set()
    for name, args in _tidy_calls(calls):
        key = (name, json.dumps(args, sort_keys=True))
        if key in seen:                # the same call twice: do it once
            continue
        seen.add(key)
        handler = INTENT_HANDLERS.get(name)
        if handler is None:
            reply = Reply(f"(The model asked for a tool that doesn't exist: {name}.)",
                          speak="Sorry, I couldn't do that.")
        else:
            if name == "cancel_reminder" and (args.get("all") is True or args.get("ids") == "all"):
                args = dict(args, ids="all")
            try:
                reply = handler(args, user_text)
            except Exception as e:
                traceback.print_exc()
                reply = Reply(f"{name} failed: {e}", speak="Sorry, that didn't work.")
        results.append((name, args, reply))
    return results


# What kinds of action a message asks for, by its words, and which tools do each.
# Used only to notice that the model stopped after part of "do X and Y".
_ACTION_WORDS = {
    "app": r"\b(?:open|launch|start|close|quit|go to)\b",
    "reminder": r"\b(?:remind|reminders?|birthday|anniversary)\b",
    "search": r"\b(?:search|google|look up|youtube|maps)\b",
    "latex": r"\blatex\b",
    "pdf": r"\bpdf\b",
}
_TOOL_KIND = {"open_app": "app", "close_app": "app", "open_url": "app", "web_search": "search",
              "add_reminder": "reminder", "add_recurring": "reminder", "list_reminders": "reminder",
              "cancel_reminder": "reminder", "to_latex": "latex", "attach_pdf": "pdf", "detach_pdf": "pdf"}
_JOINED = re.compile(r"\band\b|\bthen\b|\balso\b|[,;]", re.IGNORECASE)


def actions_not_done(user_text, names):
    """Kinds of action the message seems to ask for that no tool call has done,
    e.g. {"reminder"} for "open spotify and remind me..." after only open_app.
    Only for messages that join requests ("and", "then", a comma), so
    "remind me to open the oven" doesn't count as two."""
    if not _JOINED.search(user_text):
        return set()
    asked = {kind for kind, rx in _ACTION_WORDS.items() if re.search(rx, user_text, re.IGNORECASE)}
    return asked - {_TOOL_KIND.get(n) for n in names}


_CONTINUE = ("\n\n(Check the user's message: if it asked for anything else that no tool call "
             "has done yet, call that tool now. Otherwise reply with just: done)")


def follow_up_calls(user_text, results, on_status=None, rounds=2, run=None):
    """Small models often stop after the first tool call in "do X and Y". If the
    message asked for a kind of action nothing has done yet, show the model what
    was done and let it call the rest. Costs one extra call (about half a
    second), and only for such messages. Returns the extra [(name, args, Reply)].
    run: what runs the new calls (benchmark_tools.py passes one that doesn't)."""
    run = run or run_tool_calls
    extra = []
    for _ in range(rounds):
        done = results + extra
        missing = actions_not_done(user_text, [n for n, _, _ in done])
        if not missing:
            break
        payload = tool_payload(user_text, stream=False)
        payload["messages"].append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": n, "arguments": a}} for n, a, _ in done]})
        for i, (name, _args, reply) in enumerate(done):
            note = _CONTINUE if i == len(done) - 1 else ""
            payload["messages"].append({"role": "tool", "tool_name": name, "content": reply.text + note})
        t0 = time.perf_counter()
        try:
            data = requests.post(OLLAMA_URL, json=payload, timeout=120).json()
        except Exception as e:
            print(f"(follow-up call failed: {e})", flush=True)
            break
        msg = data.get("message", {})
        calls = msg.get("tool_calls") or tool_calls_in_text(msg.get("content", ""))
        seen = {_call_key(n, a) for n, a, _ in done}
        calls = [c for c in calls if _call_key(*_call_parts(c)) not in seen]   # nothing twice
        print(f"[TOOLS] follow-up for {', '.join(sorted(missing))}: "
              + (", ".join(_describe_call(*_call_parts(c)) for c in calls) or "nothing more")
              + f" in {(time.perf_counter() - t0) * 1000:.0f}ms ({_timing_breakdown(data)})", flush=True)
        if not calls:
            break
        extra += run(calls, user_text)
    return extra


def _combine(results, preface=""):
    """One Reply for everything the tools did (plus any text the model wrote first)."""
    replies = [r for _, _, r in results]
    if len(replies) == 1 and not preface:
        reply = replies[0]
    else:
        parts = [preface.strip()] if preface.strip() else []
        parts += [r.text for r in replies if r.text]
        kind = "assistant" if preface.strip() or any(r.kind == "assistant" for r in replies) else "system"
        reply = Reply("\n\n".join(parts), kind=kind,
                      speak=" ".join(r.spoken for r in replies if r.spoken))
    names = [n for n, _, _ in results]
    reply.intent = next((n for n in names if n in ("attach_pdf", "detach_pdf")), names[-1])
    return reply


def _remember_tool_turn(user_text, content, results):
    """Record a tool turn the way the model expects to see it next time."""
    _remember("user", user_text)
    _remember_message({"role": "assistant", "content": content,
                       "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}}
                                      for n, a, _ in results]})
    for name, _args, reply in results:
        _remember_message({"role": "tool", "tool_name": name, "content": reply.text})


class _ToolPathFailed(Exception):
    """The tool-calling request failed before anything was shown: use the router."""


def ask_with_tools(user_text, stream=False, on_delta=None, on_status=None):
    """Ask the main model once, with tools. Returns a Reply: the streamed answer,
    or what the tools did. Raises _ToolPathFailed if nothing could be shown
    (e.g. Ollama rejected the request), so the router can take over."""
    model = models.main_model()
    timeout, loading = _wait_time(model, 120, on_status)
    t_start = time.perf_counter()
    content, calls, final = "", [], {}
    shown = {"len": 0, "any": False, "first": None}

    def show(text):
        """Put the answer so far on screen (window and/or terminal)."""
        if shown["first"] is None:
            shown["first"] = time.perf_counter() - t_start
        shown["any"] = True
        if stream and len(text) > shown["len"]:
            print(text[shown["len"]:], end="", flush=True)
        shown["len"] = len(text)
        if on_delta:
            on_delta("answer", text)

    try:
        with requests.post(OLLAMA_URL, json=tool_payload(user_text), stream=True, timeout=timeout) as r:
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if loading and on_status:
                    on_status("")              # loaded: back to "Nexus is thinking"
                    loading = False
                if "error" in chunk:
                    raise RuntimeError(f"{model}: {chunk['error']}")
                msg = chunk.get("message", {})
                if msg.get("tool_calls"):
                    calls.extend(msg["tool_calls"])
                piece = msg.get("content", "")
                if piece:
                    content += piece
                    if not calls and not _might_be_tool_text(content):
                        show(content)
                if chunk.get("done"):
                    final = chunk
                    break
    except Exception as e:
        if shown["any"]:
            raise                              # part of the answer is on screen already
        if "does not support tools" in str(e):
            _NO_TOOLS.add(model)
        raise _ToolPathFailed(str(e)) from e
    elapsed = time.perf_counter() - t_start

    if not calls and not shown["any"]:
        calls = tool_calls_in_text(content)    # a tool call written as text
        if calls:
            content = ""

    if calls:
        if stream and shown["any"]:
            print()
        print(f"[TOOLS] {model} chose "
              f"{', '.join(_describe_call(*_call_parts(c)) for c in calls)} in {elapsed * 1000:.0f}ms "
              f"({_timing_breakdown(final)})", flush=True)
        results = run_tool_calls(calls, user_text)
        results += follow_up_calls(user_text, results, on_status)
        _remember_tool_turn(user_text, content if shown["any"] else "", results)
        reply = _combine(results, preface=content if shown["any"] else "")
        if stream and shown["any"]:            # the text part is in the terminal already
            print("\n\n".join(r.text for _, _, r in results if r.text))
            reply.streamed = True
        return reply

    if not content.strip():
        raise _ToolPathFailed("the model returned nothing")
    if shown["len"] < len(content):            # held back while it looked like a tool call
        show(content)
    if stream:
        print()
    print(f"[TOOLS] {model} answered directly: first words after {(shown['first'] or elapsed) * 1000:.0f}ms, "
          f"done in {elapsed:.1f}s ({_timing_breakdown(final)})", flush=True)
    answer = _strip_leading_junk(content)
    _remember("user", user_text)
    _remember("assistant", answer)
    return Reply(answer, kind="assistant", streamed=stream, intent="chat")


def dispatch(user_text, stream=False, images=None, on_status=None, on_delta=None):
    """Do whatever the message asks and return a Reply.
    stream=True prints chat replies to the terminal as they're generated.
    images: image file paths attached in the window (pasted or dropped).
    on_status: callback for status-line text during slow steps.
    on_delta: see chat() — the window streams answers with it."""
    symbolic_math.CHAT_MODEL = models.main_model()   # its word → math translation
    refresh_apps()                                   # picks up a new apps.json / manual_apps.json

    # 0. Images — attached in the window, or a path typed in the message
    found, rest = extract_image_paths(user_text)
    if images or found:
        reply = answer_about_images(rest if found else user_text,
                                    list(images or []) + found, stream, on_status, on_delta)
        reply.intent = "image"
        return reply

    # 1. Pure arithmetic — instant, no LLM
    value = try_calculator(user_text)
    if value is not None:
        return Reply(f"= {value}", speak=f"That's {value}")

    # 2. Calculus commands ("integrate ...", "diff ...") — SymPy, no router
    calc_cmd = symbolic_math.parse_calculus_command(user_text)
    if calc_cmd is not None:
        body, error = symbolic_math.run(calc_cmd)
        if error:
            return Reply(error)
        return Reply(body, kind="assistant", speak="Done. The result is on screen.")

    # 3. "open spotify" / "close discord" — instant when the name matches an installed app
    reply = quick_app_command(user_text)
    if reply is not None:
        return reply

    # 4. One model call that answers or uses tools...
    why_router = router_needed()
    if why_router is None:
        try:
            return ask_with_tools(user_text, stream=stream, on_delta=on_delta, on_status=on_status)
        except _ToolPathFailed as e:
            print(f"(tool calling failed: {e}; using the router)", flush=True)
    else:
        print(f"[ROUTER] using the router: {why_router}", flush=True)

    # 5. ...or the router: classify the message, then act or chat
    parsed = classify_intent(user_text, on_status)
    intent = parsed.get("intent", "chat")
    handler = INTENT_HANDLERS.get(intent)
    if handler:
        reply = handler(parsed, user_text)
    else:
        # Always send the user's own words — never the router's paraphrase
        answer, reasoning = chat(user_text, stream=stream, on_delta=on_delta, on_status=on_status)
        reply = Reply(answer, kind="assistant", streamed=stream, reasoning=reasoning)
    reply.intent = intent
    return reply


# ============================================================================
# Utility commands (handled before dispatch, no LLM)
# ============================================================================
UTILITY_COMMANDS = {
    "exit":        {"exit", "quit", "bye", "goodbye", "shut down",
                    "shutdown", "end", "close assistant"},
    # "stop" means "stop talking", not "quit" — easy to say to a wake word
    "voice_off":   {"voice off", "stop", "stop talking", "be quiet", "shush", "mute", "silence"},
    "voice_on":    {"voice on", "speak again", "unmute", "talk to me"},
    "reset":       {"reset", "clear", "new chat", "clear chat",
                    "forget everything", "start over"},
    "clear_fired": {"clear fired", "clear history", "clean up"},
    "think_on":    {"think on", "thinking on", "thinking mode on", "reasoning on"},
    "think_off":   {"think off", "thinking off", "thinking mode off", "reasoning off"},
    "wake_on":     {"wake word on", "start listening", "listen for wake word"},
    "wake_off":    {"wake word off", "stop listening"},
}


def is_utility_command(text):
    """Return the command name ("exit", "reset", ...) or None."""
    normalized = re.sub(r"[.,!?;:\s]+$", "", text.lower().strip())
    for name, variants in UTILITY_COMMANDS.items():
        if normalized in variants:
            return name
    return None


def run_utility(cmd):
    """Run any utility command except "exit" (each front end exits differently)."""
    global VOICE_OUTPUT
    if cmd == "voice_off":
        VOICE_OUTPUT = False
        return Reply("Voice output disabled.")
    if cmd == "voice_on":
        VOICE_OUTPUT = True
        return Reply("Voice output enabled.")
    if cmd == "reset":
        chat_history.clear()
        return Reply("Chat history cleared.")
    if cmd == "clear_fired":
        return Reply(clear_fired_reminders())
    if cmd in ("think_on", "think_off"):
        return Reply(set_thinking(cmd == "think_on"))
    if cmd in ("wake_on", "wake_off"):
        return Reply(set_wake_word(cmd == "wake_on"))
    return Reply(f"Unknown command '{cmd}'.")


def set_thinking(on):
    """Turn thinking mode on/off. Returns a status message."""
    global THINKING
    THINKING = bool(on)
    print(f"[thinking mode {'ON' if THINKING else 'OFF'}]", flush=True)
    if THINKING:
        return ("Thinking mode on — chat and PDF answers will reason first "
                "(slower). Reminders, calculus, etc. are unaffected.")
    return "Thinking mode off."


# ============================================================================
# Wake word ("Hey Nexus") — see wakeword.py
# ============================================================================
_wake_listener = None        # created by the voice/tray front ends
_wake_handler = None         # what to do with a spoken command (set by the front end)
_wake_on_wake = None         # what to show when the wake word is heard


def _on_wake_command(audio):
    """Called on the listener thread with what you said after the wake word."""
    text = wakeword.strip_wake_phrase(voice.transcribe(audio)) if audio is not None else ""
    print(f"[WAKE] you said: {text!r}", flush=True)
    if _wake_handler:
        _wake_handler(text)


def start_wake_word(on_wake=None):
    """Start listening if the setting is on. Returns a status message or ""."""
    global _wake_listener, _wake_on_wake
    if on_wake:
        _wake_on_wake = on_wake
    if not models.get_setting("wake_word"):
        return ""
    if _wake_listener is None:
        _wake_listener = wakeword.WakeWordListener(
            _on_wake_command, on_wake=lambda: _wake_on_wake and _wake_on_wake(),
            is_busy=voice.is_busy)
    if not _wake_listener.start():
        return (f"Wake word unavailable ({_wake_listener.error}). F9 still works. "
                f"See the README's Wake word section.")
    return f"Say “{wakeword.model_description()}” or hold F9 to talk."


def set_wake_word(on):
    """Turn wake-word listening on/off (remembered in settings.json)."""
    models.set_setting("wake_word", bool(on))
    if not on:
        if _wake_listener and _wake_listener.running:
            _wake_listener.stop()
        return "Wake word off — the mic is only used while you hold F9."
    if _wake_handler is None:          # text mode: nothing is listening
        return "Wake word on. It works in voice and tray modes."
    return start_wake_word() or "Wake word on."


def stop_wake_word():
    if _wake_listener and _wake_listener.running:
        _wake_listener.stop()


def _error_reply(e):
    traceback.print_exc()
    return Reply(f"Something went wrong: {e}", speak="Sorry, something went wrong.")


# ============================================================================
# Front end 1: text REPL  (python assistant.py)
# ============================================================================
def handle_text(user_text):
    try:
        reply = dispatch(user_text, stream=True)
    except Exception as e:
        reply = _error_reply(e)
    if not reply.streamed:
        print(reply.text)


def text_mode():
    reminders.start()
    print(f"Loaded {len(APPS)} apps. Model: {models.main_model()}, images: {models.vision_model()}\n")
    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        cmd = is_utility_command(user_input)
        if cmd == "exit":
            break
        if cmd:
            print(run_utility(cmd).text)
            continue
        handle_text(user_input)


# ============================================================================
# Front end 2: terminal voice mode  (python assistant.py --voice)
# ============================================================================
def handle_voice(user_text):
    cmd = is_utility_command(user_text)
    if cmd == "exit":
        raise KeyboardInterrupt
    if cmd:
        reply = run_utility(cmd)
    else:
        try:
            reply = dispatch(user_text, stream=True)
        except Exception as e:
            reply = _error_reply(e)
    if not reply.streamed:
        print(reply.text)
    if VOICE_OUTPUT and reply.spoken:
        voice.speak(reply.spoken)


def voice_mode():
    """Push-to-talk: hold the hotkey to record, release to transcribe and run.
    The wake word works too, if it is on."""
    global _wake_handler
    reminders.start()
    recorder = voice.Recorder()
    print(f"\nVoice mode: hold {VOICE_HOTKEY.upper()} to talk. Release to send.")
    print("Say 'voice off' to disable speech output.\n")

    quit_requested = threading.Event()

    def on_wake_text(text):
        print(f"\r🎙  you said: {text}" + " " * 20 if text else "\r(didn't catch that)")
        if text:
            try:
                handle_voice(text)
            except KeyboardInterrupt:          # "exit" said after the wake word
                quit_requested.set()

    _wake_handler = on_wake_text
    status = start_wake_word(on_wake=lambda: print("🎙  listening...", end="", flush=True))
    if status:
        print(status + "\n")
    # Speech models load in the background; a command that comes first waits for them
    threading.Thread(target=voice.preload, daemon=True).start()

    is_recording = False
    while not quit_requested.is_set():
        try:
            if keyboard.is_pressed(VOICE_HOTKEY):
                if not is_recording:
                    print("🎙  recording...", end="", flush=True)
                    recorder.start()
                    is_recording = True
                time.sleep(0.05)
                continue
            if is_recording:                      # hotkey just released
                audio = recorder.stop()
                is_recording = False
                print(" transcribing...", end="", flush=True)
                text = voice.transcribe(audio)
                print(f"\r🎙  you said: {text}" + " " * 20)
                if text:
                    handle_voice(text)
                continue
            time.sleep(0.05)
        except KeyboardInterrupt:
            break
    stop_wake_word()


# ============================================================================
# Front end 3: tray + chat window  (python assistant.py --tray)
# ============================================================================
def handle_window(user_text, images=None):
    """Runs on a worker thread. Talks to the window only through bridge signals.
    images: file paths of images pasted or dropped into the window."""
    bridge = _window_bridge
    if bridge is None:
        return

    cmd = None if images else is_utility_command(user_text)
    if cmd == "exit":
        bridge.quit_requested.emit()
        return
    if cmd:
        bridge.system_message.emit(run_utility(cmd).text)
        if cmd in ("think_on", "think_off"):
            bridge.thinking_mode_changed.emit(THINKING)   # keep the Think button in sync
        return

    # The answer streams into the window as it's written
    live = {"started": False, "last": 0.0, "text": ""}

    def on_delta(kind, text):
        if kind != "answer":
            return                         # reasoning: the status line says "reasoning..."
        live["text"] = text
        if not live["started"]:
            live["started"] = True
            bridge.thinking_stopped.emit()
            bridge.stream_started.emit()
        now = time.monotonic()
        if now - live["last"] >= 0.05:     # at most 20 updates a second
            live["last"] = now
            bridge.stream_text.emit(text)

    bridge.thinking_started.emit()
    try:
        reply = dispatch(user_text, images=images, on_status=bridge.busy_text.emit, on_delta=on_delta)
    except Exception as e:
        reply = _error_reply(e)
    finally:
        if not live["started"]:
            bridge.thinking_stopped.emit()

    if live["started"]:
        if reply.kind == "assistant":
            bridge.stream_finished.emit(reply.text, reply.reasoning)
        else:                              # failed part-way through the answer
            bridge.stream_finished.emit(live["text"] + "\n\n*(cut off)*", "")
            bridge.system_message.emit(reply.text)
    elif reply.text:
        if reply.kind == "assistant":
            bridge.assistant_said.emit(reply.text, reply.reasoning)
        else:
            print(reply.text)     # keep status messages in the log too
            bridge.system_message.emit(reply.text)

    if reply.intent in ("attach_pdf", "detach_pdf"):
        name = pdf_handler.get_info()["filename"] if pdf_handler.is_attached() else ""
        bridge.pdf_attached.emit(name)

    if VOICE_OUTPUT and reply.spoken:
        voice.speak(reply.spoken)


def _voice_loop_for_tray(running):
    """F9 push-to-talk while in tray mode; results go to the chat window."""
    recorder = voice.Recorder()
    is_recording = False
    while running["alive"]:
        try:
            if keyboard.is_pressed(VOICE_HOTKEY):
                if not is_recording:
                    if _window_bridge:
                        _window_bridge.system_message.emit("🎙 Listening...")
                    recorder.start()
                    is_recording = True
                time.sleep(0.05)
                continue
            if is_recording:
                audio = recorder.stop()
                is_recording = False
                text = voice.transcribe(audio)
                if text:
                    if _window_bridge:
                        _window_bridge.user_said.emit(text, [])
                    handle_window(text)
                continue
            time.sleep(0.05)
        except Exception as e:
            print(f"Voice loop error: {e}", flush=True)
            is_recording = False


def tray_mode():
    global _window_bridge
    acquire_lock()

    qt_app = QApplication.instance() or QApplication([])
    qt_app.setQuitOnLastWindowClosed(False)

    bridge = chat_window.ChatBridge()
    _window_bridge = bridge
    window = chat_window.ChatWindow(bridge)

    # --- Everything below must be set up BEFORE qt_app.exec() ---

    # Window show / quit
    def show_window():
        window.show()
        window.raise_()
        window.activateWindow()

    bridge.show_window_requested.connect(show_window)
    bridge.quit_requested.connect(qt_app.quit)

    # Reminder popups: the scheduler thread calls display_reminder, which
    # emits a signal so the popup is created on the GUI thread.
    reminders.set_display_callback(lambda title, body: bridge.reminder_fired.emit(title, body))
    active_popups = []   # keep references so popups aren't garbage collected

    def show_reminder_popup(title, body):
        try:
            popup = chat_window.ReminderPopup(title, body)
            active_popups.append(popup)
            popup.destroyed.connect(
                lambda: active_popups.remove(popup) if popup in active_popups else None
            )
            popup.show()
            popup.raise_()
            popup.activateWindow()
        except Exception as e:
            print(f"[POPUP] FAILED: {e}", flush=True)
            traceback.print_exc()

    bridge.reminder_fired.connect(show_reminder_popup)

    # Start the scheduler only now that popups are wired up — reminders missed
    # while the PC was off fire during start() and need somewhere to go.
    reminders.start()

    # Typed messages: show immediately, handle on a worker thread so the
    # window stays responsive while the LLM works
    def on_submit(text, images):
        bridge.user_said.emit(text, images)
        threading.Thread(target=handle_window, args=(text, images), daemon=True).start()

    window.submit_requested.connect(lambda text: on_submit(text, []))
    window.images_submitted.connect(on_submit)

    # Model dropdowns
    def on_model_chosen(role, name):
        models.set_setting(f"{role}_model", name)
        label = "Model" if role == "main" else "Images"
        bridge.system_message.emit(f"{label}: {name}")
    window.model_chosen.connect(on_model_chosen)

    # The Think button in the window turns thinking mode on/off
    window.thinking_toggled.connect(
        lambda on: bridge.system_message.emit(set_thinking(on))
    )

    # Tray icon
    running = {"alive": True}

    def quit_cb():
        running["alive"] = False
        bridge.quit_requested.emit()

    def voice_toggle_cb():
        global VOICE_OUTPUT
        VOICE_OUTPUT = not VOICE_OUTPUT

    def wake_toggle_cb():
        bridge.system_message.emit(set_wake_word(not models.get_setting("wake_word")))

    tray = tray_module.TrayApp(
        on_quit=quit_cb,
        on_voice_toggle=voice_toggle_cb,
        get_voice_status=lambda: VOICE_OUTPUT,
        on_open_chat=bridge.show_window_requested.emit,
        on_wake_toggle=wake_toggle_cb,
        get_wake_status=lambda: bool(_wake_listener and _wake_listener.running),
    )
    tray.run_in_thread()

    voice_thread = threading.Thread(target=_voice_loop_for_tray, args=(running,), daemon=True)
    voice_thread.start()

    # Wake word: what you say after it goes to the window like F9
    global _wake_handler

    def on_wake_text(text):
        if not text:
            bridge.system_message.emit("(Didn't catch that.)")
            return
        bridge.user_said.emit(text, [])
        handle_window(text)

    _wake_handler = on_wake_text

    # Background startup, so the window appears right away:
    #  - the wake word first (it's light), so the mic is live within seconds;
    #  - then the speech models (Whisper/Piper), which can take minutes right
    #    after login while Windows is busy — the first command waits for them
    #    only if it comes before they're ready.
    # The AI model is NOT preloaded: Ollama loads it on the first request.
    t0 = time.perf_counter()

    def start_voice():
        status = start_wake_word(on_wake=lambda: bridge.system_message.emit("🎙 Listening..."))
        print(f"[STARTUP] wake word ready after {time.perf_counter() - t0:.1f}s", flush=True)
        if status and ("unavailable" in status or "placeholder" in status):
            bridge.system_message.emit(status)
        voice.preload()
        print(f"[STARTUP] speech models loaded after {time.perf_counter() - t0:.1f}s", flush=True)
    threading.Thread(target=start_voice, daemon=True).start()

    qt_app.exec()          # blocks until quit
    running["alive"] = False
    stop_wake_word()
    voice_thread.join(timeout=1.0)
    tray.stop()            # remove the icon (also needed when quitting via "exit")

    # Leftover background threads (scheduler, web engine) can keep Python
    # alive after the window closes. Release the lock and exit for real so
    # restarting the assistant always works.
    release_lock()
    sys.stdout.flush()
    os._exit(0)


# ============================================================================
# Entry point
# ============================================================================
def main():
    if "--tray" in sys.argv:
        tray_mode()
    elif "--voice" in sys.argv:
        voice_mode()
    else:
        text_mode()


if __name__ == "__main__":
    main()
