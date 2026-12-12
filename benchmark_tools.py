"""Compare the router with tool calling on your own PC and model.

    python benchmark_tools.py              each message once
    python benchmark_tools.py --repeat 3   each message 3 times (times are averaged)
    python benchmark_tools.py --model qwen3.5:9b   try another installed model
                                           (Nexus's own setting isn't changed)

Nothing is opened, set or cancelled: this only asks the model what it WOULD
do and times how long it takes to decide (or to start answering).

For each message it measures:
  router  — the router's decision; for questions, plus the second call's
            time until the answer's first words (that's what you wait for)
  tools   — the single tool-calling call: until it picks its tool(s), or
            until the answer's first words

Each message is sent with an empty conversation. The results are printed and
saved to logs/benchmark_<date>.txt.
"""
import json
import statistics
import sys
import time
from datetime import datetime

import requests

import assistant as A
import models

URL = A.OLLAMA_URL


def _pick(candidates, fallback):
    for name in candidates:
        if name in A.APPS:
            return name
    return fallback


APP = _pick(["spotify", "discord", "steam", "notepad", "calculator"], A.APP_NAMES[0] if A.APP_NAMES else "spotify")
BROWSER = _pick(["chrome", "firefox", "edge", "brave"], None)
APP2 = _pick([a for a in ["file explorer", "explorer", "notepad", "calculator", "discord", "steam"] if a != APP],
             next((a for a in A.APP_NAMES if a != APP), "notepad"))

# (message, the tool(s) that should be chosen ("chat" = answer in text),
#  and optionally some arguments that must come out like this; None = left out)
CASES = [
    ("what's the difference between a photon and a phonon?", {"chat"}),
    ("explain the chain rule in one paragraph", {"chat"}),
    ("what can you do?", {"chat"}),
    ("how do I open a terminal in VS Code?", {"chat"}),
    ("write a haiku about rain", {"chat"}),
    ("what is the integral of x squared?", {"chat"}),
    (f"could you open {APP} for me", {"open_app"}, {"apps": [APP]}),
    (f"please close {APP}", {"close_app"}, {"apps": [APP]}),
    (f"could you open {APP} and {APP2}", {"open_app"}, {"apps": [APP, APP2]}),
    (f"open {BROWSER or 'chrome'} and go to twitch.com", {"open_url"}, {"browser": BROWSER or "chrome"}),
    ("go to wikipedia.org", {"open_url"}, {"browser": None}),
    ("show me chicago on google maps", {"web_search"}, {"service": "maps", "browser": None}),
    ("search youtube for lofi hip hop", {"web_search"}, {"service": "youtube", "browser": None}),
    ("google the boiling point of ethanol", {"web_search"}, {"service": "google", "browser": None}),
    ("remind me to call mom tomorrow at 5pm", {"add_reminder"}, {"when": "tomorrow at 5pm"}),
    ("remind me to check the oven in 20 minutes", {"add_reminder"}, {"when": "in 20 minutes"}),
    ("set a reminder for 9.30 pm to take my meds", {"add_reminder"}),
    ("my anniversary is October 12", {"add_recurring"}, {"kind": "yearly"}),
    ("every monday at 9am remind me to submit my timesheet", {"add_recurring"}, {"kind": "weekly"}),
    ("what reminders do I have?", {"list_reminders"}),
    ("cancel reminder 3", {"cancel_reminder"}, {"ids": [3]}),
    ("delete all my reminders", {"cancel_reminder"}),
    (r"read C:\Users\me\Documents\paper.pdf", {"attach_pdf"}),
    ("forget the pdf", {"detach_pdf"}),
    ("convert to latex: integral from 0 to infinity of e to the minus x squared dx", {"to_latex"}),
    ("how much RAM am I using?", {"system_info"}),
    ("what's my battery level?", {"system_info"}),
    (f"open {APP} and remind me to stretch in 30 minutes", {"open_app", "add_reminder"}),
    (f"Open {APP} and remind me on 14th December at 3.30 pm that I have a barber's appointment "
     f"on 15th December at 1.45 pm.", {"open_app", "add_reminder"},
     {"when": "14th December at 3:30 pm", "text~": ["barber", "15", "45"]}),
    ("remind me to drink water in an hour and search youtube for stretching routines",
     {"add_reminder", "web_search"}, {"service": "youtube"}),
    (f"close {APP}, then show me my reminders", {"close_app", "list_reminders"}),
    (f"open {BROWSER or 'chrome'} and go to github.com and remind me to review the PR at 6pm",
     {"open_url", "add_reminder"}, {"browser": BROWSER or "chrome"}),
]


def _first_words(payload):
    """Stream a request; seconds until its first visible words (then stop)."""
    t0 = time.perf_counter()
    with requests.post(URL, json=dict(payload, stream=True), stream=True, timeout=600) as r:
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if chunk.get("message", {}).get("content", "").strip() or chunk.get("done"):
                return time.perf_counter() - t0
    return time.perf_counter() - t0


def run_router(text):
    """(decision set, args text, seconds until the decision / first words, args)."""
    t0 = time.perf_counter()
    data = requests.post(URL, json=A.router_payload(text), timeout=600).json()
    routed = time.perf_counter() - t0
    try:
        parsed = json.loads(data["message"]["content"])
    except (KeyError, ValueError):
        parsed = {"intent": "chat"}
    intent = parsed.pop("intent", "chat")
    if "browser" in parsed:                        # what Nexus would actually use
        parsed["browser"] = A.browser_asked(parsed["browser"], text)
    if intent not in A.VALID_INTENTS:
        intent = "chat"
    if intent == "chat":
        # what the router does next: a chat call, whose first words you wait for
        payload = {"model": models.main_model(),
                   "messages": [{"role": "system", "content": A.ASSISTANT_IDENTITY},
                                {"role": "user", "content": text}],
                   "think": False}
        return {"chat"}, "", routed + _first_words(payload), {}
    return {intent}, json.dumps(parsed), routed, parsed


def run_tools(text):
    """(decision set, args text, seconds until tool calls / first words, args)."""
    t0 = time.perf_counter()
    content, calls = "", []
    with requests.post(URL, json=A.tool_payload(text, history=[]), stream=True, timeout=600) as r:
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            msg = chunk.get("message", {})
            calls += msg.get("tool_calls") or []
            content += msg.get("content", "")
            if chunk.get("done"):
                break                              # (several tool calls can come in separate chunks)
            if not calls and not A._might_be_tool_text(content):
                break                              # it's answering: first words are here
    took = time.perf_counter() - t0
    calls = calls or A.tool_calls_in_text(content)
    if not calls:
        return {"chat"}, "", took, {}
    # Nexus's follow-up step, when the model stopped after part of a "do X and Y"
    # message (tools are pretended to run, nothing is really done)
    pretend = lambda cs, _t: [(n, a, A.Reply(f"(done: {n})")) for n, a in A._tidy_calls(cs)]
    extra = A.follow_up_calls(text, pretend(calls, text), run=pretend) if calls else []
    took = time.perf_counter() - t0
    calls = calls + [{"function": {"name": n, "arguments": a}} for n, a, _ in extra]
    parts = A._tidy_calls(calls)                   # what Nexus would actually run
    for _, a in parts:
        if "browser" in a:
            a["browser"] = A.browser_asked(a["browser"], text)
    merged = {k: v for _, a in parts for k, v in a.items()}
    apps = [x for n, a in parts if n in ("open_app", "close_app") for x in A.app_list(a)]
    if apps:                                       # two separate calls still count as both apps
        merged["apps"] = apps
    return {n for n, _ in parts}, "; ".join(A._describe_call(n, a) for n, a in parts), took, merged


def _args_ok(got, want):
    """True if every expected argument matches (None = left out or null)."""
    for key, value in want.items():
        if key.endswith("~"):                      # these words must all be in it
            have = str(got.get(key[:-1]) or "").lower()
            if not all(w.lower() in have for w in value):
                return False
            continue
        have = got.get(key)
        if key == "apps":                          # router: "app", tools: "apps"
            if sorted(A.app_list(got)) != sorted(v.lower() for v in value):
                return False
            continue
        if key == "when":                          # any wording of the same time is right
            a, b = A.parse_when(str(have or "")), A.parse_when(value)
            if not a or not b or abs((a - b).total_seconds()) > 90:
                return False
            continue
        if value is None:
            if A._clean_browser(have) if key == "browser" else have:
                return False
        elif str(have).strip().lower() != str(value).lower():
            return False
    return True


def main():
    repeat = int(sys.argv[sys.argv.index("--repeat") + 1]) if "--repeat" in sys.argv else 1
    if "--model" in sys.argv:                      # just for this run, not saved
        models._load()["main_model"] = sys.argv[sys.argv.index("--model") + 1]
    model = models.main_model()
    out = []

    def say(line=""):
        print(line, flush=True)
        out.append(line)

    say(f"Benchmark {datetime.now():%Y-%m-%d %H:%M}  model {model}  ({len(A.APP_NAMES)} installed apps, "
        f"{len(CASES)} messages x {repeat})")
    if not models.can_use_tools(model):
        say(f"{model} can't use tools, so there's nothing to compare.")
        return

    say("Loading the model (not counted)...")
    warm = requests.post(URL, json=A.tool_payload("hi", history=[], stream=False), timeout=600).json()
    tokens = warm.get("prompt_eval_count", 0)
    ctx = next((m.get("context_length") for m in requests.get(f"{models.OLLAMA}/api/ps", timeout=5).json()
                .get("models", []) if models.same_model(m.get("name", ""), model)), None)
    say(f"Tool-calling prompt: {tokens} tokens" + (f" of a {ctx}-token context" if ctx else ""))
    if ctx and tokens > 0.75 * ctx:
        say("  WARNING: that's close to the context size: long conversations will push out old turns.")
    say()

    # The router block runs first, then the tools block, the way each is really
    # used: Ollama reuses the work on a prompt it saw last, which helps a path
    # that always sends the same instructions.
    results = {}
    for label, fn in (("router", run_router), ("tools", run_tools)):
        for text, *_ in CASES:
            runs = [fn(text) for _ in range(repeat)]
            results[(label, text)] = (runs[-1][0], runs[-1][1], statistics.mean(r[2] for r in runs), runs[-1][3])
        print(f"  {label} done", flush=True)

    say(f"{'message':52} {'expected':22} {'router':>8}       {'tools':>8}")
    score = {"router": 0, "tools": 0}
    times = {(k, t): [] for k in ("router", "tools") for t in ("chat", "action")}
    for text, expected, *want in CASES:
        want = want[0] if want else {}
        row = f"{text[:52]:52} {'+'.join(sorted(expected))[:22]:22}"
        for label in ("router", "tools"):
            got, _args, took, args = results[(label, text)]
            ok = got == expected and _args_ok(args, want)
            score[label] += ok
            times[(label, "chat" if expected == {"chat"} else "action")].append(took)
            row += f" {took * 1000:6.0f}ms {'ok ' if ok else 'X  '}  "
        say(row)
        for label in ("router", "tools"):
            got, args, _, _ = results[(label, text)]
            if got != expected or args:
                say(f"      {label:6} → {'+'.join(sorted(got))} {args}")

    say()
    n = len(CASES)
    for label in ("router", "tools"):
        say(f"{label:6}: {score[label]}/{n} right (tool and key arguments);  questions start answering in "
            f"{statistics.median(times[(label, 'chat')]) * 1000:.0f}ms, actions decided in "
            f"{statistics.median(times[(label, 'action')]) * 1000:.0f}ms (medians)")
    say("(The router can only do one action per message, so the messages with two can't be right for it.)")

    A.BASE_DIR.joinpath("logs").mkdir(exist_ok=True)
    path = A.BASE_DIR / "logs" / f"benchmark_{datetime.now():%Y%m%d_%H%M}.txt"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
