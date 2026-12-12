# Nexus — A Private Local AI Assistant

Nexus is a desktop AI assistant that runs entirely on your own machine. No cloud APIs, no data sent to any external service. It can:

- Open apps and websites by voice or text ("open Spotify", "go to youtube.com in Chrome")
- Set reminders with natural-language times ("remind me in 30 minutes to check the oven")
- Schedule recurring events (birthdays, anniversaries, weekly tasks)
- Answer questions about your computer's status (CPU, RAM, disk, battery, uptime, local IP)
- Evaluate arithmetic expressions instantly and locally
- Answer general questions and help with coding via a local LLM
- Listen to voice commands — say "Hey Nexus" or hold F9 — and speak responses
- Live quietly in your system tray, available whenever you press the hotkey
- Read PDFs and answer questions about them, with local semantic search (RAG)
- Convert text and equations to LaTeX
- Understand images — paste a screenshot, a plot or a photo of handwritten work and ask about it
- Do exact symbolic calculus (integrals and derivatives) with SymPy
- Search the web — Google Maps, YouTube, Wikipedia, Google, Amazon, GitHub, and more — by voice or text
- A chat window with rendered markdown, properly typeset math (KaTeX), code blocks with copy buttons, and drag-and-drop PDF and image support, and dropdowns to pick which local models to use

Built for Windows. The LLM, speech recognition, and text-to-speech all run locally.

---

## What you need

### Hardware

- **Windows 10 or 11** (64-bit)
- **16 GB RAM** minimum
- **NVIDIA GPU with 8 GB VRAM** strongly recommended (Nexus was built and tested on an RTX 3070 Ti laptop GPU). CPU-only inference works but is much slower.
- **15 GB free disk space** for the language model and dependencies

If your hardware is significantly weaker, see the **Smaller hardware** section at the bottom for tweaks.

### Software prerequisites

These must be installed before setting up Nexus:

1. **Python 3.10 or newer** — [python.org](https://www.python.org/downloads/). During install, check "Add Python to PATH."
2. **Ollama** — [ollama.com](https://ollama.com). One-click installer. After install, open a terminal and verify with `ollama --version`.
3. **A Piper voice model** for text-to-speech (download instructions below).

### Models used

- `qwen3.5:9b` — the language model for everything: chat, commands (tool calling), PDF Q&A, LaTeX, and attached images (it can see)
- `nomic-embed-text` — embedding model for PDF semantic search

All run locally through Ollama. Pull them during setup. You can switch models any time from the dropdowns in the chat window.

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/shravanpatel30/LokiAIAssistant.git
cd LokiAIAssistant
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

This installs ~15 packages and takes a few minutes. PySide6 is the largest — it includes the embedded browser engine the chat window uses to render markdown and math.

If you have an NVIDIA GPU and want Whisper to run on it (faster transcription), additionally install:

```bash
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

Then edit `voice.py` and change `WHISPER_DEVICE = "cpu"` to `WHISPER_DEVICE = "cuda"`.

### 3. Pull the language model

```bash
ollama pull qwen3.5:9b
```

This downloads ~6.6 GB. The model is the brain of the assistant — it handles commands, chat and attached images. It fits on an 8 GB GPU; while it answers, `ollama ps` should show "100% GPU" (anything else means part of it is running on the CPU, usually because another program is using the GPU, and it will be slow).

#### Pull the embedding model (for PDF reading)

Nexus uses a local embedding model to search within PDFs:

```bash
ollama pull nomic-embed-text
```

This is small (~270 MB) and runs locally. Without it, PDF question-answering won't work.

No separate vision model is needed: `qwen3.5:9b` reads images itself. (If you pick a main model that can't see, the **Images** dropdown chooses one that can, such as `qwen3-vl:8b-instruct`.)

### 4. Download a Piper voice

Nexus needs a voice file for text-to-speech. Download from the Piper voices repository:

- Go to [huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/amy/medium](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/amy/medium)
- Download both files: `en_US-amy-medium.onnx` and `en_US-amy-medium.onnx.json`
- Create a folder named `voices` in the project root
- Place both files in that folder

Other voices work too — browse the parent directory for options. If you use a different voice, update `PIPER_VOICE_PATH` in `voice.py`.

### 5. Discover installed applications

This scans your system for installed apps so Nexus can launch them by name:

```bash
python discover_apps.py
```

Output goes to `apps.json` (one entry per app). Re-run this script anytime you install or uninstall software. Nexus notices the new `apps.json` by itself (the log says `[APPS] app list changed`), so there's no need to restart it.

If specific apps don't appear or need special launch options (like RustDesk's working directory), edit `manual_apps.json` — entries here override anything in `apps.json`, and `discover_apps.py` never touches this file.

**Your own names for apps.** In `manual_apps.json`, an entry can also just be another name for an app that's already in the list. Use it for the name you actually say, or for a word speech recognition keeps mishearing:

```json
{
  "dell peripheral manager": "dell peripheral core",
  "clod": "claude"
}
```

Both names then work ("open Dell Peripheral Manager" and "open Dell Peripheral Core"). Several apps at once work too: "open Spotify and File Explorer" opens both instantly when every name matches an installed app, and otherwise the model opens them all with one tool call.

### 6. Chat window libraries (already included)

The chat window renders markdown with [marked](https://marked.js.org) and math with [KaTeX](https://katex.org). Both are bundled in `web/vendor/`, so the window works fully offline and there's nothing to do here.

If `web/vendor/` is ever missing (the chat window will tell you), re-download them once with:

```bash
python setup_web_assets.py
```

### 7. Set environment variables (recommended)

For best performance, set these in your Windows environment variables (System Properties → Advanced → Environment Variables):

| Variable | Value | What it does |
|---|---|---|
| `OLLAMA_KEEP_ALIVE` | `2h` | Keeps the LLM in VRAM longer, faster responses |
| `HF_HUB_DISABLE_SYMLINKS_WARNING` | `1` | Silences a benign Hugging Face warning on Windows |

Restart any terminal after setting these.

### 8. Wake word (optional)

To talk to Nexus hands-free by saying "Hey Nexus", install openWakeWord and download its base models once:

```bash
pip install openwakeword pycaw
python wakeword_tools.py setup
```

`pycaw` lets Nexus notice when Windows switches microphones (earphones plugged in or out) and follow along.

Until you train your own "Hey Nexus" model (see **Training the "Hey Nexus" wake word** below, with the notebook in `wakeword/`), Nexus answers to **"Hey Jarvis"**, one of openWakeWord's ready-made phrases, so you can try everything out first. Without openWakeWord, F9 works as usual.

---

## Running Nexus

Three modes, depending on how you want to use it:

### Text mode (for testing)

```bash
python assistant.py
```

Opens a REPL in your terminal. Type commands, see responses inline. Best for verifying everything works.

### Voice mode (terminal stays open)

```bash
python assistant.py --voice
```

Hold **F9** to speak, release to send — or say "Hey Nexus" and then your command. Replies print in the terminal; say "voice on" to also have them spoken aloud through your default audio device. Say "exit" or press `Ctrl+C` to quit.

### Tray mode (recommended for daily use)

```bash
python assistant.py --tray
```

Nexus runs silently in your system tray. Left-click the tray icon to open the chat window. Say "Hey Nexus", or hold F9, to talk to it from anywhere. Right-click the tray icon and choose Quit (or type `exit` in the chat window) to exit cleanly.

The voice models load in the background at startup, so the window is usable right away — the very first F9 press may take a few extra seconds if they haven't finished loading.

For fully silent operation with no console window, run with `pythonw.exe` instead of `python.exe`:

```bash
pythonw assistant.py --tray
```

In this mode, all output goes to dated log files in the `logs/` folder.

### Auto-launch at login (optional)

To have Nexus start automatically when you log into Windows:

1. Press `Win+R`, type `taskschd.msc`, press Enter
2. **Create Task** (not "Create Basic Task")
3. **General**: Name "Nexus", check "Run only when user is logged on"
4. **Triggers**: New → At log on
5. **Actions**: New → Start a program. Program: full path to your `pythonw.exe`. Arguments: full path to `assistant.py --tray`. Start in: the Nexus folder.
6. **Settings**: "If the task fails, restart every 1 minute, up to 3 times"

Log out and back in to verify it launches.

---

## Using Nexus

### Voice commands

Say **"Hey Nexus"**, wait for the short chime, then say your command — or press and hold **F9**, speak, release. Examples:

- "Open Spotify"
- "Go to youtube.com on Chrome"
- "Close Notepad"
- "Remind me to take out the trash tomorrow at 8 PM"
- "Set a yearly reminder for my anniversary on October 12 at 9 AM"
- "List my reminders"
- "Cancel reminders 4, 5, and 6"
- "What's the speed of light?"
- "Write a Python function to reverse a string"

### Wake word ("Hey Nexus")

- **How it works:** after the chime, just talk. Nexus records until you stop for about a second, then transcribes and runs it. If you don't say anything within 5 seconds, it shows "(Didn't catch that.)". "Hey Nexus, open Spotify" in one breath works too.
- **Spoken replies:** say "voice on" to have Nexus answer out loud. While Nexus is talking (and while you hold F9), it ignores the wake word, so it can't wake itself up.
- **On/off:** say or type `wake word off` / `wake word on`, or use **Wake word** in the tray menu. The choice is saved in `settings.json`. With it off, the microphone is only used while you hold F9.
- **Everything stays on your PC.** The wake-word model listens locally and nothing is recorded or saved — only what you say *after* the wake word is transcribed, the same as F9.
- **CPU use** is a few percent of one core.

### Text commands

Same as above, but typed into the chat window or the terminal REPL.

### Utility commands

These work in any mode and don't go through the LLM:

| Command | What it does |
|---|---|
| `exit`, `quit`, `bye`, `goodbye` | Stop the assistant |
| `voice off`, `stop`, `stop talking`, `be quiet` | Disable spoken replies |
| `voice on`, `speak again` | Re-enable spoken replies |
| `reset`, `clear`, `new chat` | Forget the current conversation |
| `clear fired`, `clean up` | Remove one-off reminders that have already fired |
| `think on`, `thinking on` | Turn on thinking mode (see below) |
| `think off`, `thinking off` | Turn off thinking mode |
| `wake word on`, `start listening` | Listen for "Hey Nexus" |
| `wake word off`, `stop listening` | Stop listening (F9 still works) |

### Thinking mode

Click **Think** next to the Send button (or say/type `think on`) and Nexus reasons step by step before answering. It's much better at logic puzzles, multi-step math word problems, probability and "why" questions — but slower: expect roughly 10–45 seconds per reply instead of a few seconds. The status line says "Nexus is reasoning…" while it works.

- **Sticky:** it stays on until you click the button again (or say `think off`). It resets to off when Nexus restarts.
- **Only for chat, PDF and image questions.** Reminders, app launching, web search, system info, calculus, LaTeX conversion and the command router always run without thinking, so they stay fast. (While it's on, messages go through the router instead of tool calling, so commands don't reason first — see *How a message flows*.)
- **Greyed out?** The model picked in the **Model** dropdown doesn't support thinking. `qwen3.5:9b` does.
- **Worth turning on for problems to solve,** including ones in an image. Without it, `qwen3.5:9b` tends to reason in the answer itself ("Wait — actually..."); with it, the working goes into **Show reasoning** and the answer stays short.
- **See how it got there:** each answer has a collapsed **Show reasoning** section above it. Click to expand. The reasoning is saved with the chat history but never fed back to the model.

### Reminders

Reminders persist in `assistant.db` (a SQLite file in the project folder). They survive restarts. If Nexus was off when a reminder was due, it fires — popup included — when you next launch.

Reminders show a custom-styled popup in the bottom-right of your primary monitor that stays on top until you dismiss it. A sound plays alongside.

Recurring reminders follow the calendar: monthly ones land on the same day each month (the 31st becomes the last day in shorter months), and a yearly Feb 29 reminder fires on Feb 28 in non-leap years.

Spoken times are cleaned up automatically — Whisper often writes "nine twenty-seven p.m." as `9 27 pm` or `9.27 pm`, and Nexus reads those as 9:27 PM.

### Web search

Nexus opens search results for various services in your browser. No external API calls — it just constructs the right URL and lets your browser handle the search.

- "open the map of Madison, Wisconsin" → Google Maps
- "show me hotels near times square on maps" → Google Maps
- "search youtube for jazz playlists" → YouTube
- "look up superconductivity on wikipedia" → Wikipedia
- "google the latest qwen3 benchmarks" → Google
- "find images of aurora borealis" → Google Images
- "search github for python pdf libraries" → GitHub
- "find pandas dataframe groupby on stackoverflow" → Stack Overflow
- "search amazon for usb-c hubs" → Amazon

You can also specify a browser: "open the map of Chicago in Firefox" routes the search through Firefox specifically. Without a browser named, your system default is used.

Supported services: google, maps, youtube, wikipedia, amazon, github, stackoverflow, images.

### Working with PDFs

Attach a PDF in the chat window two ways:

- Type `read C:\path\to\paper.pdf` (a path from Explorer's "Copy as path", quotes and all, works too)
- Drag and drop a PDF file onto the chat window

The status line under the input box shows which PDF is attached.

Once attached, ask questions about it:

- "Summarize the paper"
- "What method did the authors use?"
- "What's the error rate they report?"

Nexus uses local semantic search to find relevant sections, so it works on long documents. Type `detach` to unload the PDF.

**Note:** PDF question-answering is a research aid, not an authoritative source. The local model can occasionally misread specific numbers or miss details, especially in dense technical papers. Always verify exact values against the original document.

Scanned PDFs (images of pages, with no text layer) aren't supported — Nexus will tell you if a PDF has no extractable text. Screenshot the page and attach it as an image instead.

### Working with images

Attach an image (PNG, JPG, WebP, BMP or GIF) three ways:

- **Paste:** copy a screenshot (`Win+Shift+S`) or an image file and press `Ctrl+V` in the input box
- **Drag and drop** an image onto the chat window
- **Type a path:** `C:\Users\you\Pictures\circuit.png what is the current I?` (Explorer's "Copy as path", quotes and all, works too)

Pasted and dropped images show as chips above the input box. Click ✕ on a chip to remove it, add more if you like, type your question, and press Enter. Your images appear as thumbnails in the chat; click one to open it in your image viewer.

**Sending an image with no question types out everything written in it**, with equations in LaTeX — handy for a screenshot from a paper or a page of handwritten notes. Equations render in the chat, and copying them (`Ctrl+C`) gives you the LaTeX source.

Good uses:

- "Convert this equation to LaTeX" (a screenshot from a paper)
- "Type out these notes as markdown"
- "Turn this table into markdown"
- "What's the peak value in this plot?"

The image and your question go to the main model when it can see images (marked 👁), as `qwen3.5:9b` does; otherwise to the model in the **Images** dropdown. Follow-ups work on the text of the answer — "now simplify that" or "write it in Python" — without re-attaching the image.

Small models are very good at transcribing text and equations but unreliable at reading details off diagrams: on a hand-drawn circuit they can get the connections or the direction of an arrow wrong, and the answer is then wrong however good the reasoning. For questions that hinge on such a detail, say it in your message ("the arrow under the ammeter points right"). Bigger models handle diagrams much better if you upgrade your GPU — pull one and pick it from the dropdown.

With `qwen3.5:9b` doing both text and images, nothing has to be swapped in or out of the GPU for an image. (If the **Images** dropdown's separate model is used instead, it unloads as soon as it's done, because two 8B models don't fit in 8 GB together, and each image takes a few extra seconds while it loads.)

**Note:** like PDF answers, image answers are a research aid. Double-check numbers read off plots — small vision models estimate them, and can be off by a gridline.

### Converting to LaTeX

Paste text or describe an equation and ask Nexus to convert it:

- "convert to latex: the integral from 0 to infinity of x squared e to the minus x dx"
- "latex this inline: alpha squared plus beta squared"

The result appears as a rendered equation, with the LaTeX source underneath in a code block with a Copy button. Note: this works on text you paste or describe, not on equations extracted from PDFs (PDF text extraction garbles math notation).

You can customize the LaTeX style by creating a `latex_preferences.md` file in the project folder with your preferences (e.g. "use \dfrac instead of \frac").

### System information

Ask about your computer's current status:

- "How much disk space do I have?"
- "What's my RAM usage?"
- "Am I running low on memory?"
- "What's my battery at?"
- "How long has my PC been on?"
- "What's my local IP?"

Nexus gathers the data locally and answers in plain language. It interprets the numbers too — asking "am I running low on memory?" gets a judgment, not just a percentage.

### Quick calculations

Type a pure arithmetic expression and Nexus evaluates it instantly without involving the language model:

- `27 * 4500 * 0.27`
- `sqrt(2) + pi`
- `2^10`

Supported functions include sqrt, sin, cos, tan, log, ln, exp, abs, round, floor, ceil, factorial, and constants pi, e, tau. For word-based math questions ("what's the molar mass of glucose?"), Nexus uses the language model instead.

### Symbolic calculus

Nexus does exact symbolic math via SymPy:

- `integrate x^2`
- `integrate x*exp(x) from 0 to 1` (definite)
- `differentiate x^2 * sin(x)`
- `diff x^3 at 2` (evaluates the derivative at a point)
- `integrate \frac{1}{1+x^2}` (LaTeX input works too)
- `integrate x squared plus sin x` (simple expressions in words are translated by the LLM first)

Results show as a rendered equation — e.g. ∫ x² dx = x³/3 + C — with the LaTeX source in a code block underneath, ready to copy into a paper. Unlike the chat model, SymPy's answers are mathematically guaranteed correct. Note that integrals without an elementary closed form return special functions (e.g. erf, Si) — that's correct, not an error.

A bare `e` means Euler's number (`integrate e^x`, `integrate 1/x from 1 to e`), and `pi` means π.

Exact answers that aren't plain fractions also show a decimal value, e.g. `integrate 1/(1+x^2) from 0 to 1` gives π/4 ≈ 0.785398163397. Some functions (like the Gamma function) have no closed-form antiderivative at all — for those, a definite integral is computed numerically (`integrate gamma(x) from 1 to e` ≈ 1.80936766704), and an indefinite one tells you to add bounds.

### Chat window

In tray mode, left-click the tray icon to open the chat window. Features:

- Answers appear as they're written, so you can start reading after about a second instead of waiting for the whole reply (with thinking mode on, the status line says "reasoning…" until the answer itself starts)
- Replies render markdown — headings, lists, tables, bold, links
- Math renders properly with KaTeX, both inline (`$...$`, `\(...\)`) and on its own line (`$$...$$`, `\[...\]`)
- Code blocks have a header bar with a Copy button — click to copy the code to clipboard
- Links in replies open in your normal browser
- Select text and right-click → Copy (or `Ctrl+C`) to copy any part of the conversation
- Type and press Enter to send (Send button works too)
- Drag a PDF onto the window to attach it; paste (`Ctrl+V`) or drag an image to ask about it
- **Model** and **Images** dropdowns at the top pick which installed Ollama models Nexus uses (see below)
- Last 50 messages from disk are restored (with math rendered) when you reopen the window
- Close the window with X to hide it (Nexus keeps running in tray)
- Conversation history is saved to `chat_history.jsonl` (rolling last ~1000 messages)

The conversation area is a small local web page (`web/chat.html`) shown inside the window. Nothing is loaded from the internet.

### Choosing models

The two dropdowns at the top of the chat window list every model you've pulled with Ollama (the list refreshes each time you open it, so a model you just pulled shows up right away):

- **Model** — the main model. It handles your commands and answers chat, PDF and LaTeX questions, and images too if it can see them (marked 👁), as `qwen3.5:9b` does.
- **Images** — used for attached images only when the main model can't see. Only models marked 👁 are accepted here.

Your choice is saved in `settings.json` and kept across restarts. To try a new model, run `ollama pull <model>` and pick it from the dropdown — no code changes needed.

---

## Training the "Hey Nexus" wake word

openWakeWord has no ready-made "Hey Nexus", so you train one, once, with the notebook `wakeword/wakeword_training.ipynb`. It generates tens of thousands of synthetic voices saying the phrase, adds recordings of **your own voice**, mixes them with noise, room echo and your room's sound, and trains a small model. All that comes back is a ~200 KB file, `hey_nexus.onnx`; after that everything is offline.

The notebook runs on **Google Colab** (free T4 GPU) or on **your own PC** with an NVIDIA GPU, through WSL2. The first run takes roughly 2.5–5 hours on a T4, mostly generating the clips. Retrains after that take under an hour, because the clips are reused.

### 1. Record your voice (optional)

```bash
python wakeword_tools.py myvoice
```

About 10 minutes: you say "Hey Nexus" about 75 times, at your own pace with a short pause after each, in two parts:

1. **Your usual mic (earphones):** normally, quickly, slowly, quietly, and casually.
2. **The laptop's built-in mic** (it asks you to unplug the earphones): at the laptop, from 3–6 feet away, and from across the room.

The mic stays open for each round, the way a normal recorder works, and each phrase is cut out automatically as you say it. A lone "hey" or a whole sentence is skipped with a hint. After each round you can play the clips back and redo the round if they don't sound right. Output: `wakeword/my_voice.zip`.

The synthetic voices have never heard your accent or how you actually say the phrase in passing; good recordings teach the model exactly that. Play a round back before using it: if the clips sound distorted compared with Windows' own Voice Recorder, train with synthetic voices only (the default) instead — bad recordings hurt more than they help.

### 2. Record your room (recommended)

```bash
python wakeword_tools.py noise 20
```

Records 20 minutes of your room's usual sound in 10-second clips — leave on the fan, music, keyboard typing, a video call, whatever you normally have going (just don't say the wake word). Training mixes these under the wake-word clips, so the model learns to ignore exactly the noise it will hear at your desk. Output: `wakeword/my_room_noise.zip`.

### 3. Run the notebook

**On Colab:** go to [colab.research.google.com](https://colab.research.google.com), **File → Upload notebook**, pick `wakeword/wakeword_training.ipynb`, then **Runtime → Change runtime type → T4 GPU** (not a TPU). Run the cells top to bottom:

- **Cell 1:** settings. The defaults are the ones that worked: phrase `hey nexus`, 50,000 examples, penalty 1000, synthetic voices only. To add your recordings, set `my_voice_copies` to 40. Leave `save_to_drive` on: it keeps a checkpoint in your Google Drive, so a disconnect or Colab's session time limit doesn't cost you the hours of clip generation.
- **Cells 2–4:** setup and about 16 GB of downloads. Each checks itself and stops with a clear message if something went wrong; re-running resumes.
- **Cell 5** asks for `my_room_noise.zip` (and `my_voice.zip` first, if `my_voice_copies` is above 0).
- **Cell 7:** listen to the synthetic voices. If they don't say it like you, change the spelling in cell 1.
- **Cell 8** trains, with all output visible.
- **Cell 9** downloads `hey_nexus.onnx`.

**On your own PC:** the bottom of the notebook explains the one-time WSL2 + Jupyter setup. Locally there's no time limit, files stay on disk between runs, and cell 9 can copy the model straight into the assistant's folder.

### 4. Bring the model home

Put `hey_nexus.onnx` in the `wakeword/` folder and restart Nexus. The startup message about "Hey Jarvis" goes away. Check it with the live meter:

```bash
python wakeword_tools.py test
```

Say the wake word at your desk, from across the room, and with music on. Then talk normally, and say "Lexus", "Texas", "hey Alexa" and "Nexus" on its own — those should stay low. Saying just "Nexus" without "hey" doesn't wake it, by design: training treats partial phrases as non-matches, which avoids false wake-ups from TV and conversation.

### 5. Too strict or too jumpy? Retrain

The **penalty** in cell 1 (`false_activation_penalty`) is the main knob: how hard training punishes false wake-ups.

- **Too strict** (misses you, needs a loud voice): lower it. 2000 came out too strict for the first wake word; 1000 is openWakeWord's default; try 500 if 1000 is still sluggish.
- **Too jumpy** (wakes up on its own): raise it, or train the voice verifier (step 6).

Change it, then re-run cells 1, 6 and 8 in the same session. In a new Colab session, run all the cells; cell 8 restores the clips from your Drive checkpoint and goes straight to training. Each new model is also saved to Drive with its penalty in the name, and the previous one is kept, so you can compare. Recorded more of your voice? Upload the new `my_voice.zip` in cell 5 and cell 8 redoes the features to include them.

The training summary prints a **recall** (the share of hard, noisy test clips it caught; aim above about 0.5) and **false positives per hour** (aim under about 0.5). These numbers are a guide; the live meter with your own voice is what counts.

### 6. Teach it your voice (optional)

```bash
python wakeword_tools.py verifier
```

Takes 2 minutes: you say the wake word 6 times and read 3 sentences. It trains a small extra check (`wakeword/hey_nexus_verifier.pkl`) that only lets wake-ups through when it's **your** voice — the most effective way to stop false wake-ups from TV, YouTube and other people. The trade-off: Nexus won't answer anyone else. Delete the file to undo.

### Tuning

At the top of `wakeword.py`:

| Setting | Default | Change it when |
|---|---|---|
| `THRESHOLD` | `0.5` | Raise to `0.6`–`0.7` if it wakes up when it shouldn't; lower to `0.4` if it misses you |
| `PATIENCE` | `2` | Raise to `3` for fewer random wake-ups (needs a slightly longer, clearer "hey nexus") |
| `VAD_THRESHOLD` | `0.5` | Only wake up while someone is actually speaking. Keep it on |
| `AUTO_GAIN` | `True` | Boosts quiet, distant speech for that voice check (steady noise is never boosted). Without it, speech from across the room is often ignored |
| `END_SILENCE` | `0.9` s | Raise if Nexus cuts you off mid-sentence when you pause to think |
| `MIC_DEVICE` | `None` | Set to a microphone's name or number if the default isn't the one you talk into |

The live meter (`wakeword_tools.py test`) scores audio exactly the way Nexus does. Each line shows the wake-word **score**, the **mic** loudness and how much it's being boosted, and the **voice** check. If the score is high but nothing wakes, the voice check is the problem; if the mic level stays around -50 dB while you talk, the microphone is too quiet (see troubleshooting).

---

## Project structure

```text
AIAssistant/
├── assistant.py            # Main entry point: routing, all features, the three run modes
├── chat_window.py          # PySide6 chat window, reminder popup
├── tray.py                 # System tray icon
├── app_info.py             # The assistant's name and wake phrase
├── voice.py                # Whisper (STT) and Piper (TTS)
├── wakeword.py             # "Hey Nexus" listener (openWakeWord)
├── wakeword_tools.py       # Wake word setup, live test meter, room-noise recorder, voice verifier
├── db.py                   # SQLite for reminders
├── reminders.py            # Reminder scheduler (fires the popup via assistant.py)
├── pdf_handler.py          # PDF text extraction and attachment state
├── pdf_rag.py              # Local embeddings and semantic retrieval
├── system_info.py          # Local system statistics (CPU, RAM, disk, etc.)
├── symbolic_math.py        # Symbolic calculus with SymPy
├── models.py               # Which models to use (settings.json) and what each one can do
├── benchmark_tools.py      # Compares tool calling with the router on your PC (speed and accuracy)
├── discover_apps.py        # Scans system for installed apps
├── setup_web_assets.py     # Re-downloads KaTeX, marked and fonts into web/vendor/ (rarely needed)
├── web/
│   ├── chat.html           # The chat page shown inside the window
│   ├── chat.css            # Chat colors, fonts, spacing (edit to restyle)
│   ├── chat.js             # Markdown + math rendering, copy buttons
│   ├── chevron-down.svg    # Arrow on the model dropdowns
│   └── vendor/             # Bundled KaTeX, marked and Google Sans fonts (offline)
├── manual_apps.json        # Manual app overrides (optional)
├── latex_preferences.md    # LaTeX style preferences (optional)
├── apps.json               # Generated app registry (auto-created)
├── assistant.db            # Reminders database (auto-created)
├── chat_history.jsonl      # Conversation log (auto-created)
├── settings.json           # Your model choices (auto-created)
├── chat_images/            # Copies of images you've attached (auto-created)
├── AI_Icon.png             # Tray and window icon
├── voices/                 # Piper voice files (you download these)
├── wakeword/               # hey_nexus.onnx (you train it), training notebook, your recordings, voice verifier
├── logs/                   # Daily log files in tray mode (auto-created)
├── .gitattributes          # Line-ending rules (keeps web/vendor/ byte-exact)
└── requirements.txt
```

### How a message flows

Every message — typed in the window, typed in the terminal, or spoken — goes through the same steps in `assistant.py`:

1. **Utility commands** (`exit`, `reset`, `voice on`...) are handled directly
2. **Attached images** go straight to the vision model (see *Working with images*)
3. **Pure arithmetic** goes to the local calculator
4. **Calculus commands** (`integrate ...`, `diff ...`) go to SymPy
5. **"open/close <app>"** for an installed app runs instantly, without the model
6. **Everything else** goes to the model in **one call that has tools**: it either answers (the answer streams into the window) or calls one or more tools (open app, open website, web search, reminders, PDF, LaTeX, system info), which do the work and reply with a short message. A request with several actions ("open Spotify and remind me to stretch in 30 minutes") gets several tool calls. The model sometimes stops after the first one, so when a message joins requests ("and", "then", a comma) and asks for a kind of action nothing has done yet, Nexus shows the model what's done and lets it call the rest. That's one extra call of about half a second, only for such messages; the log shows it as `[TOOLS] follow-up for reminder: ...`. Tool calls are kept in the conversation, so "now close it" knows what "it" is.

The older **router** (one call to pick an intent, then a second call to answer questions) is still used when thinking mode is on, when a PDF is attached, when the main model can't use tools, or when `settings.json` has `"tool_calling": false`. The log says which path each message took:

```
[TOOLS] qwen3.5:9b chose open_url(url='twitch.com', browser='chrome') in 650ms (read 2400 tokens 0.4s, wrote 25 tokens 0.2s)
[TOOLS] qwen3.5:9b answered directly: first words after 300ms, done in 4.1s (...)
[ROUTER] using the router: thinking mode is on
```

To compare the two on your PC, run `python benchmark_tools.py`: it sends about 30 typical messages to both and prints how often each picked the right action and how long it took. Nothing is opened or changed while it runs.

To add a feature, write a handler function, add one line to `INTENT_HANDLERS`, add a `_tool(...)` entry to `TOOLS` (its description tells the model when to use it), and a rule in the router prompt.

---

## Customization

### Change the language model

Pick it from the **Model** dropdown in the chat window (see *Choosing models*). The default is `qwen3.5:9b`, for images too. You can use a smaller model on weaker hardware:

- `qwen3.5:4b` — about half the size, can see images too, less reliable with several actions in one message
- `llama3.2:3b` — much smaller (~2 GB), runs fine on CPU, less capable at chat (no thinking mode, no images)

`python benchmark_tools.py --model <model>` shows how well another model picks the right actions before you switch to it.

Run `ollama pull <model>` first to download it. The choice is stored in `settings.json`; delete that file to go back to the defaults.

### Change the voice

Download any voice from [huggingface.co/rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices), place the `.onnx` and `.onnx.json` files in `voices/`, then update `PIPER_VOICE_PATH` in `voice.py`.

### Change the hotkey

In `assistant.py`, change `VOICE_HOTKEY = "f9"` to whatever you prefer. Examples: `"f12"`, `"pause"`, `"ctrl+shift+space"`.

### Spoken replies on by default

Voice output is off by default — replies are text only. To have Nexus speak by default, set `VOICE_OUTPUT = True` near the top of `assistant.py`. You can also toggle it any time with the "voice on" / "voice off" commands or from the tray menu.

### Change the chat window's look

All colors, fonts and spacing are variables at the top of `web/chat.css` — for example `--bg` (background), `--label-user` (the "you:" color), `--code-radius` (set to `8px` for rounded code blocks), and `--font-size`. Edit, save, and restart Nexus. No Python changes needed.

The chat uses Google Sans for text and Google Sans Code for code (bundled in `web/vendor/fonts/`, so they work offline). To use a different font, put any installed font's name first in `--font` or `--font-mono`, e.g. `"Inter"` or `"Segoe UI"`. Math always uses KaTeX's own fonts.

### Custom icon

Replace `AI_Icon.png` with your own 256×256 PNG (transparent background, high contrast for visibility at 16×16 in the tray).

### Optional configuration

Nexus includes example config files. To use them, copy and edit:

```bash
copy manual_apps.json.example manual_apps.json
copy latex_preferences.md.example latex_preferences.md
```

Then edit the copies with your own app paths and LaTeX style. Both files are optional — Nexus works without them.

---

## Smaller hardware

If you don't have a GPU or have less than 8 GB VRAM:

- **Use a smaller model**: `ollama pull qwen2.5:3b` and pick it from the **Model** dropdown
- **Use a smaller vision model**: e.g. `ollama pull qwen2.5vl:3b` and pick it from the **Images** dropdown
- **Run Whisper on CPU**: in `voice.py`, set `WHISPER_DEVICE = "cpu"` and `WHISPER_COMPUTE_TYPE = "int8"`
- **Use the smallest Whisper model**: in `voice.py`, set `WHISPER_MODEL_SIZE = "base.en"` (less accurate) or `"tiny.en"` (least accurate, fastest)

Nexus will still work on a midrange laptop with no dedicated GPU — just slower.

---

## Troubleshooting

### "Already running (PID ...). Exiting."

A previous instance is still running. Check your system tray for the Nexus icon and right-click → Quit. If the tray icon isn't visible, open Task Manager → Details, find `python.exe` or `pythonw.exe` with that PID, and end it.

Nexus ignores leftover lock files from a crash automatically (it checks that the PID really is a Python process). If it still refuses to start, delete `%TEMP%\nexus_assistant.lock`.

### Reminder popup doesn't appear

The popup needs Nexus running in tray mode (in text/voice mode, reminders fall back to printed text in the terminal).

### Chat shows plain text instead of formatted replies and math

The bundled libraries in `web/vendor/` are missing — the chat window shows a notice when this happens. Run `python setup_web_assets.py` once and restart Nexus.

### "Embedding failed ... Run: ollama pull nomic-embed-text"

The PDF search model isn't installed. Run `ollama pull nomic-embed-text`, then attach the PDF again.

### "Something went wrong: ..." in the chat

Usually Ollama isn't running. Start it (open the Ollama app, or run `ollama serve`) and try again. The full error is in today's file in `logs/`.

### "Couldn't understand the time"

Nexus uses `dateparser` for natural-language times. It handles most phrasings but occasionally trips on unusual ones. Try rephrasing: "in 30 minutes" instead of "in a half hour"; "tomorrow at 5pm" instead of "five tomorrow."

### "Wake word unavailable" at startup

openWakeWord or its base models are missing. Run `pip install openwakeword` and `python wakeword_tools.py setup`, then restart Nexus. If the message mentions an audio device, check that Windows has a default microphone (Settings → System → Sound → Input), or set `MIC_DEVICE` in `wakeword.py`.

### "Hey Nexus" doesn't respond, or wakes up on its own

Nexus logs every attempt that came close but didn't wake, with the reason. After a day or two of normal use, run:

```bash
python wakeword_tools.py misses
```

It counts wake-ups and near misses, shows why the misses failed (score too low, too brief, or blocked by the voice check), and suggests the setting to change. If most misses scored well under the threshold, the model doesn't recognize the way you say the phrase, and retraining with your own voice is the fix.

To watch live, run `python wakeword_tools.py test`. If your "hey nexus" peaks below the threshold, lower `THRESHOLD` (or move the mic closer); if other sounds cross it, raise `THRESHOLD` or `PATIENCE`, record more room noise and retrain, or train the voice verifier. See **Tuning** in the wake word training section.

### "Hey Nexus" only works up close, or not with the laptop's microphone

Most of this is the microphone's level and distance:

- **Turn the mic up.** Settings → System → Sound → your microphone → **Input volume** 90–100. For more, open the classic Sound Control Panel (Settings → System → Sound → **More sound settings** → **Recording** tab → your mic → **Properties** → **Levels**) and raise **Microphone Boost** to +10 or +20 dB if it's there.
- **Check it on the meter.** Speaking normally from where you'll sit, the `mic` column should read about -35 dB or louder. Around -50 dB is too quiet to work reliably.
- **Distance is hard for a laptop mic.** Smart speakers use several microphones to hear across a room. From 5–6 feet, a laptop's built-in mic works only in a quiet room with the boost on; a USB conference microphone ("speakerphone" style, made for picking up a room) makes far-away use reliable.
- **Retrain for the mic you'll use.** If you mostly talk to the laptop mic from a distance, record room noise with that mic (`python wakeword_tools.py noise 20` with the earphones unplugged) and retrain.

Nexus follows Windows' default microphone: plug or unplug earphones and it switches within a few seconds (the log says `[WAKE] microphone: ...`). This needs `pycaw` (`pip install pycaw`). Without it, Nexus still recovers when a mic stops working, but doesn't notice a newly plugged-in one.

### Voice transcription is inaccurate

Edit `voice.py` and change `WHISPER_MODEL_SIZE = "small.en"` to `"medium.en"`. Larger model, more accurate, slower.

### Apps in `apps.json` don't launch

The discovery script can't perfectly detect every installer's quirks. Add the app to `manual_apps.json` with the correct path:

```json
{
  "appname": {
    "type": "exe",
    "path": "C:\\Full\\Path\\To\\app.exe",
    "args": []
  }
}
```

Some apps need to launch with admin rights (RustDesk's GUI, for instance). Add `"elevated": true` to the entry.

### Thinking-mode answers get cut off or seem to forget the PDF

Reasoning takes up room in the model's context window. If answers stop mid-way with thinking mode on — especially for PDF questions — raise Ollama's context length: set the environment variable `OLLAMA_CONTEXT_LENGTH` to `8192` (or `16384` if you have VRAM to spare) and restart Ollama. `ollama ps` shows the current context size.

### "... can't see images — pick a model marked 👁"

Neither the **Model** nor the **Images** dropdown has a model that can see. Pick one marked 👁 (such as `qwen3.5:9b`), or pull one: `ollama pull qwen3.5:9b`. If no models show 👁 at all, Ollama may not be running.

### An answer about an image is wrong

Small vision models misread some images, especially diagrams. Try a sharper or tighter-cropped image, or correct the misreading in a follow-up message. For transcriptions, compare against the image — a wrong subscript or sign is the most common slip.

### Image answers stop mid-way

Images take about 1,000 tokens of the model's context window. Raise `OLLAMA_CONTEXT_LENGTH` to `8192` as described above, and make sure the **Images** model is an `-instruct` one, not a thinking one.

### Commands take a few seconds

Every command that isn't instant (arithmetic, calculus, and "open/close <app>" for installed apps are) goes to the model, which picks a tool (or, in router mode, an intent). The log shows where its time went, for example:

```
[TOOLS] qwen3.5:9b chose open_url(url='twitch.com', browser='chrome') in 4200ms (load 3.1s, read 1850 tokens 0.9s, wrote 25 tokens 0.2s)
```

- **`load` of several seconds:** the model wasn't in the GPU yet, so Ollama loaded it. Nexus never loads it ahead of time, so the GPU stays free for other things until you ask something. How long Ollama keeps it loaded after a request is Ollama's own setting: the `OLLAMA_KEEP_ALIVE` environment variable (default 5 minutes; for example `30m`).
- **The first request after starting the PC can take a minute or more**, because the model is read from disk into the GPU while Windows is still busy starting up. The status line says "Loading qwen3.5:9b into the GPU" while that happens, and Nexus waits for it (up to 5 minutes) instead of giving up. Requests after that are quick. If it's always slow, check that Ollama's models are on an SSD (they're in `C:\Users\<you>\.ollama\models` unless `OLLAMA_MODELS` says otherwise).
- **`read` of about a second:** the instructions and tool list plus your list of installed apps (and, with tool calling, the recent conversation). Ollama reuses this work when the start of the prompt is the same as last time, so it's usually much less after the first message. Fewer apps in `apps.json` means a shorter prompt.
- **`wrote`:** usually a fraction of a second.

### LLM responses are very slow

First call after Nexus sits idle is slow because the model has to load into VRAM. Subsequent calls are fast. Set `OLLAMA_KEEP_ALIVE=2h` in your environment to keep it loaded longer.

If responses are consistently slow even after warmup, the model is probably running on CPU because VRAM is full. Close other GPU-heavy applications (browsers with hardware acceleration count), or run `ollama ps` to see the model's status.

---

## Privacy

Everything runs locally:

- The language model runs through Ollama on your machine
- Speech recognition uses Whisper locally
- Text-to-speech uses Piper locally
- Reminders are stored in a local SQLite file
- Conversation history is in a local file
- Images you attach are read by the local vision model; copies are kept in `chat_images/` so the chat history can show them. Delete that folder any time.
- With the wake word on, the microphone is open all the time, but the audio is only scored locally for "Hey Nexus" and thrown away — nothing is recorded or saved until after the wake word. Say `wake word off` to close the mic except while you hold F9.

The only network connections Nexus makes are:
- To `127.0.0.1:11434` (Ollama, on your own machine) — never leaves your machine
- The initial download of the model and Whisper model files from their respective servers (one-time)

Two things involve the internet only when you ask for them:
- **Web search** opens a search page in your browser — the same as typing the search yourself. Nexus doesn't call any search API.
- **`setup_web_assets.py`** downloads KaTeX and marked from the npm registry — only if you run it. Both are already bundled, so normally you never will.

The chat window loads nothing from the internet; markdown and math are rendered by the bundled libraries.

If you ever add the optional calendar integration (not included by default), that would change — Google Calendar or Outlook events would go through their servers. Currently no such integration exists in this codebase.

---

## License

Add your preferred license here (MIT is a reasonable default for personal projects).

---

## Acknowledgments

Nexus is built on top of excellent open-source projects:

- [Ollama](https://ollama.com) for local LLM hosting
- [Qwen](https://github.com/QwenLM/Qwen3) for the language model, and [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) for the vision model
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for speech recognition
- [Piper](https://github.com/rhasspy/piper) for text-to-speech
- [PySide6](https://wiki.qt.io/Qt_for_Python) for the GUI
- [KaTeX](https://katex.org) for math rendering
- [Google Sans and Google Sans Code](https://fonts.google.com) (SIL Open Font License, via [Fontsource](https://fontsource.org)) for the chat window's text and code
- [marked](https://marked.js.org) for markdown rendering
- [SymPy](https://www.sympy.org) for symbolic calculus
- [pdfplumber](https://github.com/jsvine/pdfplumber) for PDF text extraction
- [openWakeWord](https://github.com/dscripka/openWakeWord) for the "Hey Nexus" wake word, with Silero VAD; the training notebook builds on its automatic training notebook and the Colab fixes in [PR #359](https://github.com/dscripka/openWakeWord/pull/359)
