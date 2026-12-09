# Home AI runbook

Day-to-day operation and fixes. The reasoning behind each decision is in
`ROUTING_GUIDE.md`.

## Install on a new machine

```bash
git clone <this repo> ~/src/homeai && cd ~/src/homeai
./install.sh --dry-run     # assess the machine and list every action
./install.sh --sudo        # install, including the Ollama VRAM guard and Jarvis as a system unit (sandbox enforced)
```

The installer aborts, listing every reason, if the machine cannot run a home
AI. Minimum requirements (from `homeai/install/assess.py`):

| | GPU tier | CPU-only tier (slow, unmeasured) |
|---|---|---|
| GPU VRAM | 6.5 GB (8K context) / 7.5 GB (16K) | — |
| RAM | 8 GB | 16 GB |
| CPU threads | 4 (8 for whisper small.en) | 8 |
| Disk | 15 GB free | 15 GB free |

You also need a microphone and a speaker, Python 3.12+, git, curl, cmake, a
C++ compiler, Ollama and ZeroClaw. The installer prints how to install
anything that is missing.

Re-running is safe. The installer only appends to an existing ZeroClaw config,
never overwrites a persona file or a `.env` value you changed, and backs up
anything it replaces as `*.bak.<epoch>`. On a new machine the voice agent is
named `jarvis`; on the original box it is `local` (`HOMEAI_AGENT_NAME` in
`.env`).

## Everyday commands

| Task | Command |
|---|---|
| Status | `systemctl status homeai` |
| Logs | `journalctl -u homeai -f` |
| Restart after a code change | `systemctl restart homeai` |
| Which layout (system or user unit) | `ls /etc/systemd/system/homeai.service` present = system unit (since 2026-11-09, SANDBOX_PLAN); everything else (zeroclaw, llama-server, ComfyUI, avatar) stays `--user` |
| Back to the user unit | `sudo tools/install_system_service.sh --undo` (and again without `--undo` to return) |
| Check the sandbox is enforced | `sudo tools/probe_sandbox.sh`, or `awk '$5=="/"{print $6}' /proc/$(systemctl show -p MainPID --value homeai)/mountinfo` starts with `ro` |
| Check config and dependencies | `set -a; . ./.env; set +a; .venv/bin/python -m homeai.daemon --check` |
| What is loaded on the GPU | `ollama ps` (expect the voice model, `qwen35-voice` since 2026-11-10, `100% GPU`, `Forever`) |
| Recent conversations | `tail ~/.local/share/homeai/transcript.jsonl` |
| Which voice model Jarvis uses | `.venv/bin/python -m homeai.voice_model` (read from ZeroClaw's config, the one place it is set) |
| Switch the voice model | `.venv/bin/python tools/switch_voice_model.py <model> [--dry-run]`: checks num_ctx 16384 and that Jarvis is idle, backs up `~/.zeroclaw/config.toml`, restarts ZeroClaw, reloads the model on the GPU, sets `reasoning_effort = "medium"` for a model that can think, rolls back if ZeroClaw fails. Back to the old one: `tools/switch_voice_model.py llama31-voice` |
| Talk to the voice agent without a mic | `zeroclaw agent -a "$HOMEAI_AGENT_NAME" -m "..."` |

## Talking to Jarvis

- "Hey Jarvis, …" asks a question.
- Saying "Hey Jarvis" while it is speaking interrupts it. Then "stop",
  "quiet" or "I'm not talking to you" ends the turn without a lookup.
- If a reply ends with a question, just answer; no wake word is needed.
- Long answers stop at about 110 words and ask "Want me to keep going?".
  "Yes" or "go on" continues; "no" or silence drops it.
- "Hey Jarvis, record my wake word" / "record the wake word for Ani": Jarvis
  asks for "hey jeeves" 30 times in different styles, then 6 sound-alikes,
  each answered without the wake word. "Stop" ends it; asking again carries
  on (max 100 per person). Clips: `~/.local/share/homeai/wake-recordings/`
  (local only; delete a person's folder to remove them).
- Reminders and messages (homeai/reminders.py, plans/REMINDERS_PLAN.md):
  - "Remind me at 4 to call the dentist" / "remind Ani in 20 minutes to feed the cat": at that time Jarvis
    says it on his own speaker, at a quiet moment (not while talking, 20 s after a turn, not in art mode,
    not in `HOMEAI_DOORBELL_QUIET_HOURS`). "Got it" / "thanks" in the follow-up acknowledges it. Without
    that, he says it once more the next time he hears that person (within 12 h).
  - "Tell Ani dinner's at 6": read to Ani after her next answer, only if voice ID is sure: score ≥ 0.55,
    margin ≥ 0.15 (`HOMEAI_REMINDER_SCORE` / `_MARGIN`). Below that: "I have a message for Ani", at most
    hourly. "Tell Adam privately …" is only read on "read my messages".
  - "What reminders do I have", "cancel the dentist reminder", "did Ani get my message".
  - Only enrolled voices can receive ("remember my voice as Ani"). "At 4" means 4 pm: the next 4:00
    between 07:00 and 21:59; say "am" to mean the morning. Jarvis always reads the time back.
  - Store: `~/.local/share/homeai/reminders.json` (local; delivered items kept 7 days). Delete the file
    with Jarvis stopped to clear everything. Off: `HOMEAI_REMINDERS=0`.

## Tuning (`.env`, then restart)

| Variable | Default | Effect |
|---|---|---|
| `HOMEAI_SPOKEN_BUDGET_WORDS` | 180 | Words before "keep going?"; 0 disables |
| `HOMEAI_AGENT_STYLE_HINT` | built in | Guidance sent with every request; `off` disables |
| `HOMEAI_WAKE_THRESHOLD` | 0.5 | Raise it if Jarvis wakes by mistake |
| `HOMEAI_AGENT_NAME` | local | ZeroClaw agent used for voice |
| `HOMEAI_AGENT_TIMEOUT` | 45 | Seconds before giving up on the agent |
| `HOMEAI_AVATAR` | 1 | Publish state/captions/visemes for the avatar window on `$XDG_RUNTIME_DIR/homeai/events.sock`; 0 = no socket |
| `HOMEAI_TTS_ENGINE` | subprocess | `inprocess` loads Piper once: first audio ~25 ms instead of ~0.5 s, and lip-sync timings |
| `HOMEAI_AVATAR_LAG_MS` | 70 | Output latency added to viseme times (in-process engine) |
| `HOMEAI_AVATAR_SLEEP_MIN` | 5 | Idle minutes before the sphere dims to "sleep"; 0 = never |
| `HOMEAI_AVATAR_QUIET_HOURS` | (empty) | e.g. `22:00-07:00`: in this window the sphere sleeps 30 s after any activity |

Try the avatar feed without the daemon: `.venv/bin/python
tools/avatar/avatar_demo.py --engine inprocess --text "Hello Adam."` (report in
`~/homeai-bench/avatar_demo-*.json`).

The persona lives in `~/.zeroclaw/agents/<agent>/workspace/SOUL.md`. The
shipped copy is `deploy/zeroclaw/SOUL.md`. After editing it, measure with
`tools/bench_conversation.py`; don't judge from one conversation.

## When something goes wrong

| Symptom | Check | Usual fix |
|---|---|---|
| Never wakes | Logs show `wake detector`? The right mic? | `HOMEAI_INPUT_DEVICE`, or lower the wake threshold |
| Jarvis not responding, no wake at all | Logs show `microphone silent` or `microphone stalled, giving up`? The watchdog reopens a silent mic after 5 s, three tries, then exits so systemd restarts it | If restarts hit the limit (5 in 5 min), replug the webcam, then `sudo systemctl reset-failed homeai` and `systemctl start homeai` |
| Wakes, then "Something went wrong" | `journalctl -u homeai -n 50` | `ollama ps`: the model isn't loaded. `ollama run $(.venv/bin/python -m homeai.voice_model) ""` |
| Slow replies (over 5 s) | `ollama ps` shows a CPU % | Something else is using the VRAM (the coder's llama-server); see below |
| Repeats itself or recites lists | `tools/inspect_zc_memory.py`, `tools/probe_agent_prompt.py`, `tools/eval_repeat_followup.py`; journal "dropped N sentence(s) repeating" | Make sure `memory_recall` is not in the voice profile's `allowed_tools`. Restated sentences are filtered (`dialogue.drop_repeated_sentences`, `REPEAT_OVERLAP` 0.6); "say that again" bypasses it |
| Box froze, out of memory | `systemctl show ollama -p Environment` | Install `deploy/ollama-vram-guard.conf` (`OLLAMA_MAX_LOADED_MODELS=1`) |
| Service won't start: preflight | `.venv/bin/python -m homeai.daemon --check` | Fix each listed problem |

**Ollama on the LAN (2026-11-02, for app development).** Drop-in
`/etc/systemd/system/ollama.service.d/lan.conf` sets `OLLAMA_HOST=0.0.0.0:11434`.
Ollama has no authentication: anyone on the network can use the GPU, and a big
model they load evicts the voice model (`OLLAMA_MAX_LOADED_MODELS=1`). Check with
`ss -ltn | grep 11434`. Undo: `sudo rm` the file, `daemon-reload`, restart ollama.
Any Ollama restart unloads the voice model; warm it with
`curl -s localhost:11434/api/generate -d "{\"model\":\"$(.venv/bin/python -m homeai.voice_model)\",\"keep_alive\":-1}"`.
The memory helper (CPU) also evicts it while it runs; afterwards the worker
unloads the helper and re-pins the voice model (`HOMEAI_LTM_RESTORE_MODEL`,
empty to skip). Which tools the agent called: `~/.zeroclaw/data/state/runtime-trace.jsonl`.

## Coding mode (the coder gets the whole GPU)

The coder is the preset named in `~/.config/llm-preset` (`qwen36` =
Qwen3.6-35B-A3B since 2026-11-11; `qwen` = qwen3-coder-30b). With the voice
model (7.0 GB) it does not fit the 21.4 GB card, so beside Jarvis llm-serve.sh
keeps 22 expert layers on the CPU (~46 tok/s). To change coder:
`echo qwen > ~/.config/llm-preset && systemctl --user restart llama-server`.

```bash
homeai-mode coding    # Jarvis off, qwen36 at ~83 tok/s (measured), ~7 s to switch
zc                    # code with ZeroClaw's builder agent, or use `hermes`
homeai-mode voice     # Jarvis back, ~9 s to switch
homeai-mode status
```

- Both `zc` (ZeroClaw builder) and Hermes use the same llama-server, so both
  get the speed-up.
- Coding mode's KV cache and CPU expert layers default to the measured best
  for the preset (`CODING_DEFAULTS` in homeai/gpu_mode.py): qwen36 q8_0 + 6;
  qwen q4_0 + 0 (~131 tok/s). `--kv` / `--cpu-moe` override. An unlisted
  preset gets qwen36's values, since too little offload fails to load.
- `--ctx N` changes the context window (default 65536). Larger contexts are
  unmeasured and may need `--cpu-moe` to fit.
- If the coder fails to start, the switch rolls back to voice mode.
- Coding mode does not survive a reboot. The machine always comes back in
  voice mode.

Tool-call limits for the builder agent (`[runtime_profiles.heavy_duty]` in
`~/.zeroclaw/config.toml`):
- 100 tool calls per request.
- No hourly action cap. ZeroClaw's default was 20 per hour, which stopped
  long tasks with "Rate limit exceeded".
- 600 s shell timeout. The default was 60 s.

Verify with `tools/probe_tool_cap.py --steps 40`. Hermes has its own limit:
500 turns.

## Art mode (ComfyUI gets the coder's place)

```bash
homeai-mode art       # coder stopped, ComfyUI on 127.0.0.1:8188, Jarvis stays on (~6.5 s)
homeai-mode voice     # ComfyUI stopped, coder back (~7 s warm, ~27 s cold)
```

- Measured 2026-11-07 with `tools/art/mode_cycle_live.py --cycles 2`: Jarvis
  listening throughout, nothing left behind.
- ComfyUI runs as the transient unit `homeai-comfyui.service`, capped at 24 GB
  RAM with no swap. A reboot forgets it and comes back in voice mode. Logs:
  `journalctl --user -u homeai-comfyui`.
- Refused while the coder is answering someone, and from coding mode (switch
  to voice first). If ComfyUI does not answer within 180 s, it rolls back to
  voice mode.
- One switch at a time (lock `/run/user/<uid>/homeai/mode.lock`): if a switch
  is running, `homeai-mode` refuses at once ("another mode switch is already
  running"); a voice request waits up to 120 s for it, then does its own.
- **Typing** (2026-11-12): the features window has a box at the bottom. Type
  what you'd say ("a red dragon", "make it blue", "undo", "pick 2") and press
  Enter (Esc clears, Ctrl+V pastes). It works only in art mode, with the
  session owner's rules, and only ever changes the picture. The reply shows
  above the box, not spoken. Journal: `typed:` / `typed art:` lines.
  Headless check of the viewer: `.venv/bin/python tools/art/probe_viewer_smoke.py`.
- The art tools in `tools/art/` start their own ComfyUI on the same port, so
  run them in voice mode, not art mode.
- If pictures stop finishing while ComfyUI still answers, its job thread has
  probably died: `homeai-mode voice && homeai-mode art` restarts it. Check with
  `tools/art/comfy_client_live.py` (from voice mode).

### Drawing by voice

- "Hey Jarvis, art mode" (or "let's draw") switches to art mode and opens a
  separate picture window; the avatar keeps running. "Hey Jarvis, draw a ..."
  or "make a picture of ..." switches and starts drawing in one go.
- Outside art mode only those sentences are taken, so "make me a sandwich" still
  goes to Jarvis. In art mode, house talk ("turn off the lights") still works.
- In art mode: "make it night time", "again", "give me four", "the second one",
  "go back", "keep that", "what prompt made this", "cancel that".
  Also: "clear" / "start over" (new picture), "go to the last image" / "the previous one" (back one),
  "create 4" (four options), "agin" (again).
  Looking back (F7): "show me the last four" (up to 8 pictures from this session, numbered; say a number to
  pick one, even from an earlier picture), "compare" (before and now side by side), "compare two and four",
  "upscale it" / "print size" (a 2x copy, ~3 s, saved as `<project>-<node>-2x.png`; the original stays
  current), "save that as Ember" (`~/Pictures/homeai/<person>/ember.png`, `ember-2.png` if taken).
  Every saved picture has a `.json` beside it with the prompt, seed and model.
- The other-voice split (S1) is **off** since 2026-11-13 (`HOMEAI_ART_SPLIT=1` turns it on): it cut Adam's own
  last word on most sentences. Until 2026-11-20 (`HOMEAI_ART_KEEP_CLIPS_UNTIL`) an adult owner's art-mode
  recordings are kept in `~/.local/share/homeai/art-clips/<person>/` (wav + json with what was heard and the
  speaker scores), each deleted 7 days after it was made. Never a child's session. They may contain other
  household voices. The upscaler is
  `RealESRGAN_x2plus.pth` in ComfyUI's `models/upscale_models` (sha256 49fafd45...6abb).
  "I'm done drawing" goes back to voice mode (~25 s for the coder to reload,
  in the background). 20 minutes with nothing said or drawing does the same.
- In art mode Jarvis waits for 2.5 s of quiet before deciding you've finished
  (0.7 s otherwise), and listens for up to 90 s (`HOMEAI_LONG_SILENCE_S`,
  `HOMEAI_LONG_MAX_UTTERANCE_S`). "That's it, go ahead" at the end is ignored.
- The picture is described by lettered features (A, B, C...) shown in a second
  window; "make the dragon red" rewrites the dragon's letter, "remove C" drops one,
  "change B to a knight" works by letter. A complaint ("it has two heads") draws four
  new tries, numbered in the picture window: "the second one", "image three" or
  "option 3" picks. Questions ("what is that in his hand?") never change the picture.
- Before a picture is shown, Jarvis's own voice model (it sees; since 2026-11-18,
  was minicpm-v) checks what the features promise: heads, riders, people, sword
  blades, a chimera's goat's head and snake tail, and for anything else its own
  yes/no questions. A wrong picture is redrawn with a new seed (up to 3 times, the
  window says "Checking..." then "Redrawing: ..."); from the second failure the
  failing feature is reworded first ("Trying other words for it."). If none pass,
  the last try is shown ("Best I could do: 2 sword blades"). ~0.9 s a question,
  no model swap. `HOMEAI_ART_CHECK=0` turns checking and rewording off.
- The features stay as said; the prompt says names klein9 gets wrong as what they
  look like (`homeai/art/wording.py`: chimera, one katana or sword). Rewrites that
  fixed a feature are remembered in `~/.local/share/homeai/art/wording.json`; delete
  a line (or the file) to forget one.
- Numbered options (after a complaint, or "give me four"): a wrong option is not
  redrawn while another may be right; its thumbnail says what is wrong ("2: 2 heads")
  and the window moves to the first right one, unless the person already picked.
  Only if every option is wrong is the last one redrawn.
- Every finished picture is saved to `~/Pictures/homeai/<name>/<project>-<node>.png`
  (`guest/` for voices Jarvis doesn't know) with a `.json` beside it: the features,
  the prompt, seed, model and who asked
  (the folder must exist: the service can only write there if it does).
  Projects live in `~/.local/share/homeai/art/projects/`.
- Everyone can draw. Registered adults (`HOMEAI_ART_ADULTS`, default `Adam`,
  comma-separated) have no limits. Registered kids and any voice Jarvis doesn't
  know draw under kid rules: requests or specs with sex, nudity, gore, drugs or
  hate words are refused with "Let's draw something else", and every picture is
  steered "family-friendly" (people "fully clothed"). Swords, dragons and monsters
  are fine. The steering words go into the prompt only, not the features list
  ("what prompt made this" shows them). Finished pictures aren't checked by a
  classifier yet.
- The person who started art mode is the audience. While they draw, a voice that
  is confidently someone else is ignored (logged as `art: ignoring another voice`;
  house talk still reaches Jarvis), and a voice Jarvis can't tell apart from them
  counts as them. A session started by an unknown voice is a guest session under
  kid rules. When someone else talks into the same recording, their words are
  dropped (logged as `art: another voice in Adam's recording: kept ..., dropped ...`;
  ~0.3 s per check, plus ~1 s more when a recording is mixed).
  `HOMEAI_ART_VOICE=0` turns all of this off.
- The window is the transient unit `homeai-art-viewer`; close it with Esc or q,
  or `systemctl --user stop homeai-art-viewer`. Logs: `journalctl --user | grep "art:"`.
- Live check (types sentences, no mic): `tools/art/art_voice_live.py`.
- Glossary (names klein draws wrong, said as what they look like): data in
  `homeai/art/glossary.json`. A question fails pictures only once measured on
  ≥30 pictures labelled by eye (`tools/art/probe_vision_parts.py`); one with
  fewer is skipped with a `glossary: ... not asked` warning.
- Review queue: `~/.local/share/homeai/art/review/` (complaints, "Best I could
  do" pictures, 1 in 10 passes, practice candidates; capped at 2000).
  `tools/art/report_review.py` makes a sheet + labels.json; `--apply` moves
  labelled items to `done/` and writes checker labels.
- Practice nights: `tools/art/practice.py --until 06:30` (topics in
  `homeai/art/practice_topics.json`). Starts only if nobody spoke to Jarvis for
  5 min; stops before the next picture on any `heard:`; goes back to voice mode
  unless Jarvis entered art mode for someone (`art: entered for ...`). Results
  in `~/homeai-bench/practice-<time>/`, history in
  `~/.local/share/homeai/art/practice-history.json`. Nightly 01:00-06:30 via
  the user timer `homeai-art-practice.timer` (Adam, 2026-11-19); install or
  remove with `tools/art/install_practice_timer.sh [--uninstall]`; logs
  `journalctl --user -u homeai-art-practice`. Stopping it (SIGINT) still
  brings voice mode back.

## False wakes ("it answered and nobody said Jarvis")

A wake word alone isn't enough. Whisper must also hear "Jarvis" (or a close
mishearing such as Jervis or Jarvan) in the 2 s before the trigger plus the
utterance. Otherwise Jarvis stays silent and logs:

    unverified wake (score 0.937): Whisper heard "...", no wake word - ignoring

```bash
journalctl -u homeai | grep -E "wake word detected|unverified|heard:"
```
- `transcript.jsonl` verdicts include `unverified`, `wake-only`,
  `pleasantry` and `closing`.
- A thank-you ends a conversation; it doesn't start one. Within 5 minutes
  of an exchange, "thank you" or "bye" goes to the model with a
  one-sentence hint (`daemon.CLOSING_HINT`). The reply is then cut to its
  first sentence (`dialogue.one_sentence`) and never opens a follow-up
  window. If the reply is empty, fails, or is only a question, the canned
  "You're welcome." / "Bye for now." is used. A thank-you out of nowhere,
  "okay" on its own, or Whisper noise ("thanks for watching") gets silence.
- Replies that narrate the model's reasoning ("no need to call a tool
  function…") are discarded and retried.
- To turn the check off: `HOMEAI_WAKE_VERIFY=0` in `.env`. Pre-roll
  length: `HOMEAI_WAKE_PREROLL_S` (default 2.0).
- If real wakes are rejected, add the misheard word to
  `tests/test_wake_verify.py` and check it with
  `tools/wake_word_similarity.py WORD`.

## Away mode (events and alerts only; plans/SECURITY_MODE_PLAN.md)
- Set a PIN once: `.venv/bin/python -m homeai.away set-pin` (stored hashed, 0600, in
  `~/.config/homeai/away_pin.json`).
- Arm: Adam says "I'm leaving" / "away mode on" (voice ID must say Adam). "Away mode in 2 minutes." If an Echo
  motion sensor is on in another room: "Someone still seems to be home: motion in …"; "arm it anyway" arms.
  `HOMEAI_AWAY_HERE` names Jarvis's own room, which that check ignores. During the 2 minutes, "I'm home" from
  Adam cancels.
- Armed: any voice at Jarvis gets only "Away mode is on. Say the PIN." Disarm needs Adam's voice AND the PIN.
  Two wrong PINs alert and lock PIN entry for 5 min. Status: "is away mode on".
- Alerts go to `home.notify_phones`, which today reaches **0 phones** until the HA companion app is installed
  (plan decision 1), so for now alerts are logged only: `journalctl -u homeai | grep 'AWAY ALERT'`.
  - Two different rooms within 2 min, smoke, CO or glass: an alert.
  - The front door or a voice: a request for the PIN, then an alert after 60 s.
- Records nothing (that needs the notice + lawyer gate). State in `~/.local/share/homeai/away.json` survives a
  restart. Off entirely: `HOMEAI_AWAY=0`.
- Unverified: how reliably the Echo motion sensors see people (plan step 0a: walk each room). On 2026-12-06 all
  5 had last changed at the same moment on 12-04.

## Phone app (plans/ANDROID_APP_V1_PLAN.md)

```
phone app ──wss──> website ALB (TLS, ACM cert) ──> nginx :80 + homeai-relay on the EC2 <──wss, outbound── homeai-remote ──> Jarvis
           └────────── Noise NK end to end: the EC2 sees only sealed frames ──────────┘
```
Nothing at home listens on the network: `homeai-remote` dials out. Jarvis's side is a unix socket
(`$XDG_RUNTIME_DIR/homeai/text.sock`, same uid only), answered by `handle_text` with the house read-only.

| Task | Command |
|---|---|
| Give someone a login (needs a recognised voice) | `bin/homeai-user set-password adam` |
| Pair a phone (QR in the terminal; holds no secret) | `bin/homeai-user pair adam` |
| Install the gateway (once, sudo) | `sudo tools/remote/install_gateway.sh` |
| Put the relay on the EC2 (ACM cert on the ALB, DNS alias, nginx, unit) | `tools/remote/deploy_relay.sh` (`--dry-run` shows it; needs `~/adam.id_ed25519` loaded in the desktop agent: `SSH_AUTH_SOCK=/run/user/1000/gcr/ssh ssh-add ~/adam.id_ed25519`) |
| Is the live path up? (no login; handshake + pings) | `.venv/bin/python tools/remote/probe_live_relay.py` |
| Face frame rate on the phone (debug app, phone on USB, unlocked) | `.venv/bin/python tools/remote/probe_phone_avatar.py` |
| Hold-to-talk end to end on the phone (probe mode: never the agent) | `.venv/bin/python tools/remote/probe_phone_talk.py` |
| What Jarvis hears in a recording, raw vs the app's AAC (probe mode) | `.venv/bin/python tools/remote/probe_talk_transcript.py --text "..."` |
| Voice vs mouth on the phone | `.venv/bin/python tools/remote/probe_phone_sync.py` |
| Gateway log | `journalctl -u homeai-remote -f` |
| Relay log (counts only) | `ssh ec2-user@3.14.8.82 journalctl -u homeai-relay -n 50` |
| Lost phone | `bin/homeai-user devices adam`, then `bin/homeai-user revoke <device>` |
| Build/install the app | in `~/src/homeai-android`: `./gradlew :app:assembleDebug && adb install -r app/build/outputs/apk/debug/app-debug.apk` |
| Refresh Jarvis's face in the app | `.venv/bin/python tools/avatar/export_web.py ~/src/homeai-android/app/src/main/assets/avatar`, rebuild |
| Prove the app's link code against the real relay/gateway | `.venv/bin/python tools/remote/probe_kotlin_link.py --piper` |
| Prove the phone face draws like the desktop | `.venv/bin/python tools/avatar/golden_web.py [--current]` |

Keys live in `~/.config/homeai/remote/` (700/600): `noise_static` (losing it means re-pairing phones),
`relay_key` (the EC2 holds only its sha256: `python -m homeai.remote.gateway relay-key`), `relay_url`.
Only admins can chat in v1 (the agent's tools are not yet limited per role); others can log in but get `forbidden`.

| Symptom | Cause / fix |
|---|---|
| App says "Home is offline" | `homeai-remote` down or can't reach the relay: `systemctl status homeai-remote`; "HTTP 401" in its log = relay key sha256 on the EC2 doesn't match |
| App can't connect at all | relay or nginx on the EC2: `curl -I https://jarvis.wosotowsky.org/app` should give 400/426, not a timeout. 403 = arrived over plain HTTP |
| wosotowsky.org answers 404 after touching nginx | a conf.d block became port 80's default: the website's `listen 80` lines need `default_server` (backup in `/root/nginx.conf.before-homeai-relay`) |
| Gateway log "relay link down: gaierror" right after a DNS change | this box cached "no such name": `resolvectl flush-caches` |
| Replies but no voice | ffmpeg missing or failed (gateway log "opus encoding failed"); the face still moves without sound |
| "Your login can't chat with me yet" | not an admin (v1 rule) |
| "(I didn't catch that)" after holding the mic | nothing but noise was heard (`app audio (...): nothing heard` in Jarvis's log); recordings are never saved |
| A place or name keeps being misheard | add it to `HOMEAI_WHISPER_PROMPT` in `.env` (comma list), check with `.venv/bin/python tools/bench_whisper_prompt.py` (names right, silence still empty), restart homeai |
| A reply's facts look wrong (weather, timers, door...) | `.venv/bin/python tools/inspect_tool_calls.py` lines each recent turn up with what our tools returned (`~/.local/share/homeai/tool-calls.jsonl`, 0600, 5 MB + one old file; Home Assistant's own tools aren't in it). Live check: `tools/probe_tool_audit.py` |
| "Sorry, something went wrong" with `invalid semantic completion` in Jarvis's log | the model left its reply empty (all in reasoning). `~/.zeroclaw/config.toml` has the no-thinking fallback `custom.voice_plain`; check it's still there, then measure with `.venv/bin/python tools/bench_tool_followup.py` |

## Status update

"Hey Jarvis, status update" (or "what did I miss", "catch me up"). For an
admin (`HOMEAI_STATUS_ADMINS`, default Adam):
- voice profiles created since your last update (the first time: the last week);
- doorbell rings and motion since your last update, at most the last 24 hours,
  read from Home Assistant's history, so alerts while Jarvis was down count;
- failed remote-app logins since your last update, by name (tries while
  locked count too), which logins are locked and until when, and tries with a
  name that has no login. Read from `auth.audit`; a database failure is said
  ("I couldn't check the app logins") and reported again next time. The 4th
  wrong password in a row locks a login for an hour (`bin/homeai-user list`
  shows `locked_until`; `set-password` clears it). Tries with unknown names are
  counted per name in `auth.audit`, so a restart forgets nothing;
- the weather. Anyone else gets only the weather.
The answer is built without the model (~0.8 s). "Last update" is per person in
`~/.local/share/homeai/status_update.json`, moved on only after a complete update.
Check what it would say, without moving that time: `tools/probe_status_update.py`.

**Routines fail and "DNS server refused query" (Wi-Fi lost, 2026-11-17).** At 04:31:57 the
kernel logged `wlp9s0: Connection to AP ... lost` (MT7925, driver mt7925e, SSID `bednarz`).
NetworkManager failed the connection with `ssid-not-found` and then logged nothing for 5 h 40 min,
until a reboot at 10:12. Alexa's routine buttons went `unavailable`, so "all clear" (06:34) and
"red alert" (10:09) didn't run. Jarvis now says "I can't reach Alexa right now" instead of
"All clear.". Check with `nmcli -t d` and `journalctl -u NetworkManager`. Without a reboot, try
`nmcli c up bednarz` (unverified). Adding a nameserver to `/etc/resolv.conf` can't help with no link,
and the file lives in /run anyway.
**Wi-Fi watchdog** (`tools/net/wifi_watchdog.py`): a root timer, run every minute. If the gateway is
silent for 3 min it reconnects; 3 min later it reloads `mt7925e`; then it reconnects every 10 min
and reloads at most hourly. Install or update: `sudo tools/net/install_wifi_watchdog.sh` (copies it
root-owned to /usr/local/lib/homeai). Undo: `... --remove`. Logs: `journalctl -u homeai-wifi-watchdog`.
Fixed outages go to `/var/lib/homeai-wifi-watchdog/events.jsonl`, and Adam's status update
reports them ("My Wi-Fi dropped at 4:32 am for six minutes; reconnecting fixed it.").

**Wi-Fi card locked up (2026-12-04).** At 03:02 the MT7925 firmware stopped answering (kernel:
`mt7925e ... driver own failed`, `chip reset failed`). Driver reloads failed (`probe ... error -5`),
`nmcli` said "No Wi-Fi device found", and only a reboot fixed it. Restarting dnsmasq, resolved or bind9
does nothing here: DNS isn't the problem, the card is gone. The manual fix, which power-cycles the card:
```
sudo modprobe -r mt7925e
echo 1 | sudo tee /sys/bus/pci/devices/0000:09:00.0/reset    # address: readlink -f /sys/class/net/wlp9s0/device
sudo modprobe mt7925e; sleep 15; nmcli connection up bednarz
```
The watchdog now does this itself (step 3, "reset"): 3 min after a reload, or at once when the Wi-Fi
device is missing. At most every 15 min, 3 times per outage; then it gives up and Jarvis says he needs a
reboot. He never reboots by himself (Adam's decision).

**Jarvis repairs (plans/SELF_HEALING_PLAN.md).** Admins can say "fix the network", "fix your sound" or
"check your machine". The status update includes the same machine review: network, DNS, speaker
recoveries, failed units and disk. Root fixes are the units `homeai-fix-wifi` (the watchdog's next step
at once) and `homeai-fix-dns` (restart systemd-resolved). User adam may start only those two, through
`/etc/polkit-1/rules.d/50-homeai-fix.rules`. That rule, the units and the watchdog are all installed by
`sudo tools/net/install_wifi_watchdog.sh`. Check the rule as adam: `systemctl start homeai-fix-dns`
(no password prompt means it works). Logs: `journalctl -u homeai-fix-wifi -u homeai-fix-dns`.

**Jarvis down after a reboot (2026-11-28 / 12-04).** At boot, PortAudio's init needs a PulseAudio
(PipeWire) connection, and that only exists once the desktop login has started. The first start fails in
`self.mic.start()`. The old unit gave up after a few quick failures. The drop-in
`/etc/systemd/system/homeai.service.d/retry.conf` (`StartLimitIntervalSec=0`, `RestartSec=15`) keeps
retrying. Verified on 2026-12-04: it failed at 10:29:45, restarted at 10:30:00 and was ready at 10:30:01. If
he's down anyway: `systemctl status homeai`, then `systemctl restart homeai` (no sudo; polkit).

**Jarvis is silent: `aplay: audio open error: Device or resource busy` (2026-12-04).** Something else
(PipeWire, for desktop audio) held his analog output, `plughw:2,0`. He now recovers by himself. First he
suspends the PipeWire sink on that card (`pactl suspend-sink <sink> 1`). If it's still busy, he plays
through PipeWire to the same sink (`aplay -D pipewire`, `PIPEWIRE_NODE=<sink>`). The journal says
"speaker was busy ...". Check the plumbing silently: `.venv/bin/python tools/probe_audio_recovery.py`.

**Ring events stuck 2026-10-15 to 11-15 (fixed).** Home Assistant's `event.front_door_ding`
and `event.front_door_motion` haven't changed since then, while
`sensor.front_door_last_activity` (polled) still updates. The status update reads
both. The doorbell *announcements* watch the event entities, so they have been
silent since then. Check with `tools/inspect_ring_entities.py`.
**Cause (found 2026-11-15 in `~/homeassistant-config/home-assistant.log`):** ding and
motion arrive by push (firebase_messaging `FcmPushClient`). On 2026-10-16 10:28 it got
a malformed message (`Unknown error: Incorrect padding, shutting down FcmPushClient`)
and never restarted; HA (2026.10.0) has run since 10-09, so nothing restarted it.
**Fixed 2026-11-15 by patching the library in the container**
(`tools/ha/patch_firebase_messaging.py`: pad the key and salt; one bad message is
logged as `homeai patch: skipped a message` instead of ending the listener).
`tools/ha/ha_container.sh start|update` re-applies it and restarts HA when needed
(a recreate loses it; a plain restart keeps it); `tools/ha/ha_container.sh patch` by hand.
Padding alone wasn't enough: three pushes at 15:10–15:20 still failed with
`Invalid EC key`. So the patch also picks `dh=`/`salt=` out of the headers by name (the
library slices them off by position), and a failed decrypt logs
`homeai patch: decrypt failed; crypto-key dh=<n>;...` (param names and lengths only). After that, the
first motion test (20:34 UTC) reached `event.front_door_motion`. It's unverified
whether header parsing or the fresh restart fixed it: if it fails again, that log line says why.
If it reports "lines changed", the library was updated: check whether upstream fixed it.
Listener dead anyway (grep the HA log for `shutting down FcmPushClient`): Settings >
Devices & services > Ring > ⋮ > Reload, or `docker restart homeassistant`.
Jarvis's token isn't admin, so `tools/ha/reload_integration.py` is refused with it.
What was missed: `tools/inspect_ring_entities.py --history 31` (history keeps ~10 days;
44 activities 11-05..11-15, ~/homeai-bench/ring-activity-20261115.txt).

## Changing Jarvis's voice

```bash
.venv/bin/python tools/piper_voice_samples.py --play   # hear every installed voice
```
Set `HOMEAI_PIPER_VOICE=<name>` in `.env`, then run
`systemctl restart homeai`. Voices are found in `vendor/piper/` or
`vendor/piper/voices/`. Current voice: `en_GB-alba-medium` (chosen
2026-10-02). Every installed voice starts speaking in about 0.6 s, so choose
by ear.

## Who is speaking (speaker recognition)

Off by default. Jarvis learns voices and then:
- tells the model who is speaking, so it can use your name now and then;
- keeps a separate conversation window per recognised person (an
  unrecognised turn stays in the current window, so a miss costs nothing);
- **ignores follow-ups (no wake word) from a voice that is clearly not the
  person it is talking to**, so family chatter is not taken as your answer.

Anyone, known or not, still gets full service. This is courtesy, not
security: a recording of your voice will pass.

```bash
homeai-mode speaker on        # downloads the model if needed, restarts homeai
homeai-mode speaker           # on/off, thresholds, who is enrolled
homeai-mode speaker off
homeai-mode speaker remove Adam   # takes effect without a restart
```

By voice (best: same mic and distance as everyday use):
- "Hey Jarvis, remember my voice as Adam", "register me", "register my voice"
  or "create a profile for me". With no name heard, Jarvis asks for one. Then
  it asks: talk for a bit, or read something? "Read" (or "the screen", "a
  script") puts a short paragraph on the avatar screen to read aloud; anything
  else means talk about anything for about ten seconds. Jarvis asks for more
  if it needs it and says "Got it" when done. Saying "stop" cancels (and clears
  the screen). Re-enrolling yourself replaces your old profile; another voice
  can't take a name that's already enrolled.
- Jarvis also offers: an unknown voice that has talked to it for three turns
  and about eight seconds (a child making requests, say) is asked "By the way,
  I don't know your voice yet. What's your name?" once, at the end of a reply.
  Answering with a name saves the profile; anything else is fine and it won't
  ask that voice again. The speech is kept in memory only until then, at most
  30 minutes. Voices that are close to someone known aren't pooled.
- "Hey Jarvis, who am I?" says who it thinks you are (no model call).
- "Hey Jarvis, forget my voice." removes the voice it recognises.

Checking how it does:
```bash
journalctl -u homeai | grep -E "speaker:|another voice|enroll"
```
Each line shows the best match and its score, e.g. `speaker: Adam (0.62,
margin 0.40)` or `unknown (best Adam 0.31: below threshold)`; the score is
also saved as `speaker_score` in transcript.jsonl. Tuning in `.env`:
`HOMEAI_SPEAKER_THRESHOLD` (0.45: score needed to name someone),
`HOMEAI_SPEAKER_MARGIN` (0.1: lead over the next-best voice),
`HOMEAI_SPEAKER_DIFFERENT_BELOW` (0.25: a follow-up scoring below this
against the person in the conversation is ignored),
`HOMEAI_SPEAKER_FOLLOWUP_GATE=0` turns that gate off.

Voices are stored in `~/.config/homeai/speakers.json` (mode 600). The model
is `vendor/speaker/wespeaker_en_voxceleb_resnet34_LM.onnx` (SHA256-checked,
~40 ms per utterance on the CPU).

## Long-term memory (what Jarvis remembers about you)

This is separate from ZeroClaw's memory below. Jarvis keeps each exchange with
a **recognised** speaker in Postgres (`homeai` database), and adds relevant
memories to its prompt before answering. It never records home commands,
closings, unknown speakers, or test voices (`HOMEAI_LTM_IGNORE_SPEAKERS`,
default `ryan,amy,joe,alba,hfc`). Secrets such as card numbers, API keys,
and SSNs are redacted before storage.

```bash
bin/homeai-memory stats                     # counts, newest, size
bin/homeai-memory list -n 10                # recent episodes (yours; --owner X as admin)
bin/homeai-memory search "the snake"        # what recall would find
bin/homeai-memory note "Allergic to cats" --profile   # always remembered (--pin, --for NAME)
bin/homeai-memory forget episode 42         # delete one (audit keeps no text)
bin/homeai-memory export > me.json
bin/homeai-memory add-person sue [--child]  # name must match the enrolled speaker
bin/homeai-memory backfill --dry-run        # import past transcript turns
bin/homeai-memory facts [--kind preference] # notes drawn from conversations
bin/homeai-memory profile                   # the short profile built from them
bin/homeai-memory extract [--all]           # draw notes now (admin; normally automatic)
bin/homeai-memory reflect                   # rebuild your profile now
bin/homeai-memory jobs                      # background queue (admin)
```

**Notes and profile (automatic).** About 10 minutes after a conversation
goes quiet, a small CPU model (`qwen3:4b-instruct` in Ollama, never the GPU)
reads the new exchanges and keeps a few notes: facts, preferences, plans,
opinions. It never keeps commands or anything Jarvis said that you didn't
(a note using a word only Jarvis used is thrown away). Similar notes are
merged; corrections replace the old note. Half an hour later a short profile
is rebuilt from the notes. Children get no opinion/thought notes. Quality
check on real and made-up conversations:
`.venv/bin/python tools/memory/extract_eval.py [--fixture]` (writes a review
sheet in `~/homeai-bench/`).

**Say it to Jarvis** (recognised voices only):

| Say | Does |
|---|---|
| "remember that I'm allergic to cats" / "always remember …" | keeps it (always: pinned) |
| "what do you remember about me" / "… about the snake" | lists up to 5 |
| "that's wrong, it's Noodle" (right after a list) | corrects the closest one |
| "forget that" | deletes the last exchange (no question asked) |
| "forget what I said about the snake" / "forget everything about me" | asks first, then deletes |
| "stop remembering" / "start remembering" | pauses / resumes for you |

- Off switch: `HOMEAI_LTM=0` in `.env`, then restart. Other settings:
  `HOMEAI_LTM_DSN`, `HOMEAI_LTM_MIN_SIM` (0.60),
  `HOMEAI_LTM_TIMEOUT_MS` (150), `HOMEAI_LTM_BUDGET` (600 tokens).
  Notes: `HOMEAI_LTM_EXTRACT` (1), `HOMEAI_LTM_HELPER_URL` (Ollama),
  `HOMEAI_LTM_HELPER_MODEL`, `HOMEAI_LTM_HELPER_THREADS` (6),
  `HOMEAI_LTM_EXTRACT_IDLE_S` (600), `HOMEAI_LTM_EXTRACT_BATCH` (20),
  `HOMEAI_LTM_REFLECT_DELAY_S` (1800).
- Forgetting removes the exchange, notes drawn only from it, profile lines
  built from them, and unused topic names (checked by
  `tests/test_memory_forget_dump.py` against a full `pg_dump`). Deleted rows
  stay on disk until VACUUM. Autovacuum skips tables this small, so the
  hourly maintenance timer (below) vacuums them. Backups never contain deleted
  rows. ZeroClaw's own memory is separate (below).
- Full dump (row security applies even to the owner):
  `PGOPTIONS='-c app.scope=admin' pg_dump --enable-row-security homeai`.
- If Postgres is down, Jarvis answers without memories, logs one warning
  every 10 minutes, and reconnects on its own.
- Log line on start: `long-term memory ready`.
- Speed check (scratch database, ~4 min): `.venv/bin/python tools/memory/recall_bench.py`.
- One-time setup already done: Postgres 18 + pgvector, `adam` has
  CREATEROLE/CREATEDB, and `vector` is in `template1`.

**Backups.** A timer (`homeai-memory-backup.timer`, 03:30 daily) dumps
the database to `~/.local/share/homeai/backups/` (mode 0700, last 14 kept),
then restores it into a scratch database and checks row counts (the remote
app's `auth.*` login tables included, since 0004), schema version and forced
row security. A failed check fails the unit.

The backup and hourly maintenance units are user units until
`sudo tools/install_memory_system_units.sh` moves them to system units with
User=adam, where their sandbox is actually enforced (as user units it isn't:
`tools/probe_unit_sandbox.sh`). The switch runs one backup as proof and goes
back on its own if that fails; `--undo` returns to the user units, `--dry-run`
shows the steps. install.sh leaves them alone once they are system units.

```bash
bin/homeai-memory backup [--keep N] [--no-check]   # dump now (+ restore check)
bin/homeai-memory restore-check [FILE]             # check newest (or FILE) again
systemctl list-timers 'homeai-memory-*'            # system units (add --user before the switch)
journalctl -u homeai-memory-backup -n 20           # (journalctl --user -u ... before the switch)
```

Settings: `HOMEAI_LTM_BACKUP_DIR`, `HOMEAI_LTM_BACKUP_KEEP` (14). Disaster
recovery (stop `homeai` first). Roles are cluster-wide, not in the dump: on a
brand-new Postgres, create them once with `createdb scratch &&
HOMEAI_LTM_DSN=dbname=scratch bin/homeai-memory migrate && dropdb scratch`.

```bash
dropdb homeai && createdb homeai
PGOPTIONS='-c app.scope=admin' pg_restore --no-comments -d homeai \
    ~/.local/share/homeai/backups/memory-<stamp>.dump
bin/homeai-memory migrate     # applies anything newer than the dump
```

**Health and maintenance.** A user timer (`homeai-memory-maintain.timer`,
hourly, low CPU/IO priority, 10 min limit) records a health sample, then
does only two things: `VACUUM (ANALYZE)` on tables with more than 20% dead
rows (this is what really removes forgotten text), and purges archived,
unpinned notes unused for a year (the audit keeps no text). It also trims
health samples older than 90 days and finished jobs older than 30 days.
Decay, merging, summarising and REINDEX are **advice only**: they show up
as warnings in `health` and the journal, and nothing runs them yet. "Healthy,
no work" is the normal result.

```bash
bin/homeai-memory health [--json]            # metrics + what the policy would do (admin)
bin/homeai-memory maintain --dry-run         # same, without recording or acting
bin/homeai-memory maintain                   # run now (the timer does this hourly)
bin/homeai-memory rederive --dry-run [--person P] [--since 2026-10-01] [--model M]
bin/homeai-memory rederive --apply ...       # re-draw notes from kept exchanges
systemctl --user list-timers homeai-memory-maintain.timer
journalctl --user -u homeai-memory-maintain -n 20
```

- `rederive` re-reads stored exchanges with the helper (or a better
  `--model`) and lists new, known and near notes, plus old notes it didn't
  find again (`gone`). `--apply` adds and merges but never deletes; pinned,
  explicit and agent (`mcp`) notes are never rewritten. Someone else's
  memory needs admin. ~2 s per exchange on CPU.
- Recall speed: the daemon writes its recall timings to the health table
  hourly; the policy judges p95 only after 20 recalls in 7 days.
- Live checks: `.venv/bin/python tools/memory/pg_smoke.py` (real database,
  always rolled back) and `.venv/bin/python tools/memory/recall_live.py`
  (scratch database, real embedder, the daemon's recall path; writes
  `~/homeai-bench/recall_live-*.json`).

**Memory tools for coding agents (MCP).** `bin/homeai-memory-mcp --scope
admin|person --user NAME --client NAME` serves `memory_search`, `memory_get`,
`memory_add`, `memory_update`, `memory_supersede`, `memory_delete`,
`memory_topics`, `memory_health` over stdio, as the `homeai_mcp` role.
Registered for ZeroClaw's `builder` (bundle `memory-admin`, client
`builder`) and Copilot CLI (`~/.copilot/mcp-config.json`, client
`copilot`), both admin scope as `adam`.

- Never give it to the voice agent. `python3 -m homeai.install.zc_config
  --check` fails if any voice agent can reach the `memory` or `ha` server;
  the installer refuses such a config too.
- Person scope: reads own + household, writes own only. Admin scope needs
  `is_admin` in `memory.people`. The scope is a per-transaction setting any
  local program could set: it stops agent mistakes and injected arguments,
  not local code.
- Agents can't write `instruction`, `profile` or `summary` facts; theirs are
  `source=mcp`, `trust=household`. A near-duplicate (similarity ≥ 0.92) is
  not added; 0.65–0.92 matches come back as `similar` so the agent decides
  whether to supersede. Deletes record a reason word (`wrong`, `outdated`,
  `duplicate`, `requested`, `dead_end`) and the client, never text.
- Checks: `.venv/bin/python tools/memory/mcp_probe.py` (every tool over
  stdio on the real database, cleans up) and
  `tools/memory/builder_memory_check.sh` (the builder agent uses the tools;
  verified from the audit log).

## What ZeroClaw remembers (privacy)

ZeroClaw saves every request to every agent, including speech Jarvis
overheard, in `~/.zeroclaw/data/memory/brain.db`. These are `conversation`
rows, kept for 30 days by default. Jarvis cannot read them back, but anyone
with the disk can.

```bash
homeai-mode memory                  # saving on/off, retention, rows, disk used
homeai-mode memory off              # stop saving (existing rows stay)
homeai-mode memory on
homeai-mode memory retention 7      # days; 0 = keep forever
homeai-mode memory purge            # delete saved conversations (asks first; --yes to skip)
```

- `auto_save` is global: turning it off also affects `zc` and other agents.
- Purge deletes only `conversation` rows; notes saved on purpose (`core`,
  `daily`) are kept. Purge then VACUUMs the database, so the deleted text is
  really gone from disk, not just unlinked.
- Config changes restart `zeroclaw.service` so its retention sweep sees them.
- Test without touching live data: `tools/test_memory_privacy_sandbox.sh`
  (runs against a copy of `~/.zeroclaw`).

## Listen probe (interactive mode step 0; white hair = recording)

While `HOMEAI_LISTEN_PROBE_UNTIL=YYYY-MM-DD` is set in `.env` (and not past), Jarvis saves every stretch of
speech the mic hears to `~/.local/share/homeai/listen-probe/` (wav + json; audio deleted after 30 days, also
after the probe ends). The avatar's hair is white and she doesn't doze off while it records. Jarvis holds the
mic exclusively, so this is a thread inside Jarvis (`homeai/listen_probe.py`), not a second process.

- Worker: `homeai-listen-worker.service` (user unit, from `deploy/systemd/homeai-listen-worker.service.in`)
  transcribes each segment with Parakeet TDT 0.6B v3 (`--engine whisper` for small.en) at Nice=10 and times it;
  exits after the date. Model: `vendor/whisper.cpp/models/ggml-parakeet-tdt-0.6b-v3-f16.bin` (1.2 GB, from
  huggingface ggml-org/parakeet-GGUF; env `HOMEAI_PARAKEET_MODEL`). Jarvis's voice turns still use small.en.
  `journalctl --user -u homeai-listen-worker -f` shows each line as it's heard.
- Report: `.venv/bin/python tools/report_interactive_listen.py` (speech hours, lag p50/p95, GO/NO-GO).
- Stop early: remove the line from `.env`, restart Jarvis, `systemctl --user disable --now homeai-listen-worker`.
- Delete an hour or a day: delete the matching `YYYYMMDD-HHMMSS-*.wav/.json` files in the folder.
- Smoke test of the worker: `PYTHONPATH=. .venv/bin/python tools/bench_interactive_listen.py --smoke some.wav`.
- Hair look: `.venv/bin/python tools/avatar/probe_recording_hair.py` (off and on, side by side).
- Report columns: `noise` = whisper heard no words (not a failure, not counted as speech); `failed` = real errors.
  A clip the worker can't process is marked failed in its json and never retried.
- TV windows (for step 3): `tools/inspect_listen_timeline.py [YYYYMMDD]` shows the room per 10 min; label a window
  with `--label tv "YYYY-MM-DD HH:MM" "YYYY-MM-DD HH:MM" note` (to `~/homeai-bench/tv-labels.jsonl`).
- Which model hears the room best: `nice -n 10 .venv/bin/python tools/bench_stt_room.py` (small.en, medium.en,
  Parakeet TDT 0.6B v3, large-v3-turbo on 50 real clips; side-by-side sheet in `~/homeai-bench/stt-room-*.md`).

## Avatar window (the Jarvis sphere)

`homeai-avatar.service` starts with the desktop session (XWayland, iGPU via
`DRI_PRIME=1`) and reads the daemon's event bus. Without the daemon it shows a
grey "offline" sphere and reconnects within 5 s. F11 toggles fullscreen; size
and position persist in `~/.config/homeai/avatar.json`.

- Status / logs: `systemctl --user status homeai-avatar`, `journalctl --user -u homeai-avatar -f`
- Run by hand: `.venv/bin/python -m homeai.avatar.app` (`--check` tests the extra only)
- Lip sync needs `HOMEAI_TTS_ENGINE=inprocess`; the subprocess engine sends states only.
- Sphere early/late: adjust `HOMEAI_AVATAR_LAG_MS` (lower = sphere earlier). Offline check:
  `tools/avatar/sync_check.py` (headless render vs audio, pass ±40 ms).
- Events not arriving: `tools/avatar/inspect_bus.py --seconds 30` prints each event and
  how early each utterance arrived.
- States: idle (slow cyan), listening (ripple), thinking (swirl), speaking (pulses; low
  pitches swell the big dots, sibilants brighten the small ones), followup (ring
  travelling outward), sleep (dim, after `HOMEAI_AVATAR_SLEEP_MIN`), offline (grey),
  busy (dim purple, "coding mode", the window spots the coding-mode drop-in itself),
  mode switching (while `homeai-mode` holds its lock). Captions: what you said above,
  Jarvis's current sentence below; both fade ~4 s after he stops talking.
- See every state: `DRI_PRIME=1 .venv/bin/python -m homeai.avatar.app --tour 8` (8 s
  each, its own window; ignores the daemon and leaves the saved geometry alone).
- Budget check: `tools/avatar/avatar_profile.py` (CPU < 5 % idle / < 15 % speaking,
  GPU < 300 MB; 2026-11-04 on the iGPU: 0.9 % / 3.1 %, 52 MB).
- Golden images (`tests/golden/avatar/*.png`) fail a test when a state's look changes.
  After a deliberate change: `tools/avatar/update_golden.py`, look at the PNGs, commit them.

### Face assets (Phase 3)

Faces are built from art into `~/.local/share/homeai/avatar/vN/` (rig.json,
points.npz, previews, build.json with hashes). Versions are never overwritten;
`current`/`previous` are symlinks. `~/.local/bin/homeai-avatar` is a symlink to
`bin/homeai-avatar` (made by hand, like homeai-mode).

- Compare art: `.venv/bin/python tools/avatar/build_face.py --candidates [IMAGE ...]`
  -> `~/homeai-bench/face-candidates-<stamp>/contact_sheet.png` (source, mesh, still,
  jaw open, blink + brows); nothing is installed.
- Build a version: `tools/avatar/build_face.py IMAGE [--use] [--points 14000] [--overrides F]`
  (~2 s). Landmarks wrong? `tools/avatar/landmark_editor.py IMAGE` (drag, S saves
  `<image>.landmarks.json`), then build with `--overrides` that file.
- Switch: `homeai-avatar list | current | check [vN] | use vN | rollback`, then
  `systemctl --user restart homeai-avatar`. A version that fails its hash or
  validation check cannot be made current.
- Needs the avatar-build extra (mediapipe, opencv, scipy) and the model from
  `tools/avatar/landmarks_probe.py --download`.

### Face look (Phase 4)

With a current face the window shows it (`--look auto`, default). Without one, or
if the face fails to load, it shows the sphere and logs why. `--look sphere` forces the
sphere; `--look face` refuses to start without a usable face.

- What moves: the mouth follows the speech's visemes (lips look ahead 60 ms, jaw 40 ms,
  so P/B/M close before the sound). Teeth show faintly as the lips part. It also
  blinks every 3-6 s, makes saccades, breathes and sways the head. Listening widens
  the eyes, thinking looks up and away, sleep closes the eyes slowly, and waking opens
  them in ~0.3 s; while the lids are shut the eye dots are hidden, so a closed eye
  reads as shut rather than as a glowing slit. The irises take the state's colour
  (cyan listening, lavender thinking, none asleep; `StateFace.eye_tint`).
- Eye-follow: with `HOMEAI_EYE_FOLLOW=1` in `.env` the eyes and head turn toward the biggest face the webcam sees. The
  window starts `python -m homeai.avatar.eyes` while awake and ends it for sleep, offline, muted, busy, mode switching or
  a minimised window, so the camera is open only while that process lives. Frames are never saved or sent; only a
  position leaves the process; nobody is recognised. To turn it off: remove the line and restart `homeai-avatar`. The
  webcam also carries the mic: `tools/avatar/probe_camera.py` measures the mic rate with the camera off and on.
- The aura "hair" hangs from just outside the head's silhouette on both sides, from
  brow height (above the ears) past the jaw to the bottom of the neck (shortening
  low on the neck), plus long strands from the skull's outline, parted in the middle,
  that dome over the skull and reach past the head's widest point before falling; less gravity up high.
  It takes the state's colour and motion. Where roots land:
  `tools/avatar/probe_hair_roots.py`; how much rests over the face:
  `tools/avatar/probe_hair_paths.py`; GPU ms per frame as hair grows:
  `tools/avatar/bench_hair_gpu.py`. The art sits on the window's bottom edge.
- Look at every pose without the daemon: `tools/avatar/inspect_face.py [--pose AA ...]
  [--crop 0.3,0.38,0.7,0.52]` -> `~/homeai-bench/face-render-<stamp>/contact.png`.
- Lip sync offline: `tools/avatar/sync_check.py --look face --size 480` (2026-11-04:
  lag 0 / -4 ms, corr 0.67 / 0.72).
- Budget: `tools/avatar/avatar_profile.py --look face` (2026-11-04 on the iGPU, 3 runs,
  ~96k hair points: 1.3 % idle / 3.1-3.3 % speaking CPU, 59.3 MB GPU, 0.8 ms GPU per 720 px frame).
- Face goldens (`tests/golden/avatar/face/*.png`) use a synthetic face built from the
  landmark fixture, not the chosen art; update with `tools/avatar/update_golden.py --only face`.
- Tuning lives in `homeai/avatar/face.py` (viseme shapes, timing, per-state motion)
  and `homeai/avatar/facegl.py` (sprite, teeth, hair geometry, zoom).

## Tests

```bash
.venv/bin/python -m pytest -p no:warnings -o addopts="" -q   # unit tests
tools/mutation/check_mutants.sh                              # are the tests real?
tools/test_installer_sandbox.sh                              # fresh install end to end (~5 min)
.venv/bin/python tools/probe_voice_tools.py                  # voice agent cannot touch the machine
```

## Home Assistant container

Device backend for Jarvis (plan: `plans/HOME_ASSISTANT_PLAN.md`). Docker
container `homeassistant`, host networking, config in `~/homeassistant-config`,
restarts on boot.

- Status / start / stop / logs: `tools/ha/ha_container.sh status|start|stop|logs`
- Upgrade to the latest stable: `tools/ha/ha_container.sh update` (config is kept)
- Web UI: http://192.168.1.242:8123 (LAN) or http://127.0.0.1:8123
- Log noise is silenced by `tools/ha/ha_quiet_logs.py` (idempotent; `--dry-run`,
  `--scan --hours N`). It disables HA's Bluetooth entry (we don't use it) and
  sets `aioamazondevices` logging to error. Re-run it after rebuilding the
  config. Backups are `*.homeai-bak` in `~/homeassistant-config`.

## Home Assistant MCP for coding

Lets Copilot CLI and ZeroClaw's `builder` agent inspect/control HA via HA's own
MCP server (Assist API, exposed entities only). Never attach it to the voice
agent, and keep the garage out of Assist exposure.

1. HA UI: Settings > Devices & services > Add > "Model Context Protocol
   Server". By default it needs an admin user; turn off "Require admin" in its
   options to use a non-admin one.
2. Create a long-lived token for that user and save it in
   `~/.config/homeai/ha-coding.env` (mode 600) as `HA_URL=` / `HA_TOKEN=`
   (separate from the voice token; `HOMEAI_HA_MCP_ENV` overrides the path).
   Currently the same `jarvis` user/token as `ha.env` with "Require admin"
   off; split them later by creating a separate user and token.
3. Check: `.venv/bin/python tools/ha/ha_mcp_check.py`.
4. Clients run `bin/homeai-ha-mcp` (stdio proxy, `homeai/ha_mcp_proxy.py`).

## Home control (Jarvis -> Home Assistant)

- Credentials: `~/.config/homeai/ha.env` (mode 600) with `HA_URL=` and
  `HA_TOKEN=` (long-lived token of the non-admin `jarvis` HA user). Env vars
  override; `HOMEAI_HA_ENV` points elsewhere.
- `HOMEAI_HOME=0` disables home control; `HOMEAI_HOME_FASTPATH=0` sends every
  home request through the model instead; `HOMEAI_HA_DEFAULT_ECHO` (default
  `kitchen`) picks the Echo for timers and music.
- Ring doorbell (`homeai/doorbell.py`): a ring is announced on the Echos
  ("Someone is at the front door."). Too chatty? `HOMEAI_DOORBELL=0` turns it
  off; `HOMEAI_DOORBELL_QUIET_HOURS=22:00-07:00` silences it overnight;
  `HOMEAI_DOORBELL_WHERE=kitchen` limits it to one Echo;
  `HOMEAI_DOORBELL_MOTION=1` also announces motion (off by default). Ask
  "who's at the door" / "how's the doorbell battery". Live check:
  `.venv/bin/python tools/ha/test_doorbell_live.py` (`--announce` speaks).
  Set the variables in the service's environment, then restart homeai.
- Startup log line: `home control: Home Assistant at ... (fast path on)`.
  Each action logs `home <kind> {...} -> <reply>` and `HA call ...`.
- Set up from scratch: `./install.sh --home-assistant` (add `--sudo` to let it
  install Docker). It checks Docker, starts the container, walks through
  onboarding, validates the token you paste (hidden, never printed or logged;
  `HOMEAI_HA_TOKEN` supplies it non-interactively) and writes `ha.env`
  (mode 600). It lists the browser-only steps: Hue button, Alexa login with
  the authenticator code, Ring, the phone app. Safe to re-run.
- `--check` failures say what to do: HA down -> `tools/ha/ha_container.sh
  status|start`; token rejected -> new long-lived token; package missing ->
  re-run `install.sh`; no lights/Alexa devices -> that integration isn't added.
- Routines (Jarvis does them; the `jarvis` HA user can't create HA
  automations): "goodnight routine" / "I'm going to bed" turns every light off.
  A bare "good night" stays a farewell. With the Home Assistant app on a phone,
  rings are also pushed to it (`HOMEAI_DOORBELL_PHONE=0` stops that); the push
  is not silenced by quiet hours. A garage-left-open alert waits on
  `garage-hardware`.
- Alexa routines: "all clear", "red alert", "condition yellow", "it's
  movie time", "it's business time" ("run red alert", "movie time" also
  work). Jarvis presses the routine's Home Assistant button
  (`button.<account>_<phrase>`, from alexa_devices); typed text to the Echo
  is only the fallback when no button exists, and it did not run "all clear"
  (2026-11-06, 2026-11-11). They also work in art mode. The routines
  themselves live in the Alexa app. Add or rename one: edit `ROUTINES` in
  `homeai/home.py` (the exact phrase Alexa answers to), run the tests,
  restart homeai and zeroclaw (`home.ROUTINES`, matched from the words; the voice model has no routine, lights or music tool).
- Announcements only by phrase: "announce ...", "make an announcement ...",
  "tell everyone ...", "let everyone know ...". The model has no announce tool
  (it once announced "Hello!" on every Echo for "say hello").
- Quick connection check (also run by `install.sh`):
  `.venv/bin/python -m homeai.ha_client --check` (exit 0 working, 1 not set
  up, 2 configured but broken).
- Live check (read-only): `.venv/bin/python tools/ha/test_home_live.py`;
  `--act` toggles a Hue room and sets/cancels a timer, restoring both;
  `--announce` speaks on every Echo.
- Echo list / manual commands: `tools/ha/ha_alexa_probe.py`
  (`--command kitchen "cancel all timers"` stops a runaway timer).
- Timer cancel behaviour: `tools/ha/timer_cancel_experiment.py`.

