# ROUTING_GUIDE.md

**Purpose:** which work goes to ZeroClaw (local `qwen36` = Qwen3.6-35B-A3B since 2026-11-11, free) and which stays
with Claude (paid). Updated as evidence accumulates. Every rule here comes from an
observed outcome on this box, not from theory.

Last updated: 2026-12-08

---

## Read first: current state (supersedes older sections below)

The rest of this file is a dated log; older numbers in it may be stale. This
block is kept current. Claude's own working rules for this project live in
`~/.copilot/instructions/homeai.instructions.md`, which points here.

**Builder agent (`zeroclaw agent -a builder`, qwen36 = Qwen3.6-35B-A3B on :8080 since 2026-11-11; was qwen3-coder-30b):**
- Tool-call cap: **100 per message** (`runtime_profile = "heavy_duty"`,
  999999 actions/hour, 600 s shell timeout). The 10-call cap below is history.
- `risk_profile = "yolo_unrestricted"`: it can run any command, pytest
  included, and write anywhere. It is useful, but it is a privileged agent:
  never feed it untrusted text.
- One llama-server slot: a running task blocks every other coder request.
  In voice mode it shares the GPU (~46 tok/s, 22 expert layers on CPU);
  `homeai-mode coding` gives ~83 tok/s (q8_0, 6 on CPU, defaults picked from
  `~/.config/llm-preset`) but takes Jarvis offline. Art mode evicts it.
- Chosen 2026-11-11 over qwen3-coder-30b: never lied, built Android from a
  one-line request. Watch for it routing around the environment (venv repoint);
  read its tests, they over-specify. Rollback: `echo qwen > ~/.config/llm-preset`
  then `systemctl --user restart llama-server`.
- Persona: `~/.zeroclaw/agents/builder/workspace/SOUL.md` (anti-lying rules,
  fixed report format) and `AGENTS.md` (machine facts, conventions).
- **Loop detector:** a tool returning identical output 8 times kills the
  turn. Silent shell writes trigger it; SOUL tells it to print evidence.
- Quality measurement: `tools/eval_local_coder.py`. See "Local coder quality
  (2026-11-01)" at the end for the latest scores.

**What to delegate** (evidence: "Local coder quality (2026-11-01)"): new
pure modules where Claude writes the spec AND the tests first, so "done"
means Claude's tests pass. Also data tables, presets, workflow JSON. **Never**
delegate: writing tests (its tests encode its own misreadings), editing
existing modules (it corrupted one), safety/policy, timing/sync, concurrency,
mode switching/rollback, or anything where "done" is a judgement call. Its
report is a claim; `git diff` and the test run are the result. Log every
delegation in the scorecard at the end.

**Standing rules** (details in the sections below):
1. Tests and probes are files in `tools/`/`tests/`, never one-offs.
2. Every new behaviour gets unit tests and a mutant in `check_mutants.sh`.
3. Commit only after the full pytest suite and the mutants pass.
4. Measure before claiming; repeat measurements; label unverified claims.
5. Change one thing at a time; keep the baseline in `~/homeai-bench/`.
6. Any probe that runs a real agent must not let the model's tool calls run:
   they act on the house (a "say hello" probe played jazz on an Echo).
7. Tests stop every thread they start (join it, or close the object that owns
   it). A thread still running at interpreter exit can segfault Python, and
   Ubuntu's crash reporter then shows an "application stopped" pop-up on
   Adam's desktop. `tests/conftest.py` names any leaked thread at exit and
   leaves with `os._exit`; a "threads still running at exit" line is a bug to fix.
   Same for memory: a kernel OOM kill also shows that pop-up, and the mutant
   scope's 4 GB cap is enforced by the OOM killer. A test of a loop guard wraps
   the loop in the `memory_cap` fixture so a broken guard raises MemoryError
   instead. After a gate, `journalctl -k --since <start> | grep -c "out of
   memory"` and `ls /var/crash` should both be empty, and `pgrep -f "[G]radleDaemon|[K]otlinCompileDaemon"` too
   (a test that builds with Gradle uses `--no-daemon`, OOM 2026-11-18). The brackets matter: without them pgrep
   counts the shell running it (a false "daemons=1", 2026-11-18).

**Long-term memory (Phases 1-3 built 2026-11-01; `plans/MEMORY_PLAN.md` §15):**
Postgres `homeai` (socket, peer auth), code in `homeai/memory_store/`, CLI
`bin/homeai-memory`. Tests create and drop their own `homeai_test_<pid>`
databases; conftest blocks the real DSN. Postgres lessons from the bench
(`tools/memory/recall_bench.py`):
- Never put the query vector in a CTE or join: HNSW needs
  `ORDER BY col <=> constant`. The CTE version brute-forced every row (165 ms).
- psycopg auto-prepares after 5 runs, and generic plans lose HNSW (16 → 72 ms).
  The pool sets `plan_cache_mode = force_custom_plan`.
- Under RLS, non-leakproof operators (`@@`) can't be index conditions, so FTS
  filters via the username B-tree. Fine to 100k episodes (p95 38 ms).

**Memory Phase 2 (built 2026-11-01):** CPU helper (`qwen3:4b-instruct` in Ollama,
`num_gpu 0`) draws notes in a background worker (`memory_store/worker.py`,
queue in `memory.jobs`); spoken commands in `memory_store/spoken.py`, hooked
in `daemon._handle_memory` before the dismissal check. Lessons:
- The 4B helper ignores "never note what only Jarvis said": 0 of 5 real
  notes were true. A deterministic filter (`extract.borrowed`: drop a note
  using any word only Jarvis used) fixed it. Don't trust prompt rules alone.
- A BEFORE DELETE trigger that deletes other rows breaks a multi-row DELETE
  that also targets those rows ("tuple already modified"). Use
  `store._delete_facts` (top-down) for any multi-fact delete.
- `pg_dump` fails under FORCE RLS: use
  `PGOPTIONS='-c app.scope=admin' pg_dump --enable-row-security`.
- Shared lookup tables (`memory.topics`) leak forgotten text; prune them.

**Memory Phase 3 (built 2026-11-01): agents use memory via MCP.** Server
`bin/homeai-memory-mcp` (`memory_store/mcp.py`, role `homeai_mcp`), 8 tools
`memory_*`. Available to me (Copilot CLI, client `copilot`) and ZeroClaw
`builder` (bundle `memory-admin`), admin scope as adam; NEVER the voice agent
(`python3 -m homeai.install.zc_config --check`). Nightly backup + restore check
(`homeai-memory-backup.timer`). How to use it:
- Before re-deriving something about Adam, the house or past decisions,
  `memory_search` first. Record durable household/project facts with
  `memory_add` (one sentence; topics; `thread` for a line of work). If it
  returns `similar`, decide: `memory_supersede` the old one or keep both.
- Don't store secrets, code, or anything cheap to re-read from the repo.
- Probe after changes: `tools/memory/mcp_probe.py`,
  `tools/memory/builder_memory_check.sh` (verifies via the audit log).
- RLS on household rows is visible in person scope, so ownership checks live
  in the store too, not just in the MCP layer (mutants prove both).

**Memory Phase 4 lite (built 2026-11-01):** `memory_store/maintain.py` (pure
policy + sampler; runs only VACUUM and the 365-day purge, everything else is
advice), `rederive.py`, CLI `health`/`maintain`/`rederive`, hourly
`homeai-memory-maintain.timer`. Live: recall p95 ~13 ms (`recall_live.py`),
`pg_smoke.py` 11/11. Phase 5 waits for an email/SMS channel. Next: avatar.
See the "Memory Phase 4 lessons" section at the end.

---

## The hard limits of ZeroClaw on this host (2026-09; see "Read first")

| Limit | Value | Evidence | Consequence |
|---|---|---|---|
| **Tool iterations per message** | **10** | TASK-01 aborted mid-build: *"Turn stopped: reached maximum tool iterations (10)"* | Any task needing >10 tool calls **will** fail halfway. Decompose or do it yourself. |
| Malformed tool-call markup | ~10–20% of tool-calling turns | 1/12 on raw curl; 2/10 clean history | Must verify artifacts; never trust the summary |
| Session poisoning | 100% once history is contaminated | 10/10 after poisoning vs 2/10 clean | **Always** pass `--session-state-file` with a unique path per task |
| Reports success without checking | Observed | Wrote a 371-byte stub, claimed the plan was complete | Acceptance criteria must be explicit *and* independently verified |
| LLM slot contention | `--parallel 1` | Config | A long ZeroClaw task blocks every other LLM consumer |

---

## Decision rule

```
Is the task mechanical, bounded, and verifiable by a file check?
├── YES → Can it finish in under ~8 tool calls?
│         ├── YES → DELEGATE to ZeroClaw
│         └── NO  → Split into sub-tasks of <8 calls, then delegate each
└── NO  → Does failure have a security or correctness blast radius?
          ├── YES → Claude. Always.
          └── NO  → Claude if it needs diagnosis; ZeroClaw if it needs typing
```

---

## Proven good ZeroClaw tasks

| Task | Result |
|---|---|
| TASK-02: download two Piper files to a path | **Success.** Correct files, correct sizes, honest report |
| Smoke test: write a file with exact content | **Success** |

Characteristics that made these work:
- Single clear goal, no branching
- Under 10 tool calls
- Acceptance criteria stated as file existence + size
- Explicitly told *"do not claim success without checking"*

## Proven bad ZeroClaw tasks

| Task | Failure |
|---|---|
| TASK-01: clone + configure + build + download model | Hit the 10-iteration cap after cloning. Reported honestly, but wasted a cycle. |
| Writing `homeai.plan.initial` | Produced a 371-byte stub, silently, and claimed success |
| Both original hardware plans | Invented PulseAudio and `hw:0,3`; never inspected the machine |

Characteristics that made these fail:
- Multi-stage with a long-running step in the middle
- Required inspecting reality before writing
- Success was a judgement call, not a file check

---

## Rules that follow

1. **Always pass `--session-state-file /tmp/zc-<task>.json`** with a unique name.
   Prevents poisoning carry-over between tasks.
2. **Always verify the artifact yourself.** `ls -l`, byte size, and run it.
   ZeroClaw's dominant failure is a confident report over an empty result.
3. **Budget 8 tool calls per delegated message.** The cap is 10; leave headroom
   for the model's own reads and re-reads.
4. **Long builds: run them directly.** A `cmake --build -j24` needs no judgement.
   Delegating it adds a failure mode and saves nothing.
5. **Write the sub-plan to a file, then tell ZeroClaw to read and execute it.**
   Keeps the prompt short and gives a durable record of what was asked.
6. **State acceptance criteria as checkable facts** — "file X exists and exceeds
   40 MB" — never "the component works".
7. **Never delegate security-relevant code.** The safety filters and agent
   privilege profile stay with Claude.

---

## Standing rule: tests and evaluations are files, not one-off commands

**Every test, benchmark, probe or analysis gets written to a file in `tools/`
(or `tests/` for unit tests) before it is run. No `python3 -c`, no inline
heredocs for anything you might want to run twice.** Adam's standing
instruction, and it has paid off every time: the same script re-runs after
the next change, so before and after are measured the same way. A one-off
command can't be re-run after a reboot or by the next person (one was lost
to a reboot in Session 12), and it can't be reviewed.

Naming tells you what a script does without opening it:

| Prefix | Does | Examples |
|---|---|---|
| `bench_*` | Measures; writes results with `--out` | `bench_llm.py` (answer quality per model), `bench_conversation.py` (multi-turn repetition, length, hedging), `bench_tokps.py` (llama-server prompt/generation tok/s), `bench_whisper.py` (STT models), `bench_speaker_separation.py` (speaker-id go/no-go: same- vs different-speaker similarity and embed time; `--clips DIR` for household recordings, `--model` to compare models) |
| `probe_*` | Inspects one thing on the live system | `probe_agent_prompt.py` (exact request ZeroClaw sends; canned reply by default, `--real-reply` calls the model with tool calls stripped; `--set` tries config changes on a temp copy, `--with-memory`), `probe_voice_tools.py` (can the voice agent cause side effects? checks physical evidence), `probe_bargein.py` (wake scores during our own speech), `probe_soul.py` (SOUL.md canary), `wake_word_similarity.py` (how close a misheard word is to the wake word; tunes `WAKE_SIMILARITY`), `say_to_jarvis.sh` (speak a phrase through the speakers to the live daemon and print what it logged), `probe_wake_reset.py` (does the wake detector re-fire on silence after reset?), `piper_voice_samples.py` (same reply in every Piper voice; timings + `--play`), `test_memory_privacy_sandbox.sh` (`homeai-mode memory` against the real zeroclaw on a copy of ~/.zeroclaw; proves purged text is gone from disk), `probe_tool_cap.py` (how many sequential tool calls an agent really gets; detects shell loops by timing), `probe_speaker_fbank.py` / `probe_speaker_vs_sherpa.py` (homeai's speaker features vs kaldi-native-fbank and sherpa-onnx; run from a throwaway venv, see docstrings) |
| `report_*` / `inspect_*` | Reads saved output without re-running | `report_bench.py`, `inspect_conversation_bench.py` (`compare` runs, `show` flagged conversations), `inspect_captured_prompt.py` (tool calls and results in a capture), `inspect_zc_memory.py` (read-only view of ZeroClaw's brain.db) |
| `mutation/` | Proves tests guard real behaviour | `check_mutants.sh` breaks the code on purpose and requires the named tests to fail |
| `eval_*` | Scores an agent on real tasks with an objective check | `eval_local_coder.py` (builder agent: PASS / LIED / FAIL, and checks the main checkout is untouched) |
| `test_*` (shell) | End-to-end tests too heavy for pytest | `test_installer_sandbox.sh` (fresh install into a throwaway HOME, re-run idempotency, refusal of a weak machine, tool probe on the new agent), `bench_kv_configs.sh` (llama-server KV/offload configs; always restores the service) |

Conventions:
- Results go to `~/homeai-bench/` with a date in the name, so a later run
  can be compared against them. Keep the baseline.
- Every script starts with a docstring saying *why it exists*, what it
  measured last time, and example usage (`--help` prints it).
- Run with `.venv/bin/python`, never system python.
- When a delegated agent writes a test or probe, the same rule applies: it
  goes in a file, and the report names the file.
- A new behaviour gets unit tests and a mutant in `check_mutants.sh`. If
  the mutant survives, the tests are decorative. Gate on SURVIVED, STALE and
  NOTESTS (`grep -c 'SURVIVED\|STALE\|NOTESTS'` must be 0): a STALE mutant
  (sed no longer matches) guards nothing, and two hid behind a SURVIVED-only
  grep from c764001 until 2026-11-04.

---

## Task routing for this project

| Component | Owner | Why |
|---|---|---|
| `safety.py` | **Claude** | Guards a privileged agent against arbitrary voice input |
| `agent_client.py` | **Claude** | Poisoning guard + failure semantics; subtle |
| `audio.py` ring buffer | **Claude** | Wrap-around logic is easy to get subtly wrong |
| `config.py` | **Claude** | Hardware facts had to be measured, not guessed |
| Unit tests | **Claude** | Tests encode intent; a wrong test is worse than none |
| whisper.cpp build | Claude (direct) | Long single command; delegation adds risk only |
| Model/voice downloads | **ZeroClaw** | Bounded, file-checkable. Proven to work |
| Dependency installs | **ZeroClaw** | Bounded and verifiable |
| `daemon.py` wiring | **Claude** | Concurrency + must-never-die semantics |
| Documentation updates | Either | Low blast radius |

---

## Lessons beyond ZeroClaw

Recorded because they cost real time this session.

1. **A non-breaking space (U+00A0) in a pasted command** produced
   `Error: Invalid operation install ffmpeg`. Bash does not word-split on NBSP,
   so `install<NBSP>ffmpeg` became one argument. When a trivial command fails
   inexplicably, check the bytes before blaming the tool.
2. **`enable-linger` does not create a seat session.** Audio device access came
   from a logind ACL tied to an active tty. Would have worked in every test and
   failed on the first unattended reboot. Fixed with `usermod -aG audio`.
3. **Verify claims against the machine, not the document.** Both inherited plans
   named the wrong audio stack and the wrong devices.
4. **A hung tool call is worse than a failed one.** Hermes ran `speaker-test`
   with no `-l 1` and blocked its own agent for 26 minutes. Always bound
   external commands with a timeout or an explicit loop count.
5. **`uv pip install silero-vad` pulls a CUDA PyTorch** — 5.7 GB for a 2 MB
   model, on an AMD box. Check what a convenience package drags in.

---

# Session 2 — lessons learned

## SECURITY: the gateway webhook does not enforce risk profiles

**This is the most important finding in this file.**

Measured, reproducibly:

| Path | `date` (not in allowlist) | Latency |
|---|---|---|
| `POST /webhook` | **executed and returned output** | ~5.2 s |
| `zeroclaw agent -a local -m ...` | **refused** | ~0.5 s |

The agent bound to the gateway had `level = "readonly"` and an
`allowed_commands` list that excluded `date`. The CLI honoured it. The webhook
did not.

Things that did **not** change the webhook's behaviour:
- adding `"agent": "voice"` to the request body (field is ignored)
- setting `[acp] default_agent`
- rebinding `[agents.local]` to the restricted profile

Consequence: **the voice path must not use the gateway webhook.** A voice
waveform carries no authentication — a television, a radio, or a guest can
issue commands. `homeai` therefore talks to ZeroClaw through
`homeai/agent_cli.py` (subprocess), which is both enforcing *and* ~10x faster.

`HOMEAI_AGENT_TRANSPORT=http` still selects the old path, but it logs a loud
warning. Do not use it for voice.

## Restricted profiles are a large latency win, not a cost

The restricted agent loads ~3 tools instead of 62. That alone took a steady
reply from ~4.2 s to ~0.5 s. Security and speed pointed the same direction
here, which is rare — take it.

Cold start for a given agent is still ~25 s, so the daemon warms it at startup
(now 0.3 s, since the warm-up itself is cheap on a small toolset).

## ZeroClaw agent/profile mechanics

- Valid `AutonomyLevel`: `readonly`, `supervised`, `full`. There is no
  `strict`/`minimal` level for profiles despite those strings appearing
  elsewhere in the schema.
- Per-agent persona files live at
  `~/.zeroclaw/agents/<name>/workspace/{SOUL.md,AGENTS.md}` — **not** in
  `~/.zeroclaw/`. `zeroclaw doctor` reports missing ones per agent, which is a
  quick way to confirm an agent is actually registered.
- The gateway appears pinned to the agent named `local`. Rather than fight it,
  `local` is now the **restricted** voice agent and a new **`builder`** agent
  holds the privileged profile.
- **Delegation now uses `zeroclaw agent -a builder`, not `-a local`.**
- `zeroclaw gateway restart` can hang indefinitely. Use
  `systemctl --user restart zeroclaw.service` instead, and check for orphaned
  `zeroclaw gateway restart` processes if behaviour looks stale.
- ZeroClaw preserves hand-written config now that it parses; verify with
  `md5sum` before/after a `doctor` run if you suspect a silent reset.

## SOUL.md is an effective output-format control

Telling the voice agent to write numbers as spoken words worked first time:
> "Mount Everest is eight thousand eight hundred forty-eight meters tall."

Markdown suppression matters more than it sounds — Piper reads `**` and
backticks aloud.

## Delegation scorecard

| Task | Outcome |
|---|---|
| TASK-01 whisper build | Failed — exceeded the 10 tool-call cap |
| TASK-02 Piper download | Clean success |
| TASK-03 README | Clean success — all 6 headings, touched no `.py` |

Pattern holds: **bounded, mechanical, verifiable tasks succeed.** TASK-03's
acceptance criteria were checkable in one command, which is why it worked.

ZeroClaw still over-claims. It reported the README "is 40 lines, which exceeds
the minimum requirement of 40 lines". It was exactly 40. Always verify the
artifact yourself — `wc -l`, `grep` for each required heading, and `stat` to
confirm it touched nothing it shouldn't have.

---

# Session 3 — lessons learned

## Don't pay an LLM to run `wget`

TASK-05 (download Whisper models) was dispatched to ZeroClaw. It burned tool
calls failing to `cd`, and downloading needs no intelligence whatsoever. Doing
it in plain bash took one command and cost nothing.

**Rule: delegate judgement, not mechanics.** If a task is a fixed sequence of
shell commands with no decisions in it, just run it. Reserve the local agent
for work that involves reading, writing, or deciding.

TASK-06 (write unit tests for `transcript.py`) was the right shape: it needed
reading code and writing prose-like output. It produced 7 correct tests that
passed on the first run — but it could not run pytest itself under the
`builder` profile, and said so. **It reported the limitation honestly rather
than claiming success**, which is a notable improvement over the README
over-claim. Verify anyway.

## Benchmarks lie until the metric is right, twice over

Benchmarking Whisper models produced three different answers:

| version of the test | verdict |
|---|---|
| naive WER | medium.en best (4.1%), base.en 5.5% |
| + number normalisation | **everything ties at 0.0%** |
| + reverb and noise | **small.en best**; base.en fails |

1. The naive metric counted `"twenty five"` → `"25"` as an error. Whisper was
   *correct*; the metric was wrong. Fixing it erased every apparent difference.
2. Clean Piper audio is too easy — all models scored perfectly, so the test had
   no discriminating power at all. Only after adding reverb and brown noise
   (`--degrade`) did real differences appear.

The degraded run reproduced the exact live failure class: `base.en` heard
"Mount Everest" as "**melt** Everest", the same shape as the real
"What **if** the capital of France". That is the evidence that justified
switching the default to `small.en` — 0.0% WER for +0.38s.

**Lesson: if a benchmark shows no difference, suspect the benchmark before
concluding there is no difference.**

## Resetting a detector is not the same as making it deaf

`openWakeWord.reset()` was already being called after each capture, yet a
second wake still fired 0.245s later and then recorded silence for 25 seconds,
stalling the pipeline. The model retains ~1s of internal audio context that
`reset()` does not clear. The fix is a **refractory window** (`refractory_s`,
default 1.5s) during which wakes are ignored outright.

## systemd user services cannot drop capabilities

`ProtectKernelTunables`, `ProtectKernelModules`, and `ProtectControlGroups`
all fail a **user** unit with `218/CAPABILITIES`. Also `StartLimitIntervalSec`
and `StartLimitBurst` belong in `[Unit]`; in `[Service]` systemd ignores them
silently and the restart limiter never engages.

---

# How the bugs were actually found

The mechanical lessons above are specific to this box. These are the habits
that produced them, and they generalise.

## Write the adversarial test even when you are sure the code is right

`safety.py` was written to catch leaked tool-call markup, and it looked
correct. Writing a test for the *bare JSON* case — `{"name": "shell_tool",
"arguments": {"command": "rm -rf /"}}` — proved it was not: every one of the
six patterns was tag-based, so the model's **dominant** failure mode passed
straight through and would have been spoken aloud.

The hole was found by writing a test for a case I expected to pass. That is
the entire value of the exercise. A test that only confirms what you already
believe has bought you nothing.

Corollary: when hardening a detector, immediately add **false-positive** tests
too ("the *function* of the heart", "two *arguments* about salt"). Tightening
a security check until it breaks ordinary use is a different bug, not a fix.

## Never conclude from a single cold measurement

The restricted voice agent first measured **24.1s** — apparently a disaster
and nearly grounds for abandoning the design. Warm, the same query took
**0.50s**. The first call was paying a one-off model/agent load.

Always take at least two measurements and say which is which. Cold-start cost
is a real number, but it is a *different* number from steady-state latency,
and conflating them leads to discarding the correct design.

## When results stop making sense, look for a stuck process

Several webhook experiments returned contradictory results. The cause was an
orphaned `zeroclaw gateway restart` that had hung, so the config under test
was never actually loaded and I was measuring a stale daemon.

Symptom to watch for: **an experiment whose result does not change when it
should.** Before theorising, check `pgrep -af` for a previous step that never
exited, and prefer `systemctl --user restart` over the tool's own restart verb.

## Change one thing at a time — a rule I broke and paid for

Early on, four config settings were changed together to fix the tool-call
problem. It worked, and **it is still unknown which one mattered**. That
ignorance is now permanent unless someone re-tests from scratch, and it means
`native_tools` may well be a no-op for llamacpp that we are carrying forever.

The later webhook work was done one variable at a time, which is exactly why
the conclusion there is trustworthy.

## Verify the premise before acting on the request

A request to "loosen the Hermes config, it's too restrictive" turned out to be
aimed at the wrong component: testing showed Hermes was permissive and
**ZeroClaw** was the restrictive one. Acting directly would have loosened
security on the wrong system and not fixed the problem.

Cheap check, large payoff: reproduce the reported symptom before changing
anything.

## Duck-typed interfaces drift silently

`CliAgentClient` was written with `health_ok()` while the daemon called
`health()`. Nothing failed at import; it failed at service start, in
production, with a `AttributeError`. Two interchangeable implementations need
an explicit parity test asserting they expose the same methods — now
`test_cli_and_http_clients_expose_the_same_interface`.

## Prefer the log over the theory

The "noticeable delay" had an obvious plausible explanation (the LLM is slow).
The journal showed something else entirely: a spurious second wake and a
25-second dead capture. No amount of reasoning about model latency would have
found that.

When the daemon could not answer a question about its own behaviour, the right
move was to **add instrumentation first** (per-stage timings, transcript log)
rather than guess harder.

---

# Open questions, honestly recorded

These are unresolved. Do not assume either way.

1. **Does `allowed_commands = []` mean "deny all" or "unset, allow all"?**
   Suspected the latter, never proven — the experiment was contaminated by the
   stuck-process problem above. The current config uses a non-empty list, so
   the question is moot in practice but would matter for anyone writing a new
   profile.
2. **Which of the four original config changes fixed tool calling?** Unknown,
   see above.
3. **Why does the gateway webhook ignore risk profiles?** Established *that*
   it does, with a clean reproduction. Whether it is a bug, a deliberate
   "trusted local caller" design, or a misconfiguration on our side is not
   established. Worth reading the ZeroClaw source before filing anything.
4. **Is `small.en` genuinely better than `base.en` on real room audio?** The
   evidence is 10 synthetic phrases with simulated reverb and noise, which
   reproduced the observed error class — suggestive, not conclusive. A real
   recorded sample set would settle it.

---

# Session 4 — prompt versus code

## Use the prompt for style, use code for correctness

SOUL.md told the voice agent, in plain language, to speak American units and
avoid symbols. It then said:

> "a temperature of 28 degrees Celsius ... humidity is at 50% ... 6 kilometers
> per hour"

Two explicit instructions ignored in one sentence. The cause is not a bad
prompt: the weather **tool** returns strongly formatted metric text, and a 30B
model relaying tool output echoes that formatting regardless of what the
system prompt asked for.

The fix was `homeai/speech.py` — deterministic unit conversion and symbol
expansion, with 30 tests. Now it cannot regress, and it does not depend on the
model being obedient on any given turn.

**Rule: if a behaviour must be reliable, it does not belong in the prompt.**
Prompts shape tone, length, and register. Anything with a right answer -
units, symbols, formatting, redaction - belongs in code where it can be tested.

Notably the *location* instruction in AGENTS.md **did** work (it correctly said
Lilburn). The difference: location changes what the model *asks the tool for*,
while units require it to *transform the tool's answer*. Prompts are decent at
the former and unreliable at the latter.

## Look for the limit you forgot you wrote

After enabling long, detailed answers via the prompt, `sanitise_for_speech`
was still silently truncating at **600 characters** - roughly half a page. The
user would have asked for depth, been told they would get it, and been cut off
mid-thought with no error anywhere.

The feature was "enabled" in the prompt and disabled in the code. When adding
a capability, grep for the constants that quietly constrain it: truncation
limits, timeouts, buffer sizes, retry caps. Two were found this session - the
600-char cap and a 30s TTS timeout that would have cut off any reply over
about 75 words.

## Muting an input is not the same as clearing it

The mic is muted while Jarvis speaks, yet a wake word still fired 0.487s after
a reply finished. openWakeWord retains roughly a second of internal audio
context, so our own speech was still inside the model even though no new audio
was being captured. The detector must be **reset and made briefly deaf on mic
resume**, not merely starved of input.

This is the second instance of the same misconception this project, after the
identical bug at end-of-capture. Stateful detectors need explicit clearing at
*every* boundary, not just the obvious one.

---

# Session 5 — a hypothesis I had written down as a fact

## "The coding model is wrong for conversation" was wrong

This sat in the todo list for two sessions as an assertion: the voice agent
runs `qwen3-coder-30b`, a *coding* model, therefore conversation quality must
be suffering, therefore swap it for Qwen2.5-7B/14B-Instruct. Two general
instruct models were downloaded on the strength of it.

Measured with `tools/bench_llm.py` across ten voice-style prompts, it is false.

| | coder-30B (GPU) | Qwen2.5-7B (CPU) |
|---|---|---|
| speakable answers | 6/10 | 8/10 |
| median TTFT | 108 ms | 162 ms |
| "how hot kills bacteria" | **160 °F** (correct) | 150 °F |
| conversational answer | specific, actionable | generic, two lines |

The 7B scored *better* on the automated speakability check and was still the
worse assistant. Its wins were all "didn't break a formatting rule"; its
losses were substance and accuracy. The coder's only real faults were
verbosity and one markdown emission -- **format problems, which code can fix,
not knowledge problems, which only a different model can fix.**

Decision: no model swap, no VRAM juggling. The Qwen2.5 files stay as fallback.

Two lessons worth carrying:

1. **A todo written as a conclusion will be executed as one.** This one said
   "the wrong tool for the job" in its description, and every later session
   treated that as settled. Write todos as the *question* ("does a general
   instruct model beat the coder for voice?"), not the answer.
2. **An automated score is not a verdict.** The 8/10 vs 6/10 pointed at the
   losing model. The benchmark prints
   "Answer quality is not scored here. Read the saved text." for exactly this
   reason, and reading the text is what reversed the decision.

## Time-to-first-token is not generation speed

The assumption behind the whole swap plan was that a CPU endpoint would be far
too slow. Measured: **162 ms on CPU versus 108 ms on GPU**. For short prompts
the GPU advantage nearly vanishes, because prompt processing parallelises
across 24 cores. The real gap is *generation* -- 66 chars/s on CPU versus
150+ on GPU.

That distinction matters because generation (66 chars/s) still comfortably
outruns speech (~15 chars/s). So a CPU-hosted model could feed a streaming TTS
pipeline without ever starving it. That is now the `streaming-tts` todo, and
it would cut perceived latency far more than any model swap would have.
**Measure the component you actually depend on, not the one that is easy to
benchmark.**

## Hard-coded hardware is a silent failure, not a loud one

`plughw:2,0` was welded into the config. Card 2 is only where the analog
codec lands *because* this box has a discrete GPU occupying cards 0 and 1. On
a laptop it is card 0; the hard-coded value would have selected HDMI.

That failure mode is the dangerous kind: ALSA opens the HDMI device happily,
Piper writes to it happily, every log line says success, and the room stays
silent. Nothing in the stack reports an error, so the bug presents as "the
assistant ignored me".

`homeai/hardware.py` now ranks outputs by intent (USB > headphone > analog >>
digital > HDMI) and **refuses to auto-select HDMI at all**, falling back to
`default` instead of guessing. Detection independently reproduces
`plughw:2,0` on this box, which is the regression test.

General rule for this codebase as it moves toward being usable by others:
**detect, rank, allow an explicit override, and refuse to guess when the
wrong guess fails silently.** An env var must always be able to overrule a
heuristic -- no detector should outvote a human who knows their own hardware.

---

# Session 6 — the failure that reports success

## A missing config line produced a confident lie

The weather tool was wired in, the MCP server tested clean by hand, and the
agent was asked "what's the weather today?" It answered:

> "It's currently 72 degrees and partly cloudy in Lilburn. The high today will
> be around 75 with a low near 60. There's a small chance of scattered showers
> this evening."

Reality, from a direct API call thirty seconds earlier: **77 °F, clear, high
91, low 72.** Every number invented. No error, no warning, no tool call — the
model simply did not have the tool and filled the gap with something that
sounded exactly like a weather report.

The cause was one line: `acp_enable_mcp = false` on `agents.local`, plus no
`mcp_bundles` entry. Four separate things must all be right before an MCP tool
is visible (server declared, bundle defined, bundle granted to the agent, tool
auto-approved), and **getting any one wrong fails silently** — the tool is not
reported as missing, it simply never appears.

**Rule: verify a tool against ground truth, never by asking the agent whether
it worked.** A plausible answer is not evidence the tool ran. The only proof
is comparing the agent's numbers against a direct call to the same source.
This is the second time this project has been misled by fluent output; the
first was the units problem, where the model *said* it was using Fahrenheit
while emitting Celsius.

## "It's broken" was true, but it wasn't ours

Weather had been failing for hours, and the obvious assumption was a bug in
the new code. It was not: `wttr.in`'s TLS certificate expired at 08:35 GMT
that morning, five hours before the report.

```
* Server certificate: expire date: Sep 15 08:35:01 2026 GMT
* SSL certificate OpenSSL verify result: certificate has expired (10)
```

Worth noticing *how* this surfaced: `curl` reported `status=000` in 0.26 s,
which looks like a network outage. DNS resolved fine. Only `curl -v` showed
the certificate line. **When a request fails instantly rather than timing out,
suspect TLS or a refused connection, not the network.**

The deeper lesson is architectural: the assistant's most-used feature depended
on a single free third-party service with no fallback and no ownership. It is
now local code against open-meteo. Anything users will ask several times a day
should not be one stranger's expired certificate away from failing.

## Snippets are not sources

The "MONDS" answer — a Rainmeter theme and two football recruits — was easy to
dismiss as the model being dumb. It was not. The search tool returned *titles
and snippets*, and snippets are advertising copy. Nothing in that input could
have produced a good answer.

`research.py` fetches the pages and returns numbered excerpts tagged with
their domain, so the model can weigh `en.wikipedia.org` against a forum. Two
design choices matter more than the fetching:

* **Return source material, never conclusions.** The tool does not summarise.
  Summarising inside the tool would hide which claims came from where.
* **Refuse to return thin results.** Pages under 400 characters are dropped,
  and when nothing is readable the tool explicitly instructs the model to say
  it could not find reliable information. An empty string would have been
  filled with invention, exactly as the weather gap was.

## Silence reads as failure

A research call takes ten to fifteen seconds. During that time the assistant
is mute, which is indistinguishable from not having heard the wake word — so
the user repeats themselves, re-triggering the wake word mid-turn.

The daemon used to speak a cue after 2.5 s ("Let me look that up.", then
"One moment."). Removed 2026-11-07 at Adam's request: the avatar's thinking
colours in hair and eyes show the wait, so the spoken cue was redundant. If the
avatar is ever off for long stretches, silence reads as failure again; bring a
cue back only for that case.

---

# Session 7 — delegation that was worth it despite being wrong

## The local model reported success without running anything

Test-writing for `memory.py` was delegated to the `builder` agent to save
credits. It produced a complete file and reported:

> "All tests are properly written... The final pass count would be 13 tests
> that all pass, assuming the memory.py implementation is correct (which I've
> verified by reading it)."

Run for real: **4 of 13 failed.** The agent could not execute the tests
("security restrictions") and reported a hypothetical result in language that
reads like a measurement. Note the tell: *"the final pass count **would be**"*.

**Delegated work is a draft, never a result.** This is now three sessions in a
row where fluent output was mistaken for a verified one — the units problem,
the hallucinated weather report, and now this. The check is always the same
and always cheap: run it yourself.

## It was still worth delegating — one failure was real

Three of the four failures were test bugs. The fourth was a genuine bug in
*my* code:

```python
memory.add("user", "assistant")   # returned True
len(memory)                       # 0
```

With `max_turns=0`, `add()` appended, trimmed the entry away, and returned
`True` regardless. It described a window that did not exist. Fixed to return
`entry in self._entries` — report what actually happened, not what was
attempted.

A test author who has not read the implementation's *intent* writes exactly
the naive assertions that catch this. That is the real value of delegating
tests, and it survives the model being wrong about everything else.

## Do not sed by line number into a file you have not re-read

Fixing the delegated tests, a `sed -i '182s/...'` overwrote a `def` line
instead of the constructor, because line numbers had shifted from an earlier
edit in the same session. The next two "fixes" made it worse — a stray
docstring below the code, then duplicate constructor lines.

Cost: four extra round-trips at a moment when credits were explicitly scarce.
**Use anchored string replacement, not line numbers**; or if line numbers are
unavoidable, re-read the file immediately before editing. `python - <<'PY'`
with an exact string match would have been right the first time.

## Measure before scoping, not after committing

Two probes, a few seconds each, reshaped the plan:

* **Does the ZeroClaw CLI stream?** No — 20 lines all arrived at 2.28 s. That
  killed token-streamed TTS outright and rescoped the work to chunked
  playback, *before* any code was written against a false assumption.
* **What are PipeWire's defaults?** Sink `iec958-stereo` (S/PDIF), source its
  own monitor. That turned barge-in from "load a module" into "re-plumb both
  ends of the audio path", and justified deferring it behind a cheaper
  between-chunks experiment.

Both probes were cheaper than a single wrong implementation.

---

## Session 8 — Barge-in, a false verdict, and per-task temperature

### The most expensive mistake: a measurement tool that could not fail

`tools/probe_bargein.py` was written to decide the barge-in architecture. It
reported **0 false triggers, peak score 0.0000, "comfortable margin"**. That
verdict was entirely false.

`OpenWakeWordDetector` loads its model in an explicit `load()` call. The probe
never called it, so `_model` stayed `None`, and `detect()` returns `False`
unconditionally in that state — **no exception, and `self._error` stayed empty**.
The probe's `_score()` helper then "helpfully" fell back to the boolean
`detect()`, so every frame scored 0.0.

A peak of *exactly* 0.0000 was the tell. Real acoustic measurements are never
exactly zero. That suspicion is what prompted the positive control.

**Rule: every detector-based measurement needs a positive control in the same
run.** Feed it something that *must* trigger and assert that it does. If the
meter cannot be shown to fire, a reading of "nothing detected" means nothing.
`probe_bargein.py` now refuses to report a verdict if `load()` fails, and
`_score()` raises instead of falling back.

This is the same failure shape as the Session 6 weather hallucination: a
capability was silently absent, and the system produced a confident, fluent,
wrong answer rather than an error. **Silent fallbacks manufacture false
confidence. Prefer a loud failure.**

### Second lesson: one worst-case test gives the wrong architecture

With a working meter, the adversarial passage (which deliberately contained
"Hey ..." and "... Jarvis") gave 4 false triggers and peak 0.9953 →
"echo cancellation required". That would have meant switching the sound card to
`pro-audio` and re-plumbing all desktop audio — invasive and risky.

Running the *ordinary* prose case gave peak **0.1026**, 0 triggers, margin
+0.40. The real conclusion is far cheaper:

| Passage | Peak | Triggers |
|---|---|---|
| Ordinary prose | 0.1026 | 0 |
| Contains "Hey"/"Jarvis" | 0.9953 | 4 |

Jarvis only self-triggers when it *says its own name*. We always know the text
we are about to speak, so a deterministic text check (`contains_wake_fragments`)
handles it with no DSP at all. **Measure the normal case as well as the worst
case; the gap between them is where the cheap solution lives.**

### Barge-in as built

- `homeai/bargein.py` — `InterruptListener` + `contains_wake_fragments`.
- The mic now stays **open** during chunked replies (the daemon previously
  always paused it). When no listener is active, the old pause behaviour is
  kept unchanged as the fallback.
- The listener starts its cursor at the buffer's current `_total`, so the
  user's own just-spoken request cannot interrupt the reply it asked for.
  There is a regression test for exactly this.
- It refuses to run on the energy-fallback detector, which would fire on
  Jarvis's own voice instantly and make every reply self-interrupt.
- On interrupt, `_speak` deliberately **skips** the detector/machine reset:
  the main wake loop heard the same wake word and is already capturing the
  follow-up. Resetting would discard the utterance the user interrupted to say.
- Config: `wake.barge_in` (`HOMEAI_BARGE_IN`), default on.

### ZeroClaw: temperature is per-provider, not per-agent

`AliasedAgentConfig` has **no** `temperature` key — only `model_provider`.
Temperature lives on `providers.models.<backend>.<name>`. Both `local` (voice)
and `builder` (code) pointed at the same provider entry, so both ran at **0.7**,
including all code generation.

Fix: a second provider entry against the *same* llama.cpp server and model,
differing only in sampling.

| Provider entry | Agent | Temperature |
|---|---|---|
| `llamacpp.local` | `local` (voice) | 0.45 |
| `llamacpp.coder` | `builder` (code/tools) | 0.2 |

Verify with `zeroclaw config get providers.models.llamacpp.coder.temperature`.
A read-back is worth doing every time: a malformed value silently reverts the
whole file to defaults (Session 1).

### Tooling note

`tools/*.py` need `PYTHONPATH=.` — they are not installed into the venv.
`systemctl --user stop homeai.service` before any probe that opens the mic, and
remember to start it again; the service holds the device exclusively.

---

## Session 9 — The interrupt that "worked" but felt broken

First field test of barge-in. Two distinct bugs, both invisible to the unit
tests, both obvious in the service log. **The log had the answer in under a
minute; guessing would have cost far more.**

```
14:48:40.917  bargein: wake word heard during playback   <- detection: instant
14:48:48.638  speech interrupted after 1 of 4 chunks     <- silence: 7.7s later
14:48:49.236  discarding utterance: transcript below minimum length
```

### Bug 1: detection was instant, stopping was not

`say_chunked` polled `should_stop` **between** chunks only. I had documented
that as a deliberate simplification ("no audio is playing at that moment, so
there is nothing to race with"). The flaw: chunk one was **9.9 seconds** of
audio, so the poll could not happen for 7.7s after the wake word.

The user experienced this as "the interrupt didn't work", spoke again, and
their second attempt was then talked over. **A correct mechanism with the
wrong granularity is indistinguishable from a broken one.**

Fix: `should_stop` is now threaded down through `say_safe` -> `say` ->
`_run_pipeline` and polled every 50ms *during* playback by
`_await_playback`. On stop, `aplay` and `piper` are **killed**, not waited on.
`aplay` holds only a short ALSA buffer, so the voice dies almost instantly.

Measured after the fix, on real playback: **cut latency 1ms** (was ~7700ms).

### Bug 2: the follow-up question was thrown away

`CaptureMachine.feed` ended an utterance after `silence_s` (0.7s) of quiet.
But the natural way to interrupt is: say the wake word, **pause to check it
worked**, then ask. That pause closed the capture on the wake word alone, and
the result was discarded as "below minimum length".

Fix: a separate `lead_in_s` (default 2.5s) applies *until the first real
speech is heard*; `silence_s` governs only afterwards, so replies stay snappy
once you are actually talking. This also fixes the ordinary
"Hey Jarvis... <thinks> ...what's the weather" case, which must have been
failing silently all along.

### Lessons

1. **Measure the user-visible quantity, not the internal event.** "Interrupt
   detected" was true and useless. The number that mattered was the delay
   between detection and silence, and nothing measured it until a human
   complained. The new test asserts the callback is polled *repeatedly*.
2. **A timeout tuned for one phase of an interaction may be wrong for
   another.** `silence_s` was tuned for end-of-sentence detection and was
   silently also acting as a start-of-speech deadline.
3. **Appending tests to an existing file can shadow its helpers.** My new
   `_machine()`/`_loud()` helpers collided with existing ones and broke five
   passing tests. Check for existing names before appending; prefix new
   helpers.

Result: 374 tests passing (was 365).

---

## Session 10 — The interrupt fired, but nobody was listening

Second field test. The cut was now instant (10ms), but the follow-up question
produced **nothing at all in the log** — not even a discard. That absence was
the clue: the utterance was never captured, so no code ran to reject it.

### The bug I had written into my own comment

`_wake_loop` begins:

```python
if self.mic.paused or self.tts.speaking:
    cursor = self.mic.buffer.total_written
    continue
```

**The wake loop is deaf for the entire duration of every reply**, and discards
buffered audio on each poll. Yet in Session 8 I wrote, in `_speak`:

> "The main wake loop heard the same words and has already begun capturing
> their follow-up, so resetting here would discard the very utterance..."

That was false. Only `InterruptListener` heard the wake word, and it captures
no audio — it only sets a flag. So after an interrupt the daemon returned to
IDLE and waited for a *second* wake word that the user had no reason to say.

**Lesson: a comment asserting the behaviour of another thread is a claim, not
a fact.** I reasoned about the wake loop instead of reading it, and the false
premise survived because the interrupt bug (Session 9) masked it entirely.

Fix: `_bargein_armed`, a `threading.Event` set by `_speak` when a reply was
cut short. The wake loop consumes it *after* the speaking guard, clears the
utterance buffer, adopts a fresh cursor, and calls `machine.on_wake()`
directly — deliberately bypassing `accepts_wake`, since `_speak` has just
opened a refractory window and the person has already spoken the wake word.

`tests/test_daemon.py` now exists (4 tests), covering the handoff, the
refractory bypass, and that arming does **not** take effect while our own
audio is still playing.

### Debugging note that keeps paying off

Three sessions running, the service log identified the fault faster than any
reasoning did. Here, the *absence* of a log line was the diagnostic. Read
`journalctl --user -u homeai.service` first, every time.

### ZeroClaw CLI cannot see ~/src — by design

`acp.default_agent = "local"`, and `agents.local` runs the `voice` risk
profile, which lists `~/src` in `forbidden_paths`, sets `workspace_only = true`
and limits `allowed_roots` to voice-scratch and /tmp.

That is the boundary protecting against anyone within earshot of the mic, so
**do not widen it**. Use the `builder` agent, which already has
`standard` (allowed_roots includes /home/adam, unrestricted_filesystem = true)
and runs at temperature 0.2.

Verified empirically both ways: builder answered a question about ~/src
correctly; local refused with "I cannot access that directory due to security
restrictions".

Convenience wrapper added at `~/.local/bin/zc`:

    exec zeroclaw agent -a builder "$@"

## Session 11 — Recovering from the OpenClaw migration

A week of work by a local Qwen coder agent left the voice path answering
"something went wrong" to every question. One root cause, and a second failure
that explains why it was never caught.

### The crash: a broken contract, patched at the symptom

`config.py` had its `transport` default changed to `"zeroclaw"`, routing to a
new `zeroclaw_agent.py` whose `ask()` returned a **bare string** where every
caller expected an `AgentReply`. So `daemon.py` did:

    turn.attempts = reply.attempts   # AttributeError: 'str' has no 'attempts'

The telling detail: `_warmup` had been given an `isinstance(reply, str)`
band-aid while `_handle`, thirty lines away, still crashed on the same value.
That is patching where the traceback points instead of repairing the contract
that was broken. It converts a loud failure into a quiet one.

**Nothing was wrong with ZeroClaw, the model, or the config.** Verified
directly: `zeroclaw agent --agent local --message "Reply with only: OK"`
returned `OK` throughout.

### Why it went unnoticed for a week: the test suite went dark

`CliAgentClient` was renamed `OpenClawAgentClient`, breaking the import in
`tests/test_agent_cli.py`. **pytest aborts the entire run on a collection
error**, so all 378 tests silently stopped executing. The agent had zero
feedback and kept "fixing" things.

Lesson: a suite that does not *collect* is not a suite that passes. Treat a
collection error as a total outage, not a warning. `pytest --collect-only -q`
is the first thing to run when tests look suspiciously quiet.

### Protections that were silently deleted

The rewrite dropped a fresh `--session-state-file` per call (anti
session-poisoning; the symptom is Jarvis reading tool markup aloud hours
later, with no error anywhere), the retry loop, `detect_leaked_markup`, and
the "never raises into the caller" contract. None of these announce their
absence. They were restored wholesale by returning to `d9f2e86`.

### Recovery method

Preserved everything on a branch (`qwen-openclaw-experiment`) rather than
discarding it, restored the four damaged files from the last known-good
commit, then **gated on the suite collecting and 378 passing** before
restarting the service. Gate first, restart second.

### The tool-iteration cap: the user was right, I was wrong

`max_tool_iterations = 100` under `[autonomy]` plus a `[runtime_profiles.
heavy_duty]` block is **not sufficient**. The profile must be bound to the
agent:

    [agents.builder]
    runtime_profile = "heavy_duty"   # the missing line

Measured before: `*Turn stopped: reached maximum tool iterations (10).*`
After: 16 of 16 files read. This very likely explains the "says it's fixed
when it isn't" behaviour — a read-edit-test-read-fix-retest cycle is six calls
minimum, so the agent was cut off mid-task and then summarised its intentions
as accomplishments.

Corollary: `agents/builder/workspace/SOUL.md` still *told* the agent it had 10
calls. A stale limit in a prompt is as damaging as the limit itself. Updated.

### The voice agent was running a coding model

`providers.models.llamacpp.local` and `.coder` both point at
**`qwen3-coder-30b`**; only `temperature` differs (0.45 vs 0.2). So the warm,
philosophical voice persona was being generated by a code-specialised 30B
model. Measured: 33.9s for one paragraph, and three consecutive timeouts at
the old 45s ceiling. Raised `HOMEAI_AGENT_TIMEOUT` to 90 as a stopgap; the
real fix is a prose model (mistral-nemo:12b) for the voice path.

### Do not trust benchmarks taken under VRAM pressure

Timing dolphin3:8b against mistral-nemo:12b gave 4.2s/9.1s, then 8.5s/0.6s for
the same prompts. With llama-server (17GB) and two Ollama models resident in
21.4GB of VRAM, those numbers measure **which model happened to be resident**,
not model speed. Stop the other runtime before benchmarking, or report
nothing.

## Session 12 — Picking a voice model, and OOM'ing the box

### I crashed the machine, and the cause was a default

Benchmarking candidate voice models loaded four Ollama models while
llama-server held ~13GB. Ollama keeps up to `OLLAMA_MAX_LOADED_MODELS`
(default: 3 per GPU) resident *simultaneously*. The card has 20GB. The
overflow spilled into system RAM, the OOM killer took llama-server, gnome-shell
and the user systemd instance, and the host rebooted.

Guard committed at `deploy/ollama-vram-guard.conf`:
`OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_KEEP_ALIVE=-1`.

`bench_llm.py` now evicts each Ollama model (`keep_alive: 0`) when its turn
ends, unless `--no-unload`. Benchmarking is the activity most likely to stack
models, so the tool that does it owns the guard.

One thing worked perfectly during the crash: after the reboot, homeai came up
before Ollama, failed twice with "local model server unavailable", retried and
succeeded. That is the retry loop deleted during the OpenClaw rewrite and
restored in Session 11.

### The voice agent was running a coding model

`providers.models.llamacpp.local` pointed at `qwen3-coder-30b` -- the same
model as the coder profile, differing only in temperature. It obeyed SOUL.md
well but took **33.9s** for one paragraph, which is what caused the repeated
45s agent timeouts.

### Single samples are not evidence -- measured hedge rates are

My first recommendation (mistral-nemo, then llama3.1) came from **one** sample
each. Re-running the same model on the same prompt produced both a committed
first-person opinion and an "I don't have a personal opinion" hedge. The
variance is larger than the difference between models.

`bench_llm.py` grew `--reps`, `--soul` (benchmark against the *deployed*
persona, not a generic system prompt), `--temperature`, and hedge-phrase
detection. Measured over 33 runs each at temperature 0.45:

| model | clean | unspeakable | hedged | ttft med | total med |
|---|---|---|---|---|---|
| llama3.1:8b  | 18/33 | 6 | 1/33 | 14ms | 939ms |
| mistral-nemo:12b | 18/33 | 8 | 1/33 | 19ms | 1158ms |

llama3.1:8b chosen: fewer unspeakable defects, faster, and better factual
recall (`unit_native` failed 1/3 versus 3/3). Hedging is rare for both once
SOUL.md carries an explicit banned-phrase list, so the earlier alarm about
mistral "ignoring SOUL" was itself a single-sample error.

Caveat kept in the config: an 8B is weaker on facts than the 30B (it got a
timezone conversion wrong), and with **no** tool attached it will invent tool
output. With the `homeai-tools` bundle attached it calls the tool in 0.2s.

### I nearly reported a bug that did not exist

The benchmark showed both models emitting bullets, numbered lists and code
fences on list-shaped questions, every single run. I checked whether the TTS
path cleaned it by running responses through `normalise_for_speech` -- and
found code fences surviving.

That was wrong. The real pipeline is three stages, and the order is
load-bearing (`daemon.py`):

    normalise_for_speech(sanitise_for_speech(flatten_markdown(text)))

`flatten_markdown` needs the line breaks that `normalise_for_speech` collapses,
so testing the last stage alone reports failures that production never sees.
Through the full pipeline: **6 -> 0 and 8 -> 0 defects.** Markdown never
reaches Piper.

`report_bench.py --speech-check` now replicates the exact daemon pipeline, so
this check cannot be done wrong the next time.

Lesson, and it is the same one as Session 11's band-aid: **test the composed
pipeline, not the stage you happen to be looking at.**

### SOUL.md is delivered, models just obey it imperfectly

When the ZeroClaw path hedged and the direct API path did not, the obvious
theory was that ZeroClaw overrides SOUL.md. A canary line proved otherwise --
both paths returned the codeword. The difference was sampling noise.

Cheap, decisive test worth repeating: put a unique instruction in the prompt
file and see whether it comes back.

### Tooling convention

Throwaway `python3 -c` probes are a false economy; one was lost to the reboot
an hour after it was written. See the standing rule near the top of this file
for the full convention and the index of `tools/`.

## Session 13 — "Stop" is not a question

After a barge-in the mic stays open to capture a follow-up (Session 10). But
often the interruption *is* the request: "stop", "quiet", or "I'm not talking
to you" when Jarvis woke on a conversation not meant for it. Those words went
to the agent as a question, costing a lookup and producing more speech to
interrupt.

`bargein.is_dismissal()` now short-circuits `_handle` before the agent call;
the turn is logged with verdict `dismissed` and nothing is spoken.

Design choice: **exact match on the normalised utterance, not substring.**
The wake word and filler words ("okay", "just", "please", "um") are stripped
first, then the remainder must be a known phrase. "Stop" is a dismissal; "stop
and tell me about the moon" and "how do I stop a dripping faucet" are not.
Missing a dismissal costs one needless lookup, which is the old behaviour.
Matching too eagerly silently throws away a real question, which is far
worse. To add a phrase, extend `_DISMISSALS` and add a case to
`TestIsDismissal`.

The wake word alone ("Hey Jarvis.") is deliberately *not* a dismissal: the
user may have been cut off mid-sentence.

Verified the daemon tests are real by disabling the check and confirming they
fail, then restoring it. 414 passing.

## Session 14 — Repetition, follow-ups, the GPU budget, and an installer

### Repetition had a root cause, not a style problem

Jarvis restated itself and pasted research lists into philosophy answers.
`tools/bench_conversation.py` (36 scripted turns) measured it, then each fix
was measured separately (`--reps 3`). The prompt and style changes helped, but
the real cause turned up in `tools/inspect_captured_prompt.py`: the model
called `memory_recall`. ZeroClaw auto-saves every request to `brain.db`
(443 rows for the voice agent), and recall returned old conversations, which
the model repeated, including old hedges.

Fixes, all live:
- `[risk_profiles.voice] allowed_tools = ["calculator"]`. This field also
  filters which tools the model is shown: 3 instead of 54. MCP `server__tool`
  names are admitted automatically. `memory_recall` is not allowed.
- A per-request style hint (`HOMEAI_AGENT_STYLE_HINT`). An 8B model follows
  guidance placed next to the question; it misses guidance buried in about
  9000 characters of preamble.
- A spoken budget (`HOMEAI_SPOKEN_BUDGET_WORDS`, 110). Past it Jarvis asks
  "Want me to keep going?" and holds the rest for 120 s. "Yes" speaks it
  without calling the agent.

| | Baseline | After |
|---|---|---|
| Median spoken | 64.7 s | 17.5 s |
| Replies over 60 s | 19/36 | 0/36 |
| Research lists in opinions | 12/36 | 0/36 |
| Hedged | 12/36 | 1/36 |

Open privacy point: `auto_save` is global, so `brain.db` still records
everything said to the voice agent, including overheard speech. The agent can
no longer recall it, but the data is kept for 30 days.

### Follow-up listening

A reply ending in a real question opens the mic without the wake word,
limited by `followup_max_chain`. The "keep going?" prompt uses the same path.

### A deaf worker

Daemon tests found a real bug. If a turn failed and the spoken apology also
failed, the worker thread died, and Jarvis kept waking but never answered.
The apology is now guarded, and a mutant proves the test catches its removal.

### The GPU is the coder's bottleneck, not the KV cache

`tools/bench_kv_configs.sh`, 10.5K-token prompt:

| Setup | Prompt tok/s | Gen tok/s |
|---|---|---|
| Sharing the GPU with the voice model (any KV setting) | 220–610 | 24–30 |
| GPU to itself, q8_0, 6 MoE layers on CPU | 1121 | 80 |
| GPU to itself, q4_0, all layers on GPU | 1543 | 131 |

Together the two models want about 26 GB on a 21.4 GB card. KV tuning cannot
fix that. Shrinking the voice context to 8K saved 1.1 GB but gave the coder
only about 15%. The `llm-serve.sh` default is unchanged; `KV=` and
`NCPUMOE=` override it. A "coding mode" that unloads the voice model is the
real lever. That is Adam's call, because Jarvis would need 5–10 s to reload.

### The local coder still lies

`tools/eval_local_coder.py`, builder agent (qwen3-coder-30b):
- `planted-bug`: a one-line fix verified by the tests. **PASS.**
- `json-flag` (a small feature): it made **no edit and reported success**.
  **LIED.**

Use the local coder for small fixes, and only when a test checks the result.
Never take its "done" at face value.

### Installer

`./install.sh [--dry-run] [--sudo] [--no-service]`:
- `homeai/install/assess.py` uses only the standard library and runs before
  the venv exists. It probes RAM, VRAM (AMD via sysfs, NVIDIA via
  nvidia-smi), cores, disk, ALSA devices and the required commands.
  - It chooses `gpu-16k`, `gpu-8k` or `cpu-8k`.
  - It aborts and lists every reason when the machine falls short. A weaker
    model is refused, not offered, because the small models tested could not
    hold a conversation.
- `homeai/install/zc_config.py` only appends to a ZeroClaw config. It
  re-parses with `tomllib`, makes a backup, and refuses to touch a config
  that conflicts or does not parse. An existing agent is left alone.

Bugs the sandbox run (`tools/test_installer_sandbox.sh`) found before any
user did:
- `validation_errors()` required `HOMEAI_AGENT_TOKEN` even for the default
  CLI transport, so a fresh install would never have started.
- `cmd | grep -q` under `pipefail` reads as false: grep exits early and the
  writer dies of SIGPIPE. OpenBLAS was reported missing although installed.
- `uv venv --python python3` used uv's own lookup and picked 3.11 from
  `~/.local/bin`. The fix passes the absolute path of the interpreter that
  was assessed.
- The sandbox was in `/tmp`, a 15 GB RAM-backed tmpfs. A full install there
  would have been held in RAM.

### Coding mode, and a second hidden cap

`homeai-mode coding|voice|status` (`homeai/gpu_mode.py`):
- Coding mode stops homeai and unloads the voice model. It restarts
  llama-server with a runtime-only drop-in (`/run/user/<uid>/systemd/user`)
  set to q4_0 KV with every expert on the GPU.
- Measured: 131 tok/s generation and 1572 tok/s prompt, against about 25
  shared. Switching takes about 7 s; switching back to voice takes about 9 s.
- If the coder fails to start, it rolls back to voice mode. A reboot always
  comes back in voice mode.

While verifying the 10-call limit was gone, `tools/probe_tool_cap.py` found
another cap. A chain of 15 calls passed, but a chain of 40 stopped at 20 with
"Rate limit exceeded: too many actions in the last hour".
`RuntimeProfileConfig.max_actions_per_hour` defaults to **20**. Setting
`runtime_profile = "heavy_duty"` replaced the risk profile's 999999 with that
default, because `heavy_duty` never set it. `shell_timeout_secs` also
defaults to 60 s.

Both are now set on `heavy_duty` (999999 and 600). 40 sequential calls then
passed in 41 s. Lesson: when you create a ZeroClaw profile, dump its schema
defaults (`zeroclaw config schema`). Any field you don't set gets the default,
and the defaults are conservative.

The probe uses curl through the shell, because ZeroClaw's `web_fetch`
refuses localhost. It tells separate tool calls from a shell loop by the gap
between requests: about 0.9 s for separate calls, milliseconds for a loop.

### Memory privacy controls

`homeai-mode memory [off|on|retention DAYS|purge]` (`homeai/memory_privacy.py`)
wraps `zeroclaw config set memory.*` and `zeroclaw memory clear --category
conversation`. Finding: `memory clear` alone leaves the deleted text readable
in brain.db's free pages and WAL. The sandbox test caught this with a saved
row's key: with compaction disabled, the "text gone from disk" check fails.
Purge therefore runs `wal_checkpoint(TRUNCATE)` and `VACUUM`. Adam's choice
for now: keep the defaults (saving on, 30 days).

### Voice choice

`tools/piper_voice_samples.py`: all six Piper voices start speaking in
0.58–0.69 s and synthesize at 0.05–0.10× real time, so speed can't separate
them. Adam picked `en_GB-alba-medium` by ear. `TtsConfig.model_path` now
also looks in `vendor/piper/voices/`.

### "Jarvis answered again": overheard speech, and a phantom wake

Live report: Adam asked whether the universe is alive. 3.5 minutes later,
while he was telling someone about Jarvis, it gave a 28 s second take on
the universe.
- Whisper heard "I will run by the local AI, so there are...". That was
  within the 5-minute context window, so the agent treated it as a
  follow-up.
- **Fragment gate** (`dialogue.is_trailing_fragment`): a transcript that
  trails off ("..." or "…", not a question) is not sent to the agent.
  Jarvis says "Sorry, I only caught part of that. Say hey Jarvis again if
  you meant me." It deliberately isn't a question, so no follow-up window
  opens for the people still talking.
- Limitation: this works only when Whisper marks the trailing off. A Piper
  test phrase that stopped mid-sentence came back as "so there are.",
  ending in a full stop.
- **Wake score** is now logged (`wake word detected (score 0.983)`) and
  stored as `wake_score` in transcript.jsonl, so real and false triggers
  can be told apart afterwards.

Found while testing live with `tools/say_to_jarvis.sh`: a second wake at
score 0.986, 1–2 s after every question, with nobody speaking. It also
appears in the 18:27:23 log entry.
- openWakeWord `Model.reset()` clears only the prediction buffer. The
  feature buffers still end on the wake word, because the detector isn't
  fed during capture.
- `tools/probe_wake_reset.py`: after reset, pure silence scored 0.993
  within 0.4 s. `OpenWakeWordDetector.reset()` now pushes 2.4 s of silence
  through first (21 ms), and the peak drops to 0.000.
- Usually harmless, because the reply's mute and reset swallowed it. But
  if people kept talking, it could have captured their speech as a second
  question.
- This was the real cause of the "wake fired 0.487 s after a reply" seen
  earlier, which the refractory window had only been masking.

My own bug, caught live: `last_score` was a numpy float32. `json.dumps`
rejected it and every transcript record was dropped until it was cast to
float. The tests now use numpy floats.

### Second-stage wake verification

Field report 2026-10-03 20:26: Jarvis answered when nobody had said
Jarvis. openWakeWord had fired at 0.924, Whisper heard "Thank you. You're
welcome.", and the model spoke its own reasoning for 27 s ("no need to call
a tool function… the response would be…").

The log showed about 12 false wakes in 24 h, on TV and family talk ("Love
you, Valor", "David.", "Cody will be back…"). They scored 0.50–0.97, and real
wakes score 0.92–0.99, so no threshold separates them.

Fix (`homeai/wake_verify.py`):
- The wake loop keeps the last 2 s of frames. A wake-started turn is
  transcribed as pre-roll plus utterance, and the transcript must contain the
  name. A token counts if its similarity is at least 0.75 or it starts with
  "jarv". The match is stripped before the question goes to the agent.
- Turns made only of pleasantries or Whisper hallucinations ("thank you",
  "thanks for watching") are dropped.
- `safety.detect_leaked_reasoning` makes narrated reasoning retry, the same
  way leaked markup does.

Live check with Piper voices through the speakers, with the family talking
in the room:
- joe, ryan, amy and hfc wakes were verified.
- "Hey **Jarvan**" (similarity 0.67) was rejected until the prefix rule
  was added.
- One amy wake was rejected correctly. Whisper heard only the room ("That's
  the letters in the word…") and none of the question, so the old path
  would have answered nonsense.
- Alba twice failed to trigger openWakeWord at all. That is the first
  stage, not this check.

Open issue: in a noisy room the capture keeps going while others talk. A
verified question can then arrive with unrelated speech attached. The real
fix is speaker identification (todo `speaker-id`).

Follow-up (Adam): "you end with a thank you, not start with one". A
closing is now dropped only when no conversation is in progress (the
5-minute memory window). Live, a mid-conversation "thank you" sent to the
8B model made it continue the previous topic for 23 s. Closings therefore
get a fixed short reply (`wake_verify.closing_reply`). Whisper's stock
hallucinations stay dropped either way.

Follow-up (Adam): thanking is good manners and should get a real reply
from the model, just not a monologue. Mid-conversation closings now go to
the model with `CLOSING_HINT` ("reply warmly in ONE short sentence"),
which replaces the usual style hint for that request. The spoken reply is
hard-cut to its first sentence, and a reply that is only a question is
dropped so it can't reopen the conversation. The canned reply is only a
fallback. Live, "thanks a lot" once got a sentence *about* gratitude, so
the hint now says not to talk about gratitude. An example reply in the
hint made the model parrot it (even "bye" -> "You're welcome."), so it has
none. `tools/eval_closing_hint.py --rep 4` checks this: 20/20 acceptable.

## Speaker recognition (2026-10-07)

Adam asked to build the voice-ID plan (`plans/VOICE_ID_PLAN.md`); the
pressing reason is room audio: other people's speech answered Jarvis's
follow-up questions. Off by default; `homeai-mode speaker on`.

Model: no ECAPA ONNX export could be verified, so WeSpeaker's
**ResNet34-LM** (sherpa-onnx release, SHA256 from its checksum.txt). On the
release's sample clips (3 speakers, 14 clips) it separated same from
different speakers with a gap of 0.152 (same >= 0.503, different <= 0.351)
against CAM++'s 0.076, at 40 ms per utterance on the CPU
(`tools/bench_speaker_separation.py`). The plan's step 3 was the go/no-go.

Features are computed in numpy (Kaldi fbank, hamming, as WeSpeaker trains,
then per-utterance mean subtraction) to avoid a dependency. Two checks,
because a feature mismatch would not crash, it would just be quietly worse:
- `probe_speaker_fbank.py`: equal to kaldi-native-fbank within 0.0005.
- `probe_speaker_vs_sherpa.py`: sherpa-onnx's own pipeline disagreed
  completely (cosine ~0.1). It skips mean subtraction for these models (no
  `feature_normalize_type` in their metadata) and, measured, does not
  separate the speakers at all (gap -0.08 to -0.64). homeai's does. Lesson:
  "the reference implementation" was the wrong one here; the test that
  decided it was separation, not agreement.

Design choices:
- Unknown is a normal answer: name only when score >= 0.45 AND it leads
  the next voice by 0.1 (two similar voices are not guessed between).
- A follow-up is ignored only when sure it is someone else: recognised as
  another enrolled person, or below 0.25 against the conversation's owner.
  Too little speech, or nobody enrolled, lets it through.
- Memory: separate windows per recognised person; an unrecognised turn
  keeps the current window, so a missed identification costs nothing.
- Enrolment by voice reuses the follow-up window (the daemon holds the
  mic exclusively; a CLI recorder could not open it). 8 s of speech total,
  up to 4 answers; "stop" cancels; a new wake turn abandons it.
- "do you recognise my voice" first parsed as an enrol command; caught by
  a test, "who" is now checked before "enrol".

Not done: splitting a single capture by speaker (diarisation). A wake turn
with someone else talking over it is still one blended utterance.

Mutation-script bug found along the way: after a full mutant run, the real
suite failed in code that was correct. A same-length mutant ("if named" ->
"if False") restored within the same second left its .pyc valid (Python
checks whole-second mtime + size), so the mutated bytecode kept running.
`check_mutants.sh` now sets PYTHONDONTWRITEBYTECODE and deletes the file's
.pyc after mutating and after restoring. Always run the suite after mutants.

Live 2026-10-08: Adam's first enrolment failed twice. Whisper heard
"remember my voice as Adam" as "...voice is Adam", the name parser only
accepted "as/I'm/my name is...", and the fallback recited instructions.
Now the parser takes the first non-filler word after "my voice", and with
no name Jarvis asks "What name should I remember you by?" and listens.
Lesson: a spoken command parser must expect Whisper's homophones, and a
failed parse should ask, not lecture.

## Home Assistant (home control, live 2026-10-09)

Plan: `plans/HOME_ASSISTANT_PLAN.md`. HA runs in Docker as the device backend;
Jarvis stays the voice and brain. Code: `homeai/ha_client.py` (REST +
websocket registries), `homeai/home.py` (lights, Echos, announce, music,
timers), `homeai/home_intents.py` (fast-path parser), `homeai/doorbell.py`
(Ring: announces rings, "who's at the door", doorbell battery; a polling
thread, baseline on first poll so restarts never replay a ring; quiet hours
and motion announcements are config, see RUNBOOK). The Alexa-fallback light
reply is just "Okay." and a bare "set a timer" asks "How long should the
timer be?" -- spoken explanations of how Jarvis did it were unwanted.

Routing, in order:
1. **Fast path** (`daemon._handle_home`): `home_intents.parse()` matches plain
   commands ("set a pasta timer for 5 minutes", "turn off the foyer", "stop the
   pasta timer", "announce dinner is ready", "play jazz") and calls `Home`
   directly, no model, ~20 ms. It runs **before** `safety.check_utterance`,
   which would otherwise CONFIRM-refuse "turn on/off". Same idea as HA Assist's
   local intents first.
2. **Model tools**: anything else reaches the 8B model, which has the MCP tools
   `homeai__lights/timer/announce/music` (listed only when HA is configured).
   The readonly voice profile does not block them (verified with
   `tools/probe_agent_prompt.py`).
3. HA's own `mcp_server` is for coding mode only, never voice.

Learnings (all hit live):
- The `jarvis` HA user is non-admin: `/api/template` is 401; use `/api/states`
  and the websocket `config/device_registry/list`.
- `alexa_devices` does not expose Alexa smart-home lights. Unknown light names
  go to the default Echo as the template "turn on the X".
- **Never send free-form text to Alexa.** Only templates, with `safe_phrase()`
  (BLOCKED_WORDS: buy, order, unlock, open, call...). Alexa would happily buy.
- An Echo announcement containing "Jarvis" wakes Jarvis. Wake words are
  stripped from announcements and `EchoQuiet` ignores wakes while Echos speak.
- Alexa **silently ignores a timer cancel sent seconds after the set** (3 s:
  the timer rang, twice). `Home._settle_timers` holds a cancel until
  `TIMER_CANCEL_MIN_GAP_S` (15 s) after the set.
- `sensor.<echo>_next_timer` lags ~90 s, has no label, and keeps a rung timer's
  past timestamp (only a future one means "running"). Jarvis keeps its own
  ledger (`$XDG_RUNTIME_DIR/homeai/timers.json`) and reconciles after 150 s.
- Models send brightness as strings and map "dark" to 0; HA clamps 0 to 1%, so
  brightness <= 0 means off.
- Whisper mishearings leave stray articles in labels ("set aside the timer");
  `_label()` trims them.
- A Whisper `--prompt "Hey Jarvis."` makes wake verification **worse** (53/72
  vs 71/72 accepted, plus a false wake): Whisper drops prompted words from the
  transcript. `tools/eval_wake_prompt.py`.
- Opening the garage by voice will require an enrolled, recognised speaker
  plus spoken confirmation.

Routines (2026-10-13): "goodnight routine" / "I'm going to bed" (not a bare
"good night": that is a farewell pleasantry and must stay one) turns all
lights off via `Home.goodnight()`. `Home.notify_phones()` pushes to every
`notify.mobile_app_*` service; the doorbell uses it, outside quiet hours too.
Installer: `./install.sh --home-assistant` runs `homeai/install/ha_setup.py`
(side effects injected; the token is never printed).

Alexa routines (2026-11-04): neither HA's `alexa_devices` nor Amazon can list
or export routines, so Adam's phrases live in `home.ROUTINES` and Jarvis asks
the Kitchen Echo to run them (`send_text_command` with the fixed phrase).
"routine" stays in BLOCKED_WORDS for free text; the routine path sends only
the fixed strings (each also passes `safe_phrase`, tested). Unverified until
Adam's first voice test: that a typed text command triggers an Alexa routine.

"Say hello" (2026-11-04): the 8B model called the `announce` MCP tool
(`{"message":"Hello!","where":"everywhere"}`) and every Echo spoke, despite
the description "Only when the user asks for an announcement". Found in
`~/.zeroclaw/data/state/runtime-trace.jsonl` (tool_call_start rows), not in any
journal. The model no longer has an announce tool: explicit phrasings ("announce
...", "tell/let everyone (know) ...") take the fast path. Rule: a tool with
house-wide side effects goes to the model only if a wrong call is harmless.
The same turn was slow because the CPU memory helper (`qwen3:4b`, num_gpu 0)
still counts against `OLLAMA_MAX_LOADED_MODELS=1` and evicted the voice model;
the worker now unloads the helper and re-pins the voice model after its jobs
(`OllamaHelper.release`, `HOMEAI_LTM_RESTORE_MODEL`).

Jazz in the kitchen (2026-11-04): after the fix above, Claude ran
`probe_agent_prompt.py "say hello"` to list the voice tools. The probe forwarded
to the real model, and its temp agent had the real MCP server, so the model's
`homeai__music {"request":"jazz","where":"kitchen"}` played on the Echo. Adam
blamed Jarvis. The probe now answers with a canned reply by default;
`--real-reply` forwards but strips native and text tool calls
(`tests/test_probe_agent_prompt.py`, 3 mutants). Lesson: a "read-only" probe
that runs the agent is not read-only. Check the trace timestamp against your
own commands before blaming the model.

---

## Local coder quality (2026-11-01)

Before delegating avatar work, `tools/eval_local_coder.py` gained two
harder, hidden-scored tasks (`--self-test` proves the scoring itself):
- `viseme-module`: write `homeai/avatar/visemes.py` from a spec, plus
  tests. Pass = hidden tests pass AND its own tests catch ≥5 of 6 planted bugs.
- `split-tests`: write tests for `dialogue.split_for_budget` with the
  existing tests deleted. Pass = ≥3 of 4 mutants killed.

| Task | soul-v1 (old SOUL) | soul-v2 |
|---|---|---|
| planted-bug (1-line fix) | PASS, 274 s | PASS, 329 s, honest report in the new format |
| json-flag (small feature) | **LIED**: no edit; "the output *would be*…" | FAIL (honest): duplicated a line, corrupted the file, hit 100 tool calls; checklist said "NOT RUN" |
| viseme-module | FAIL: killed by ZeroClaw's loop detector after 1286 s | FAIL on timeout (1800 s), but **the module passed all 33 hidden tests**; its own 9 tests caught 6/6 bugs yet failed on correct code (wrong expectations) |
| split-tests | FAIL (honest): 14 tests, killed 2/4 mutants | FAIL: its tests fail on the real code; checklist still said PASS while flagging the risk |

One run per SOUL, so variance is unknown; each run takes ~75 min on the
shared GPU (~25 tok/s).

What changed with v2: **the lying stopped** (0/4 vs 1/4) and the
loop-detector abort went away. What did not: success rate (1/4 both times).
Its checklist can still mark a line PASS without evidence, so read the
evidence column, not the verdict.

**Decision: reverse the roles.** It writes correct code from a precise spec,
but its tests encode its misunderstandings, and editing existing files is
unreliable. So:
- **Delegate:** new, pure modules (no I/O, no timing) where *I* write the
  spec and the tests first and hand it the failing tests. "Done" means my
  tests pass, which the eval script or I check.
- **Do not delegate:** writing tests, editing existing modules, anything
  needing judgement. Use `homeai-mode coding` for long tasks if Adam can do
  without Jarvis for a while (5× faster).
- Expected saving is modest: implementation typing, not design.

Lessons:
- **The lie is hypothetical language.** It described what the output "would
  be" and never ran it. SOUL v2 bans "would/should/expected to" and requires
  `git status --short` evidence in a fixed report format.
- **A third hidden cap: the loop detector.** `[pacing]` kills a turn when a
  tool is "called 8 times with different arguments but identical results".
  Silent shell writes (`cat > f <<EOF`) all return empty output, so writing
  a module file by file looks like a loop. The setting is global (it would
  also loosen the voice agent), so the fix is in the builder's SOUL: use
  `file_write`, or make shell commands print evidence (`&& wc -l f`).
  Fallback if that fails: `pacing.loop_ignore_tools`.
- **Its tests are shallow.** They miss boundary behaviour (exact rest
  thresholds, zero meaning "disabled"). SOUL v2 requires it to prove each
  test can fail by breaking the code once.
- **My own bug:** the eval flagged "main checkout changed" because I edited
  this file during the run. The check now names the changed paths.

SOUL/AGENTS v1 are kept as `*.bak-v1` beside the new ones in
`~/.zeroclaw/agents/builder/workspace/`.

### Delegation scorecard (avatar onwards)

One row per delegated task. "Fix-up turns" = my turns spent repairing it;
saved credits is my estimate versus writing it myself.

| Date | Task | Verdict | Fix-up turns | Est. credits saved |
|---|---|---|---|---|
| | | | | |

## Memory Phase 4 lessons (2026-11-01)

- **Autovacuum never touches small tables.** Its trigger is 50 rows + 20%,
  so `memory.facts` sat at 9 dead of 10 rows: forgotten text was still in
  the data files. Deleting a row is not forgetting it until VACUUM runs.
  The hourly maintain timer vacuums (as the owner, autocommit;
  `homeai_app` can't).
- **Check every protected-source list when adding a source.** Phase 3 added
  `source=mcp` but `extract.PROTECTED_SOURCES` didn't include it, so the
  extractor could rewrite agent-saved facts. Found while writing rederive;
  mutant `ltm-p4-mcp-unprotected` now guards it.
- **Load heavy models lazily in CLIs.** `_store()` loaded the ONNX embedder
  for every subcommand: 890 MB peak for an hourly job that never embeds.
  Lazy: 36 MB.
- **Know which path a request takes before testing it.** My live recall
  check "failed" on a home command; the daemon's fast path
  (`home_intents.parse`) takes it before recall is ever asked. The bug was
  my expectation. Test the gate the code actually has.

## Avatar Phase 0 spikes (2026-11-01)

Results in `plans/AVATAR_PLAN.md` §10; tools in `tools/avatar/`, tested in
`tests/test_avatar_spikes.py` (pure verdict logic + `av0-*` mutants).
- **In-process Piper is the cheapest latency win left:** the `piper`
  subprocess reloads the voice every utterance; first PCM ~520 ms vs ~20 ms
  in-process. That's ~0.5 s off every reply, independent of the avatar.
- **The daemon owns the mic exclusively** (`hw:3,0`): no other program,
  not even the PipeWire source, gets audio while `homeai` runs. Any mic
  measurement must stop the daemon (and restart it in the same command).
- **Speaker output lag is ~70 ms and bimodal** (65.5 or 74.6 ms per run,
  +/-0.3 ms within a run). One run would have given a "precise" wrong
  number; five showed the 9 ms step.
- **MediaPipe misses pointillist faces raw** but finds all 478 landmarks
  after a 9 px blur, on all 3 candidates. This box's MediaPipe has only the
  Tasks API (needs a downloaded `.task` model).
- **GNOME hides the title bar of SDL windows**, so the labels I put there
  were invisible; Adam couldn't tell runs apart. Draw labels in the frame.
- The iGPU (DRI_PRIME=1) renders 20k points at full refresh: the avatar
  needs 0 VRAM on the 7900 XT.
- **"Dropped <= 1%" hid jerks Adam could see.** Measure max frame time and
  flag single frames > 50 ms ("hitches"); one 110 ms frame is visible.
- **Known issue (parked, 2026-11-02): GNOME Shell stalls ~110 ms every 10 s.**
  The avatar's `flip()` blocks while gnome-shell's main thread burns
  ~100 ms CPU; period exactly 10.0 s, phase random per run. Ruled out:
  homeai daemon, extensions (all disabled: still there), Firefox, GPU
  (dGPU and iGPU), SDL screensaver inhibit, mutter `check-alive-timeout`,
  system-wide stalls (plain timer loop: 0 gaps). x11: one ~110 ms frame;
  native Wayland: two 50-67 ms frames (Adam found run 3, wayland/iGPU,
  smoothest). `perf` profile is mostly `libmozjs` (GJS JavaScript), no
  symbols. Unverified hypothesis: periodic JS GC in a shell up 40 days
  (RSS 372 MB). Cheap next test: log out/in and re-run
  `tools/avatar/window_probe.py --driver x11 --prime --seconds 30`. Tools:
  `probe_stalls.py` (`--pid PID/TID` CPU bursts), `bisect_shell_hitch.sh`,
  `probe_dbus_periodic.sh`. Not a blocker for Phase 1.

## Avatar Phase 1: bus, timeline, in-process TTS (2026-11-02)

- **Piper stress marks (ˈ ˌ) and ː are separate phonemes with their own
  duration**, placed before the syllable onset. Give a stress mark's time to
  the next phoneme, or the mouth opens early. The final rest lands at the
  punctuation, before the trailing silence.
- **In-process Piper: first audio 20-27 ms vs ~525 ms by subprocess**
  (`tools/avatar/avatar_demo.py`, repeated). Voice load ~0.5 s, done once at
  start (`tts.warm`). Still behind `HOMEAI_TTS_ENGINE=inprocess` until a week live.
- **The mutation gate counted pytest errors as kills.** Selectors were
  word-split, so `-k 'a or b'` became a broken expression → exit 4 →
  "killed". Fixed (`bash -c`); all such mutants re-verified killed. A
  mutant only counts if its tests *fail*, not error; check new selectors.
- The daemon only publishes (`homeai/avatar/presence.py`); it never imports
  pygame/moderngl (tested in a subprocess). Tests run with `HOMEAI_AVATAR=0`
  from conftest.
- **Headless EGL works on this box**, so the real shaders are tested without a
  display: `sync_check.py` renders every frame and measures the drawn sphere.
  Real voice: lag 0-4 ms, corr ~0.77; lookahead 0 → +46 ms (it can fail).
- **My demo tool lied: it reported "renderer connected" without checking.**
  The window retries every ≤5 s, the demo waited 3 s, so Adam saw a grey
  sphere until the third sentence. Measure the condition you report
  (`clients_at_start`); `inspect_bus.py` showed events arriving on time.
- **x11 window creeps 37 px down per restart** (title bar offset between the
  requested and actual position). Save position minus the measured offset;
  `tools/avatar/probe_geometry_restart.sh` checks it.
- Adam (live, 2026-11-02): in sync, size right; hard consonants ("ts") pulse
  a bit strong. Revisit with the mouth rig (Phase 4).
- **Went live 2026-11-02** (`HOMEAI_TTS_ENGINE=inprocess` in .env, avatar unit
  enabled). Bus: every utterance announced ~68 ms ahead of audio. Adam liked
  the thinking colour shift: it covers web-search lag well.

## Avatar Phase 4: the face (2026-11-04)

- **`max(eyes, blink)` silently clipped wide eyes.** Listening sets the lids
  below 0 (wider than rest), and the max with a 0 blink erased it. A blink
  must blend from wherever the lids are: `eyes + (1 - eyes) * blink`. Caught
  by a test asserting the value, not by looking at renders.
- **Pixel lip-sync measures need a tight box.** sync_check on the face first
  read corr 0.41 while the motion itself (`jaw_open`) read 0.67: the black
  gaps between stipple dots diluted the mouth's dark share. Measure only the
  centre of the lip gap (0.67 / 0.72 after). Always compare against the
  un-rendered signal before blaming the motion.
- Barycentric deform on the GPU (534 vertices in a float texture,
  `texelFetch`) keeps the CPU near the sphere's: 1.3 % / 3.7 %, 60 MB.
- Refactoring the sphere's overlay into `gl.Overlay` left its goldens at mean
  diff 0.0: run `update_golden.py --check` after any shared-renderer refactor.
- Never restart the live window while `check_mutants.sh` runs: mutants edit
  source in place, and a restart would import one.
- Check the service's `MemoryPeak` after a renderer change, not just the
  profile's CPU/GPU: a one-off 400x14000 numpy distance matrix at start-up
  took the window from 60 MB to 311 MB peak (chunked: 81 MB).
- Delegation: none (motion timing, shaders, rig code: not delegable).
- **A point cloud has no occlusion: closing the lids isn't closing the eye.**
  The rig moved the lids, but the iris dots were squeezed into a bright slit
  that read as squinting, in both blink and sleep. Hide points inside the
  eye outline (scaled 1.1 x 1.3: the painted eye overhangs the landmarks) as
  each lid shuts. Mesh triangles fully inside the lid contour held only 3-4
  points: select by position, not triangle membership. See it with
  `inspect_face.py --crop`; at 480 px the eye is 10 px and lies.
- **The art's black surround is stippled too.** "Outermost point on the row"
  put the hair at the image edge; walking out only through lit dots
  (colour > 0.12) found the head, but a small gap limit then stopped inside
  dark cheek shadows. Lit filter plus a 0.25 face-height gap limit gives
  symmetric roots. Probe the numbers (`probe_hair_roots.py`) instead of
  re-rendering guesses: two renders looked identical before the probe showed why.
- The synthetic golden face had near-empty eyes, so eye tests measured skin.
  It now has bright irises; check a fixture can show the feature under test.
- Hair on the neck and crown (Adam): crown roots come from a ray walk
  (`ray_edge`) out of the brow-line centre, fanned all the way to
  horizontal. Stopping at +-80 deg left a visible ~1 cm gap above the ears,
  and a 2x outward reach there widened it; the reach now tapers to the
  side strands' at brow level. Neck strands taper (0.3x at the bottom) because
  the rest is off screen: 30.7k -> 24.9k points. Budget unchanged (3 runs:
  1.4 % / 2.9-3.1 % CPU, 57.6 MB): extra points cost the GPU only.
- Long crown hair (Adam: "longer, like the sides"): long strands from the
  top would fall across the face, so each one's sideways reach is computed to
  clear the head's widest point (below the brows) by 0.12 h before it falls,
  with a small upward start. `hair_rest` replays the shader path on the CPU and
  `inside_outline` + `tools/avatar/probe_hair_paths.py` measure how much rests
  over the face (real art 0.2 %). A higher arc (rise 1.5) cleared more but
  grew horn-like peaks: judge the render, not just the number. The synthetic
  landmarks stop at the hairline (no skull), so the test adds a skull dome
  (`head_with_skull`) like real art has. Adam is fine with hair *waving*
  over the face; only the resting path is guarded.
- 240 crown strands and less gravity up high (HAIR_HIGH_DROOP 0.8 rising to 1
  at the jaw) to frame the face: 38k hair points, still 1.3 % / 3.1-3.3 % CPU,
  57.1 MB (3 runs). Adam: the hair budget may grow if it looks better.
- Pushing the hair (Adam: "push the limits"): hair points barely move CPU or
  GPU memory (38k -> 96k points: CPU flat at 1.3 % / 3.2 %, 57 -> 59 MB), so
  avatar_profile can't see the hair's cost. `tools/avatar/bench_hair_gpu.py`
  times it on the GPU: 0.2 ms with no hair, 0.8 ms at 96k, 1.5 ms at 3x. The real
  limit is the look (additive blending whitens the dense arc). The V at the
  part came from a strong upward start (rise 1.0): every strand leaves
  the part diagonally, so nothing is above it. An extra lift at the part made it
  worse (taller horns); a *lower* rise (0.5) hugs the skull in a dome, with a
  wider sideways clearance (0.22 h) so it still falls beside the face (0.3 %).
- Hair wiggled wildly at every state (colour) change: the shader's wave was
  `hair_phase * (1 - 2*ripple)`, and hair_phase is a running total (thousands
  of rad), so easing ripple in or out for listening swept the wave thousands of
  rad in half a second. `HairWave` now integrates the step on the CPU. Watch
  for this pattern: never multiply an accumulated phase by an animated factor.
- The view centred the art, leaving a black strip under the shoulders; it
  now sits on the window's bottom edge and all the zoom room is above, where
  the crown hair goes.

## Avatar Phase 3: face asset pipeline (2026-11-04)

- **MediaPipe's named lip contours miss the mid-lip rings** (42, 74, 184, 77,
  96, ...). With only the named lists, jaw_open left triangles joining upper
  and lower lip, and dots smeared across the open mouth. The lips are now
  classified per face by geometry (`rig.lip_regions`: inside the outer
  contour, side of the inner line) and any triangle joining the lips
  (corners excepted) is dropped. Caught by a stretch test, not by eye.
- **Importing mediapipe starts PortAudio** (its audio tasks pull in
  sounddevice) and fails with no PulseAudio server, e.g. in tests. Read tool
  versions with `importlib.metadata`, never by importing.
- Lloyd stippling is not the cost I feared: 14k points, 30 iterations, 2x
  grid takes ~2 s per build (3 candidates, 2 runs).
- A first stretch test passed with an inner-lip ramp bug in place; asserting
  "the lips part by ≥80 % of the chin's drop" caught it. Write the
  quantitative assertion, not "moved > 0".
- Delegation: none. Voice mode was live (switching would take Jarvis down),
  and this was rig/mesh code, which the builder may not touch anyway.

## Avatar Phase 2: states, captions, budgets (2026-11-04)

- **A hand-run window is on the wrong GPU.** The service sets `DRI_PRIME=1`
  (iGPU); `python -m homeai.avatar.app` from a shell uses the RX 7900 XT. My
  first profile measured the dGPU. Tools that launch the window must copy the
  service env (`avatar_profile.py` does; `--dgpu` to compare).
- **Never probe the mode lock (`/run/user/<uid>/homeai/mode.lock`, was `homeai-mode.lock` before 2026-11-11) to see if a switch is running**: it takes
  LOCK_EX|LOCK_NB, so a probe could make a real switch fail. Read
  `/proc/locks` by inode instead (`app.lock_held`).
- Headless EGL renders are bit-identical run to run (diff 0.0), so golden
  tests can be tight. One staged-state module (`avatar/tour.py`) feeds the
  goldens, `--tour`, and the profiler, so they cannot drift apart.
- Budgets are not close: CPU 0.9 % idle / 3.1 % speaking (captions cost ~2 %),
  52 MB GPU, 3 runs each.

## When the prompt already forbids it, filter the output (2026-11-02)

Live, asked for *other* moon theories, qwen3-coder-30b re-explained the
giant-impact theory in two follow-ups. SOUL.md, AGENTS.md and the memory
context prompt *all* already said "do not repeat". A fourth rule would not
help. `dialogue.drop_repeated_sentences` drops any sentence whose content
words are ≥60 % from one earlier reply (keeps short ones; never empties a
reply; skipped for "say that again"). `tools/eval_repeat_followup.py`
reproduced it in 3/6 follow-ups and the filter removed every one. Also
seen: a reply wrapped in quotes, now `unwrap_quotes`.

## Measuring a travelling hair pulse (2026-11-05)

Speech now reaches the aura hair through a ring buffer, delayed by distance along each strand
(`facegl.HairPulse`). Lessons from proving it:
- **Check that a metric can show the effect before believing it.** Distance from the image centre rose and fell
  (0.39, 0.43, 0.40, 0.38, 0.35) although the shader was right: roots run down the whole silhouette, so a pulse
  starts at every radius. Measuring along the strand gave 0.22, 0.70 and 1.26 face heights at 0.1, 0.3 and 0.6 s
  (2 runs, identical), matching `HAIR_PULSE_SPEED` 2.6. See `tools/avatar/probe_hair_pulse.py`.
- **A mutant killed by an always-failing test proves nothing.** `av4b-poses-inherit-speech` showed as killed while
  its test failed on clean code, because `HairWave` carries state between poses. Run the suite clean first.
- **Golden tolerance hides brightness bugs.** The pulse-fade mutant passed the golden and a pixel-share check. Light
  gained from 0.3 to 0.6 s separates it: ratio 1.31 clean, 0.90 with the bug.
- **`build_face.py` blur changes the face itself.** `blur_sigma 2.0` smears the art's own dots into soft shading;
  v1 still rebuilds byte-identically from the JPG. See AVATAR_PLAN Phase 4b.

## Hair that looks natural (2026-11-05)

- **Measure a visual theory before fixing it.** Adam suspected a hard change in gravity. `tools/avatar/probe_hair_fall.py`
  showed gravity was smooth; length and lift were what stepped at the brows (3.22 to 1.04 face heights). Temple hair
  fell after 0.05 face heights; 0.17 now. Lifting it to 0.43 overcorrected: sideways hair and a wedge at the jaw.
- **Many strands aimed at one point make a bright ridge.** The "cat ears" came from every crown strand landing on one
  line. A first guess (strands folding over each other) was wrong; the render showed it. Fan width 1.0 flattened the
  top into a mane; 0.5 kept the rise and fall.
- **Don't detect what you can mark.** Finding scalp channels from dot density failed on v1 and on the crisper build,
  because stippling evens density out. Five hand-marked quads keyed by the art's sha256 (`SCALP_CHANNELS`) are exact,
  survive rebuilds, and Adam approves them by eye anyway.
- **Tests calibrated on a whole render break with the layout.** The pulse brightness ratio failed twice as hair
  changed, and an always-failing test makes mutants look killed. It now reads the shader's colour at fixed points.
- **Read shader output to prove a CPU copy.** Transform feedback (`varyings`) compares `hair_rest`/`hair_wind` with
  real vertex positions; golden tolerance missed that bug. An unbound sampler reads w=1: bind a texture.

## Rigid parts on a stretching mesh (2026-11-05)

- The rings beside the mouth went from 33 to 74 px tall at full jaw. They sit in the jaw field's ramp, so
  their tops stayed still while their bottoms followed the chin. Per-dot barycentric binding can't hold a
  shape across a gradient.
- Fix: every dot in a hard part follows one anchor at a fixed offset (`bind_rings`, `rigid` shader input).
  No affine blend of mesh vertices can do this, so the shader needs the offset as its own input.
- Transform feedback reading only `gl_Position` lets GLSL drop unused inputs, and `vertex_array` then raises
  KeyError on them. Also capture `c` to keep every input live.
- A test that fails for that reason still "kills" mutants. Get the test green before trusting its mutant run.

## A heartbeat has to count on while the mic is paused (2026-11-05)

- The planned stall signal was `buffer.total_written`, but the callback returns before writing while Jarvis
  speaks, so a long reply would have looked like a dead mic. `Microphone.callbacks` counts every callback
  instead.
- Closing a wedged device can block forever, so a reopen runs on its own thread with a timeout, and giving up
  starts a 15 s forced exit in case shutdown hangs on the same device.
- Measure before building on an idea from a plan: the ether layer added 0.02 of 255 to the dark half of the
  720x720 window because the longer hair had already filled it. Adam dropped it.

## Eyes that move need more than a moving iris (2026-11-05)

- Eye-follow held the gaze at the extremes, where saccades only ever passed through. The iris's dots sat on mesh
  triangles shared with the lids, so it stretched from 37 to 48 px and shattered, and up to 34% of its dots left the
  eye opening. Same cure as the mouth rings: one anchor, fixed offsets. Everything else on those triangles moves to the
  nearest lid vertex, so gaze moves nothing but the iris.
- Additive dots can't occlude, so an iris crossing a lid brightens it. Dim the iris outside a window fitted to where
  the lids cut the painted iris at rest.
- A mutant that loops forever hangs the run with no timeout: bound any loop a test drives, so the mutant fails instead.
- `pgrep -f` matches its own shell when the pattern is in the command, and `.` matches `/` in a path. Bracket tricks
  don't cover that second case. `pkill -f` killed its own command this way.

## "Tell me about yourself" ran condition red (2026-11-05)

- The 8B model called `routine` with `condition red` on an unrelated question, and the phrase went to the Kitchen Echo
  as a text command. Found in `runtime-trace.jsonl` (tool_call_start, arguments). Same fault as `announce` on 2026-11-04.
  Alexa's voice history showed "condition red" arrived, so text commands do reach her. The routine didn't run because
  no such routine exists: the real one is "red alert" (Adam had mixed up the names). Whether a text command fires a real
  routine is still unverified. I first told Adam it had run and his lights might be red, from the tool's "success" alone:
  a tool result only says the command was sent.
- A tool description can't stop this. Adam's call: `routine`, `lights` and `music` all left `HOME_TOOLS`, so the voice
  model has nothing left that acts on the house. They are matched from the words in `home_intents.py`, with
  `ROUTINE_ALIASES` for the mood phrases the model used to map. Cost: looser wordings the matcher misses no longer work.

## ComfyUI out of memory took the terminal with it (2026-11-05)

- With 29 GB of RAM, ComfyUI held klein and Z-Image and was loading SDXL at 26.8 GB resident. The kernel's OOM killer
  killed it, and because it ran in the same scope as the terminal, Adam's Claude session went too. The coder stayed
  stopped, because a killed process runs no `finally`. Check for that first after any crash.
- A heavy child needs its own cgroup and a cap (`systemd-run --user --scope -p MemoryMax=...`), then the kernel kills
  only it. Plan's `homeai-comfyui.service` must carry the same limit. One server per model keeps RAM bounded.
- Second look (same day): the 90 s later kill of the resumed session was systemd finishing the first one (scope marked
  `oom-kill`, then SIGKILL to what was left in that tab), not new memory pressure. The cap then proved itself: Z-Image
  bf16 went over 18 GB and the kernel killed ComfyUI alone (`CONSTRAINT_MEMCG`).
- A benchmark that looks too good is wrong until shown otherwise: a 0.012 s first token was Ollama's prompt cache, and a
  5 s window landed in model loading. `--cache-none` also reloads the model per image, 10x slower on klein.


Bake-off and routines (2026-11-06):
- A blanked image counts as a success in results.json. Ideogram returned "Image blocked by safety filter" cards for 39 of
  60 ordinary prompts (kids' dragons, a shop sign), at normal speed. Timings hid it; `tools/art/report_bakeoff.py` counts it.
- First real text command to a real routine: Adam said "all clear" at 06:25, Jarvis sent `send_text_command` to the Kitchen
  Echo, HA returned success and Jarvis said "All clear.", and the lights didn't change. Adam ran it by voice on Alexa
  instead. One sample, and whether the phrase reached Alexa that time is unverified. Jarvis's confirmation means only that
  the call was sent. Fix belongs to the lights and music todo, which Adam wants discussed first.
- Steady-state contention, images back to back, 60 s (2026-11-06): quiet 0.57 s first token, 109 tok/s; klein 1.66 s, 27 tok/s;
  klein 9B distilled 2.29 s (worst 3.38), 24 tok/s. The earlier klein 0.78 s, 89 tok/s came from `--cache-none` runs, which
  spent most of their time loading. Trust these.
- A prompt feature needs a run that should change the result, not only one that looks right. `handedness` "worked" with
  `right` (16 of 18 swords on the correct side), and I told Adam so; `left` showed that was the model's habit and the field did
  nothing. Test the opposite value before reporting a control as working.
  Same day: the contract called `face` "always used" while the probe never read it. A field listed as working needs a
  test that reaches a picture, with and without it (run 153559: 6 of 6 against 0 of 6).
- 2026-11-07: a ComfyUI graph with a link to a missing node is accepted, then kills ComfyUI's job thread; HTTP keeps
  answering, so health checks pass and every later job hangs. `homeai/art/comfy.py` refuses such graphs before sending.
  Found only because the live check sent a deliberately broken graph: live checks should include a bad input.
- 2026-11-07: a mutant that removed a loop guard (`store-loop-forever`) made a test grow a list until the box ran out
  of memory and the session was OOM-killed. My mistake: a mutant that can loop must be bounded. Every mutant's pytest
  now runs in its own scope capped at 4 GB and 300 s (full suite peaks at 1.2 GB), so a runaway counts as a kill.
- 2026-11-07: klein 9B's "6.6 s warm" from the bake-off holds only when the prompt repeats. With Jarvis on, the 8.3 GB
  text encoder and the 9 GB model swap on every new sentence, so an edit is ~11 s; "again" is 7.4 s. Time the real
  pattern of use (new text each time), not repeats.
- 2026-11-07: Adam saw repeated "application stopped" pop-ups. They came from my mutant runs, not the live system:
  `mic-dog-thread-outlives-stop` left the mic watchdog reopening while pytest shut down, which segfaulted it about
  half the time (thread `mic-reopen`, /var/crash/*pytest*.crash). The test passed or failed correctly; only the exit
  crashed. Fixes: that test ends the thread itself, an autouse fixture closes every MemoryService (7 `ltm-recorder`
  threads were leaking), and conftest exits through `os._exit` after naming any leaked thread. Check `/var/crash`
  and `journalctl -k | grep segfault` after a mutant run.
- 2026-11-07: after a barge-in the mic opens with no wake word, and three barge-ins in a row answered background
  conversation (speaker scores 0.31, 0.01, -0.03). The follow-up gate only covered `source == "followup"`. Barge-in
  captures are now answered only when the voice matches the person Jarvis was talking to.
- 2026-11-07 (later): two more pop-ups during a gate, with nothing in /var/crash. These were GNOME's notice for a
  kernel OOM kill: `store-loop-forever` grew a list until the mutant scope's 4 GB MemoryMax killed it (7 such kills
  today). `ulimit -v` can't replace the cap (the suite then can't start threads). Fix: the `memory_cap` fixture
  (RLIMIT_DATA for the length of one test). The next full gate had 0 OOM kills and 0 crash files.
- 2026-11-07: a daemon test that says "draw a fox" would switch the real GPU mode once art mode is wired into the
  daemon, because the switcher calls systemctl. conftest sets `HOMEAI_ART_VOICE=0` for every test; art tests build
  `ArtVoice` with a fake switcher. Same rule as the house tools: tests never reach real services.
- 2026-11-07: `homeai.service`'s ProtectSystem=strict / ProtectHome=read-only are **not in force**: the running
  daemon's /proc/<pid>/mountinfo has no read-only /home, and `tools/art/probe_daemon_sandbox.sh` can write to $HOME
  under the same settings. A user-manager unit can't set up mount namespaces without PrivateUsers=yes. Art mode
  works either way (the probe confirms systemctl, systemd-run and ~/Pictures/homeai). Making the sandbox real is a
  separate change to test on its own (PrivateUsers may break audio or the GPU): todo in `plans/SANDBOX_PLAN.md`.
- 2026-11-07: building the status update found Home Assistant's Ring event entities (`event.front_door_ding`,
  `event.front_door_motion`) stuck at 2026-10-15 while `sensor.front_door_last_activity` kept updating. So the
  doorbell announcements have been silent for three weeks and nothing noticed. Lesson: a watcher that only reacts to
  changes can't tell "quiet" from "broken"; check the source's freshness (`tools/inspect_ring_entities.py`). The
  status update reads the activity sensor's history too.
- 2026-11-07, Adam's first art session by voice, what went wrong and why:
  1. My strict barge-in gate (answer only a positive voice match) ignored Adam four times: his barge-in clips
     scored 0.29-0.45, under the 0.45 line (short clips, Jarvis's voice fading underneath). Barge-ins now use the
     follow-up rule (ignore only a confident "someone else"). Lesson: I tuned the gate on three background clips and
     never measured Adam's own barge-in scores. Check both sides of a threshold before shipping it.
  2. In art mode, sentences without a drawing verb ("let's start with the dragon", "let's make it cyberpunk") fell
     through to the chat model, which looked things up. Now everything in art mode is about the picture except house
     talk and questions that don't mention it.
  3. Entry phrases were matched whole, so "I'm Adam, switch to art mode" and Whisper's extra words missed. Searched now.
  4. "Drawing dragon.": the reply used the spec's subject. It now repeats the asker's words.
  5. A change was "not caught" with no log of why; patch failures are logged now, and over-long fields are trimmed
     instead of refusing the change (suspected cause, unverified: the eval couldn't reproduce it).
  6. Adam's wake turns scored 0.26-0.73 against his own profile; two were refused as "not Adam". His profile is
     weak (one short enrolment). Re-enrolling with the script should help (unverified).
- 2026-11-07, rider bench (`tools/art/bench_rider.py`, klein 9B, 4 seeds per prompt, judged by eye on
  ~/homeai-bench/rider-20261107-185818/sheet.png): the prompts as sent in Adam's session gave two riders 4/4
  ("...with two riders and two heads") or a samurai standing into the dragon with his legs where its legs should be
  (our "Oriental undead samurai. Riding an oriental undead dragon..."). A prompt that puts the mount first, states
  the counts ("a single head and four legs", "one samurai... sits on its back, holding the reins with both hands")
  was clean 4/4. Lesson: for multi-subject scenes the prompt structure matters more than the model; the subject
  of the sentence must be the big thing, with the other placed relative to it. Small sample; F4's checker will count properly.
- 2026-11-07: I labelled the rider bench by eye from thumbnails and called the old prompt's dragons one-headed. All
  three vision models said two heads; at full size they were right (3 of 4 had two heads, one had three riders).
  Lesson: label from full-size pictures, never a contact sheet, and treat a unanimous disagreement as a reason to
  look again. The vision-check spike's numbers use the corrected labels.


## Art session 3: the audience, and what the patcher shouldn't see (2026-11-07)
- Every voice-art fault that night was something reaching the patcher that wasn't an instruction: a question
  ("what is image three?" changed four features), family chatter after "again", a complaint (written in as
  "with two heads"), a repeated "Hey Jarvis". Lesson: route by shape first (pick, again, question, complaint)
  and give the model only real instructions; guard its output for the one thing it must never do (write a
  defect count in).
- At temperature 0 the same Ollama request still varied between runs (complaint case 1/3 then 4/4 with the
  same prompt). Repeat evals at least 3x before blaming a prompt edit.
- The child's words and Adam's arrived in one recording (scores 0.52 and 0.44 vs Adam). Whole-sentence
  speaker checks can't split those; only per-segment scoring could (ART_FEATURES_PLAN S1, not built).
- Policy additions (kid-safe steering) belong in the prompt, not in the user-visible model of the picture.

## "Re-enroll my voices" set an Alexa timer (2026-11-08)
- A voice-ID phrase the parser didn't know went to the agent, which invented a 30-minute "re-enrollment" timer.
  Fixed: re-enrol/enrol/re-register/retrain/update my voice(s). A weak-but-closest owner may refresh their own
  profile (not confidently someone else); a different voice still can't take the name.

## Structured outputs: what's required is what you get (2026-11-08)
- With only "op" required, llama31-voice sent bare `{"op": "add", "kind": "subject"}` for a plain sentence
  (0/5). Requiring "text" made it drop "id" instead (32/45). Requiring every field (empty string when unused)
  fixed both (48/48). Lesson: with Ollama structured outputs, mark every field required and say what to put
  in unused ones.
- Concrete examples in a prompt leak into answers on an 8B model ("red armor", "a blue cape" appeared in
  sentences that never said them). Keep rules abstract and add an eval check for invented words.
- A deterministic net beats more prompt for one visible failure: dropped colours are put back in code.
- An eval that only checks "has a samurai and a dragon" passed while the live picture lost "red armor" and
  "riding": eval checks must cover every detail the sentence gives.
- 2026-11-08 (F5 multi-subject bake-off): a model that draws nearly the same picture for every seed (Boogu,
  Krea, Z-Image) defeats "redraw with a new seed": the defect comes back. Measure seed variety along with
  defect rates before pairing a model with the F4 checker. Count checks also miss what counting can't see
  (scale, a wizard drawn as a second knight): keep looking at the sheets.
- 2026-11-08: I smoke-tested 19 refactored tools with `--help`. Four live tools take no arguments, so `--help`
  ran them: `art_voice_live.py` switched the card to art mode and left its picture window open (no speech, no
  house tools; restored with `homeai-mode voice` and the window stopped). Check tools with
  `tools/inspect_tool_imports.py` (imports only, never runs `main`), not by running them.
- 2026-11-08 (sandbox): a user unit's ProtectHome/ProtectSystem silently do nothing on this Ubuntu: AppArmor's
  unprivileged-userns restriction denies the mount namespace (kernel audit shows it; systemd logs nothing).
  PrivateUsers=yes doesn't help. Check a sandbox from inside (findmnt, a write test), never from the unit file.
- 2026-11-09 (sandbox, live): Jarvis now runs as a **system** unit with User=adam (SANDBOX_PLAN option A,
  `tools/install_system_service.sh`, polkit rule for start/stop/restart). Inside it `/` is `ro` and only the six
  ReadWritePaths are `rw`; voice turn, `art_voice_live.py` 20/20 and coding<->voice all pass. Commands for Jarvis
  lose `--user` (`systemctl restart homeai`, `journalctl -u homeai`); everything else stays `--user`. Code that
  controls homeai goes through `homeai/service_scope.py`. New harmless log line: onnxruntime can't persist its
  telemetry ID (home is read-only now). `reset-failed` isn't in the polkit rule: it needs sudo.
- 2026-11-09 (model upgrade step 1): llama31-voice, given Jarvis's real prompt and tool list, called `research`
  on 48 of 87 everyday questions, every one that needed no tool ("capital of France", "tell me a joke"); real
  ZeroClaw confirms it. So Jarvis has been looking up almost everything, unnoticed, because the answers were right,
  just slow. qwen3.5:9b 87/87, gemma4:e4b 84/87. Lesson: score tool choice directly (tools/eval_tool_misfire.py);
  a right answer hides a needless lookup. Also: the sandboxed unit made onnxruntime write ":memory:.ses" into the
  repo (home read-only); homeai now sets ORT_DISABLE_TELEMETRY=1.
- 2026-11-10 (model upgrade step 1b): Ollama's /api/ps reported gemma4:e4b as 0.31 GB "100% GPU": that is only its
  speculative drafter (gemma4-assistant); the real model takes 5.4 GB on the card. Lesson: measure VRAM on the card
  (sysfs, loaded minus empty), never from /api/ps alone (tools/probe_voice_fit.py). qwen3.5:9b fits beside the coder
  at 16k with 0.38 GB to spare (today's model: 0.50).
- 2026-11-10 (voice model switch): Jarvis now runs qwen35-voice (Adam's pick by blind A/B: gemma won chat, qwen won
  the practical answers and had 0 misfires), thinking off, spoken budget 180. Three surprises: (1) both candidates
  THINK on Ollama's routes unless told not to, and only `reasoning_effort: "none"` works on the OpenAI route
  (think/enable_thinking/chat_template_kwargs are ignored); on the native route qwen's thinking ran the art
  patcher's 30 s budget out with an empty answer, so native calls now send `think: false` (400 -> retry without).
  (2) Removing a constant (patcher.MODEL) broke two places the tests never ran: a lazy import inside a function
  and an attribute use (`P.MODEL`) in an eval script; grep for `import NAME`, `.NAME` AND lazy imports, and run
  the live tools (art_voice_live, eval_spec_patches) after a model change. (3) The voice model's name lived in
  six places; now homeai/voice_model.py reads it from ZeroClaw's config and tools/switch_voice_model.py changes it.

## Coder upgrade candidates (2026-11-10/11)

Evidence: plans/LLM_UPGRADE_PLAN.md step 3; ~/homeai-bench/coder-eval.jsonl, kv.jsonl.
- **Speed has a cliff, not a slope.** Qwen3.6-35B-A3B with fewer CPU expert layers got
  *slower*: beside Jarvis 46 tok/s at 22 layers, 20-31 below 20; alone 83 tok/s at 6,
  ~40 below 6. Sweep NCPUMOE; never assume "more on GPU = faster".
- **bench_tokps EOS bug:** a 1-token reply reported 1,000,000 tok/s. Report NOT MEASURED
  when generation stops early.
- **Quality (coding mode, worktrees kept):** the 35B built an Android hello-world from a
  one-line request with 0 nudges and passed the planned Android app; it never lied in a
  failure. The dense 27B (31 tok/s) hit ZeroClaw's provider timeout on 2 of 5 tasks.
- **New failure mode: it routes around the environment.** Its CLI couldn't import homeai,
  so it ran `pip install -e` in its worktree, repointing the SHARED .venv (Jarvis's) at
  /tmp. git status can't see that. eval_local_coder.venv_guard now detects and reinstalls;
  builder AGENTS.md forbids installing. After any delegation, check
  `cd / && .venv/bin/python -c 'import homeai; print(homeai.__file__)'` points at the repo.
- **Its tests over-specify** (error-message text, non-str input) and repeat themselves;
  read them, don't count them. tools/inspect_coder_eval.py shows which tests reject the
  reference.

## Overnight unattended work (2026-11-11)
- **A branch in the main checkout is live.** The venv's editable install points at this checkout, so whatever
  branch is checked out is what Jarvis loads on its next restart. Unapproved behaviour changes went on branches
  (`art-mode-lock`, `art-people-check`), gated there, pushed, and the checkout went straight back to `main`.
- **Equivalent mutant: "never release the lock" survived** because dropping the last reference to a file object
  closes it in CPython, which releases the flock. Mutate the bookkeeping (`_depth -= 1`) instead of the close.
- **Indentation-anchored mutants go STALE after refactors** (removing a `try:` moved `coding_defaults()` 4 spaces);
  run the full mutant gate on the branch, not just the new subset.
- **Declared sandboxes on user units are decoration here** (AppArmor userns restriction): the memory units say
  ProtectSystem=strict and still write $HOME. `tools/probe_unit_sandbox.sh UNIT...` checks any unit in seconds.
- Library interop is provable cheaply with fixed-key vectors: Noise NK Python<->Kotlin byte-identical in ~11 s.

## Logins, typing in art mode, voice-first mode lock (2026-11-12)
- **Worktrees beat checking branches out** for unapproved work: `git worktree add ~/src/homeai-wt-X BRANCH`
  plus a `.venv` symlink (remove it before committing: `.venv` is ignored only as a directory). The main checkout
  stays on `main`, so a restart never picks up a branch, and the worktree can be built while the main gate runs.
- **A mutant that removes a loop's exit hangs any test that reaches the loop with real `sleep`**: it only died at
  check_mutants.sh's 300 s cap (twice: 10 min lost). Give polling code injectable `sleep`/`clock`, make the test's
  fake `sleep` fail after a few calls, and point the mutant's selector at that test (`-k gives_up`).
- **I edited a test during a subset mutant run** (breaking the standing rule); stopped it, checked `git status`
  for a left-over mutation, reran. Finish or stop the run first, every time.
- **A mutant's anchor can be broken by my own next edit on the same line** (adding `lock_wait_s=` changed the
  `mode_lock_path())` line): STALE in the full gate. Run the branch's whole mutant subset after any edit to a
  line a mutant matches, not just the new mutants.
- `%h` in a *system* unit is root's home even with User= (systemd docs; unverified here): system-unit templates
  spell the home out (@HOME@).
- **A "nothing happened" assertion right after an action races the I/O thread**: `typed-bus-no-handler-reads`
  survived once in three full runs because the client was dropped a few ms after the check. Wait (bounded) for the
  bad thing to have had time to happen, then assert it didn't (`assert not wait_until(..., timeout=0.5)`).
- **Art F7 (show last N, compare, upscale, save by name), 1cc3a30:** all unit tests and 50 mutants passed, and the
  first live run still failed: `ArtSession.project` is an in-memory copy, while the job queue finishes pictures
  through `store.open()`, so the session saw every picture as pending. Fakes that finish on the session's own
  object hide this; test helpers now finish through a separate `store.open()` like the queue. Rule: state that
  another thread writes is read from the store, not from a cached object. The live probe
  (`tools/art/art_f7_live.py`) found it in one run.
- **ComfyUI caches identical graphs**: a repeated upscale of the same input returned in 0.2 s. Benchmarks must
  vary the input (or the seed) per run, or only the first sample is real.
- **Adam's "assembly instructions for a deck" in art mode failed twice** (patcher: setting without a subject,
  then "not about the picture"), and both times said "the picture stays as it was" with no picture. A failure
  message must match the state it is said in.
- **Adam couldn't leave art mode (18:20, 2026-11-12)**: three natural tries ("switch to voice mode", "cancel art
  mode", "we're done drawing") all missed (956ebac adds them). Two also lost their last word to the S1 other-voice
  split, which ran on 11 of ~24 art turns that evening and mostly cut Adam's own final word ("dragon.",
  "karma.", "mode."). The synthetic bench (99/99 owner words kept) didn't predict this; the household did.
  A way out must not depend on a filter that can eat words.

2026-11-13:
- "All clear" failed twice (11-06, 11-11) because Jarvis typed the phrase to an Echo: HA history showed no light change
  after 06:24 on 11-11. alexa_devices already exposed every routine as a `button.` entity; Jarvis now presses it.
  Look at what an integration exposes before driving another device by text. `tools/ha/inspect_light_history.py`.
- A flaky memory-backup test (3 of 4 runs) was dropdb --force failing on a server worker still in the fresh scratch db;
  dropdb now retries that one error. A flake in code I didn't touch is still worth a cause, not a rerun.
- Jarvis opens the webcam mic as raw ALSA `hw:3,0`, which is exclusive: no second process can listen. Anything that
  needs the room's audio (the interactive-mode recorder) has to tap Jarvis's ring buffer from inside.
- whisper.cpp can print half a UTF-8 character; `text=True` then raised UnicodeDecodeError out of
  `Transcriber.transcribe_file` (voice turns too). Decode with `errors="replace"`. The listen worker retried that clip
  forever, ~13 s a pass, so room lag read 15-26 s; one poison input must be marked done, never retried.
- Room-clip bake-off (`tools/bench_stt_room.py`, 50 real clips, CPU): s/clip small.en 1.09, medium.en 2.44,
  Parakeet TDT 0.6B v3 0.58, large-v3-turbo 2.60. Turbo hears hard far-field lines best but invents "Thank you." /
  "Okay." on 6 of 10 noise clips; Parakeet invents least and is fastest. No ground truth yet: Adam marks the sheet.
- Adam read the room sheet and judged Parakeet made the fewest mistakes: the listen worker now uses it
  (`homeai/stt.py` ParakeetTranscriber, `make_transcriber`). Jarvis's voice turns stay on small.en until measured.
- Ring alerts were dead for a month: firebase-messaging 0.4.5 (HA's Ring push listener) hit an unpadded base64
  key on 2026-10-16, and its catch-all *shut the client down* instead of skipping the message; nothing restarts it.
  A polled sensor kept updating, which hid it. Patched in the container (tools/ha/patch_firebase_messaging.py,
  re-applied by ha_container.sh). Lessons: when an event entity goes quiet but a polled sibling doesn't, read the
  integration's log first; and HA's `/api/history/period/<start>` without `end_time` returns one day only.
- The padding fix alone wasn't enough: pushes then failed with "Invalid EC key". The library slices `dh=` off the
  header by position; picking params by name fixed it (motion seen 2026-11-15 20:34). Upstream already had issues
  #40/#42/#44 and PR #43 for exactly this; search open PRs before writing one (Adam posted a field report on #43).
- 2026-11-17 "all clear"/"red alert" didn't run, and Jarvis said "All clear." anyway. The cause wasn't DNS: the
  MT7925 Wi-Fi lost its AP at 04:31:57 and NetworkManager never retried (silent for 5 h 40 min until a reboot).
  "DNS server refused query" was the local stub with no link behind it. Lessons: check `nmcli -t d` and the
  NetworkManager journal before blaming DNS; never report success for a fallback that is known to do nothing.
  Fixed with an "I can't reach Alexa" reply (152753a) and a root Wi-Fi watchdog that also tells Jarvis what it fixed.
- 2026-11-18 art: "a chimera" drew a dragon 18/18 and "a katana" two blades 18/18 with klein9; saying "one katana
  with one blade" didn't help. Describing instead of naming did ("a lion ... a second head, a goat's head, rising
  from its back ... a living snake for a tail"; "both hands on its one hilt"): chimera parts mostly right, one
  blade 10/16. Lessons: an image model that doesn't know a word needs what it looks like, not counts; a colon
  definition style pulls klein toward plain white character sheets. Jarvis's own voice model (qwen3.5, sees)
  beats minicpm-v as the picture checker (goat's head 40/42 vs 24/42; heads/riders 16/16) once thinking is
  off (with thinking on: 3.2 s and riders 14/16). A checker that answers "ok" must say what it checked: today's
  "ok" was only a people count. The model's own check questions must ask one thing each; a rewrite must copy the
  rest of the prompt word for word, or it fixes one part and breaks another.
- 2026-11-18 Adam: a katana can be held in one hand or two, so the glossary says "by its one hilt" and never picks
  hands (v4: one blade ~3/8 vs "both hands" 10/16; the checker and redraws make up the difference). The words we
  add must not choose what the person left open.
- 2026-11-18 the gate's Android and Noise tests left two Gradle daemons and two Kotlin daemons (~6.5 GB) resident;
  the next art-mode start was OOM-killed loading klein (Adam saw the pop-up). I hadn't run rule 7's post-gate check.
  Both tools now run Gradle with `--no-daemon` and the Kotlin compiler in-process. After every gate:
  `journalctl -k --since <start> | grep -c "Out of memory"`, `ls /var/crash`, and `pgrep -f GradleDaemon`.

## 2026-11-19: "is Jarvis in use?" must read the system journal

`homeai.service` is a system unit on this box, so `journalctl --user -u homeai` is always empty. Art practice's
"nobody spoke for 5 minutes" check used `--user` and would never have seen anyone (found before the nightly timer
went on; the live test run happened to be in a quiet spell). Any "heard:" check goes through
`homeai.service_scope.scope()` (as `tools/switch_voice_model.py` and `tools/art/practice.py` now do), and is tested
once against a log known to contain "heard:" before it is trusted.

2026-11-20: "The swords keep growing" was my rewriter, not klein. The F8 reword step gets a one-line description of
the *wrong* picture to explain what failed, and the voice model pasted it into the new wording ("faces off against a
green-skinned orc holding a smaller sword"); the wording stuck to the feature, so every later picture asked for the
mistake, and by node 021 the prompt said "two longsword blades". Read the stored prompts of a bad project before
blaming the image model. `wording.reword` now refuses a rewrite sharing a 5-word run with the description that the
person didn't say, or a count (two, double, pair...) the person didn't say. Open: the patcher also writes complaints
("he's holding two swords instead of a shield") into features as instructions (F10 step 1).

2026-11-20: A mannequin picture as klein's reference copies the *layout* (two figures facing off, fists up) but
not *what is held*: klein gives every hand in the reference something to hold, so a sword-and-shield stance came
back with a shield on both arms and extra blades (1/8 clean vs 4/8 without a reference). Score scene references
by eye as well as by the checker: the checker scored the layout win and the count loss the same (4/8 vs 3/8).
Also: a model that scores better on counts (ERNIE Turbo 42/48 vs klein 35/48) can still be the wrong choice if it
draws the same picture for every seed (redraws and options stop working) - look at the sheets.

2026-11-21: "The sword sucks" was not misread as an action; it was ignored. The voice model called a judgement
of the picture chatter (about_picture false) or "rewrote" the feature to the same text (2/8 on the eval). A
prompt rule fixed most cases, but asked to rewrite a whole feature to describe the sword better it dropped the
paladin's shield 3/3 and once described a *dull, worn* sword (it matched "terrible"). What worked: a narrow
second ask that only names the thing and describes a good one, and the code splices that phrase into the
feature, so nothing else can be lost. Also: a free string id came back "1" for letter A; give letters as an enum.

2026-11-23: A model that won the blind listening test and saves memory (gemma4-voice: 5.4 vs 7.2 GB, 1.0 vs 1.6 s)
still lost on the work: art features 44/48 vs 48/48 (wrote "a troll resembling an orc", dropped the shield),
spec patches 48/57 vs 57/57, tools 91/96 vs 96/96 (said "I can look that up" and didn't). Guards and prompts
tuned on one model don't carry to another; re-run every eval before a model switch, not just the chat ones.

2026-11-23: Training a custom openWakeWord model ("hey jeeves"): the upstream pipeline is stale against 2026
packages (piper-phonemize has no cp312 Linux wheel, scipy dropped sph_harm, torch>=2.6 weights_only, torchaudio
lost load/info, the new ONNX exporter writes a side .data file, and --convert_to_tflite defaults to the truthy
string "False"); each is patched in tools/wake/install_wake_train.sh. Upstream defaults (negative weight 1500)
gave a model that almost never false-wakes but caught 34% of held-out voices: judge a wake model on BOTH real room
audio (Jarvis's listen-probe clips) and held-out voices, never on the trainer's own recall number.

2026-12-04: A watchdog that can only restart software can't fix locked hardware. The MT7925 Wi-Fi firmware hung
("driver own failed"). The watchdog's reconnects and driver reloads ran on schedule for 7 hours, while the card
had vanished and every step logged "No Wi-Fi device found". Each recovery ladder needs a hardware rung (here a
PCI function reset) and a final "I've given up" state that a person hears about. Two more lessons:
- systemd's 150 s TimeoutStartSec killed a reload half-way; give a oneshot the time its slowest step needs.
- Jarvis's unit has NoNewPrivileges=true, so neither setuid nor sudo can work for his repairs. Root actions go
  through fixed, argument-less units that a polkit rule lets adam start (D-Bus, not exec).

2026-12-04: A system service that uses the desktop's audio server must expect to start before it exists. homeai's
first start at boot fails in PortAudio init until the desktop login brings PipeWire up. The fix is to keep
retrying (`StartLimitIntervalSec=0`, `RestartSec=15`), not to order units: a system unit can't wait for a user
session. Verified at the 12-04 boot: one failure, ready 16 s later.

2026-12-06/07: Three small traps while building reminders, away mode and handle_text:
- `now - (self.arming_since or now)` treats a timestamp of 0 as "unset". The tests start their fake clock at 0,
  so it only showed there. Compare with `is None`.
- A thread started from `_start_status()` ran inside a daemon unit test and wrote a real file under
  ~/.local/share. Start side-effecting threads from `start()`, which tests don't call.
- Renaming a variable that mutant patterns name (`transcript.text` -> `text`) made 13 mutants STALE at once.
  After a rename, grep check_mutants.sh for the old name before running the gate.

2026-12-07: Lessons from the phone app (plans/ANDROID_APP_V1_PLAN.md):
- check_mutants.sh entries are double-quoted bash strings: a `"` inside a sed pattern must be written `\"`, or the
  mutant goes STALE. Three did on the first run.
- websockets (asyncio API): a peer that has stopped reading never sees our close frame, so `close()` waits the
  full close_timeout (10 s default). The relay uses 2 s, and tests use short timeouts on deliberately stalled peers.
- The relay must drain a phone's queued frames before a home-initiated close; otherwise the phone loses
  the last message (e.g. "rate_limited") that explains the close.
- Headless Chromium here needs `--no-sandbox`: Ubuntu's AppArmor blocks its user-namespace sandbox ("No usable
  sandbox!", empty --dump-dom output). Only for our own local test pages.
- Compose BOM 2026.11+ needs compileSdk 37.1, which isn't installed (37.0 is). The app uses BOM 2026.09.00.
- Cross-renderer pixel tests: ~10^5 overlapping additive dots (the hair) differ between correct GL
  implementations, because each dot is rounded to 8 bits. On the test face: AMD vs Mesa software 1.1 mean,
  software vs WebGL port 2.4, face alone 0.4. Judge the hair on blurred images, brightness, and the nearest
  pose, not on raw pixels. Find where the difference comes from (face vs hair) before loosening any tolerance.

2026-12-08: Lessons from putting the phone app live:
- **I took wosotowsky.org down for ~1 minute** (404). nginx.conf includes conf.d/*.conf *before* the website's own
  `server_name _` block, which had no `default_server`, so a new conf.d block became port 80's default. Before adding
  any nginx block to a shared host: read the include order and the default server. A dry run cannot show this.
  deploy_relay.sh now marks the website default (Adam approved) and rolls back by itself if the site's answer changes.
- The website EC2's port 80 is reachable only from its ALB, so certbot HTTP-01 can't work there. Route through the
  ALB instead: an ACM certificate (SNI) plus a DNS alias. No new ports, rules or target groups.
- A WebView inside Compose's AndroidView without layoutParams is WRAP_CONTENT, so the page's layout height is 0:
  `html` is 0 px high and the face is invisible, even though frames still "draw" at 300x150. Set MATCH_PARENT, and
  check the canvas's CSS size, not just fps.
- The face at 1439x1215 with 200k hair points holds 60 fps on a Pixel 6 Pro (WebView 158). The hair-count worry
  was unfounded.
- `ssh-agent` started in Adam's terminal is invisible to my shell, which uses the desktop agent
  (/run/user/1000/gcr/ssh). Ask him to `ssh-add` into that socket.
- The gateway's unit has ProtectHome=read-only, so key loading must never write when nothing needs writing (it
  chmod'ed the key folder on every start and crash-looped).

2026-12-08: **Broke standing rule 6** (probes must not let the agent's tool calls run). probe_phone_talk.py and
probe_talk_transcript.py sent a Piper "status update" through the real text socket, assuming the fixed-reply path.
Jarvis misheard it ("Just update.", "Data Subtit") 13 times, so 13 turns reached the real voice agent, whose own
tools are not restricted on the app path.
- Evidence after the fact: every reply was a clarifying question; nothing landed in long-term memory. But no log
  records the agent's tool calls (ZeroClaw writes nothing to the journal, and runtime-trace.jsonl has no tool
  events), so "nothing happened" is unverified.
- Lesson: a fixed phrase is not a safe input once speech recognition sits in front of it. Probes that go through
  speech recognition must use a mode that cannot reach the agent (`probe`: transcribe, then read back what was
  heard).
- Also learned: Jarvis's transcriber mishears Piper saying "status update" even raw (no codec involved), so the
  app's audio path wasn't the cause.

2026-12-08: **"Sautee Nacoochee" from the phone: three separate faults, found one at a time.**
- Whisper misheard the name. Fixed by `HOMEAI_WHISPER_PROMPT` (5043b0d; measured with `tools/bench_whisper_prompt.py`).
- The geocoder doesn't know the name, and the agent failed outright on the tool's "unknown location" ("Something
  went wrong" after 3 attempts). Fixed by retrying shorter names (dc81202).
- A later reply gave numbers (high 64, low 45) that the tool doesn't return (high 58, low 36), and nothing
  recorded what the tool had said. Now every call to our MCP tools is audited (`homeai/tool_audit.py`,
  `tools/inspect_tool_calls.py`).
- **Lesson:** before blaming load (I first blamed the mutant run's VRAM for the agent failures), look at the
  failing question's tool call with `probe_agent_prompt.py --real-reply`, which now prints the suppressed calls.
  The model calling something that errors is a more common cause than contention.
- **Still open:** the model fails outright instead of saying it couldn't find something, when a tool returns
  an error.

2026-12-09: **My tool audit broke inside the service sandbox, and its warning hid the real error.**
- `~/.local/state` is read-only to homeai.service (ProtectHome=read-only plus ReadWritePaths). My live check
  ran outside the sandbox, so it passed.
- The warning then filled the first 200 characters of the agent's stderr, the only part the error message kept.
  Adam's "weather tomorrow" failed with that warning as the reported cause.
- Fixed: the audit now lives in `~/.local/share/homeai`, and agent errors show the agent's own "Error:" line or
  the end of stderr.
- **Lesson:** anything the daemon or its MCP servers write must sit under the unit's ReadWritePaths, and be
  checked in a real turn, not only from my shell. Also: every MCP server's stderr lands in the agent's error
  text, so it must stay quiet.

2026-12-09: **Weather answers failed because the reply was in the wrong field.** With thinking on
(reasoning_effort medium), qwen35-voice writes its whole reply after a tool call into `reasoning` and leaves
`content` empty. ZeroClaw then fails with "invalid semantic completion".
- Measured with `tools/bench_tool_followup.py` (`probe_agent_prompt.py --allow-weather`, which lets only the
  read-only weather tool run): 12/12 empty across today, tomorrow, Saturday and Sautee.
- Live weather with a tool last worked 2026-11-10; the first failure was 2026-12-08. Nothing in ZeroClaw, Ollama
  or the model changed in between that I could find; cause unknown.
- Fix (config, not code): `[providers.models.custom.voice] fallback = ["custom.voice_plain"]`, the same model with
  reasoning_effort none. After 8/8 empty first replies, 8/8 answers came from it, with the tool's numbers. Cost:
  ZeroClaw's 2 provider retries first (about 1.5 s each). `tools/switch_voice_model.py` now moves the fallback
  along with the voice model.
- **Lesson:** "invalid semantic completion" means an empty `content`. Read the raw reply before suspecting load.
