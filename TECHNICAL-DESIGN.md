# Technical design & implementation plan

**Project:** multilingual meeting transcriber (LT + EN), local-first
**Companion docs:** `MVP-spec.md` (product decisions), `PLAN.md` (calendar)
**Target runtime:** one laptop, CPU only, Python 3.11/3.12, Windows or Linux
**Status:** design frozen; implementation starts at T-01

---

## 1. Purpose

This document is the engineering contract. It fixes module boundaries, data structures, algorithms, failure behaviour and the work breakdown, so that implementation is typing rather than deciding. Product scope is not re-argued here; where this document and `MVP-spec.md` disagree, the spec wins and this document gets corrected.

## 2. Requirements

### 2.1 Functional

| ID | Requirement | Verified by |
|---|---|---|
| FR-01 | CLI transcribes one local audio file to JSON + SRT + MD | `python -m app.cli samples/x.m4a -o out/` |
| FR-02 | Every output segment carries `start`, `end`, `speaker`, `lang`, `text` | JSON schema test |
| FR-03 | Speaker labels are anonymous per file (`SPEAKER_00…`), renameable | Web rename test |
| FR-04 | Language tag per segment ∈ {`lt`, `en`, `und`} | LID test |
| FR-05 | Web UI: upload, progress, transcript, rename, download | Manual demo |
| FR-06 | Pipeline makes no network calls after models are cached | `HF_HUB_OFFLINE=1` run |
| FR-07 | Input codecs: wav, mp3, m4a, ogg, flac | Codec fixture test |
| FR-08 | Optional `--speakers N` hint; auto-detect otherwise | Diarization test |

### 2.2 Non-functional

| ID | Requirement | Target | Measured |
|---|---|---|---|
| NFR-01 | Wall clock, 10 min audio, 8-core laptop CPU | ≤ 6 min | Day 1 + day 4 |
| NFR-02 | Peak RSS | ≤ 3 GB | Day 1 |
| NFR-03 | Max input duration | 60 min (configurable) | Day 6 |
| NFR-04 | Cold start (models on disk) | ≤ 20 s | Day 6 |
| NFR-05 | Audio never leaves the process | no HTTP client in pipeline | code review |
| NFR-06 | Crash on one job never kills the server | error captured into job state | Day 6 |

## 3. Architecture

### 3.1 Shape

A linear batch pipeline behind two thin front-ends. No service mesh, no message broker, no database.

```
┌─────────────┐        ┌──────────────────────────────────────────────┐
│  cli.py     │───────▶│                pipeline.run()                │
└─────────────┘        │                                              │
                       │ ingest → asr → diarize → lid → merge → write │
┌─────────────┐        │                                              │
│  web.py     │───────▶│  one job at a time, state on disk            │
│ (FastAPI)   │◀───────│                                              │
└─────────────┘        └──────────────────────────────────────────────┘
      │                              │
      ▼                              ▼
 data/jobs/<id>/                data/jobs/<id>/
 meta.json, result.json,        input.wav, out.srt, out.md
```

### 3.2 Why this decomposition

| Option | Verdict |
|---|---|
| WhisperX end-to-end | Rejected: pulls a wav2vec2 alignment stage that is expensive on CPU and unnecessary at segment resolution; no per-segment LID; harder to tune the merge |
| faster-whisper + pyannote + own merge | **Chosen**: each stage independently measurable, swappable, and the merge is the only novel code (~150 lines) |
| Pure SpeechBrain (embeddings + clustering) | Fallback C: no gated models, but clearly worse diarization; keeps the schedule alive if pyannote fails on day 2 |
| Cloud ASR | Rejected by NFR-05 and the product's privacy claim |

The novel surface is deliberately small: `merge.py` and `lid.py` windowing. Everything else is glue over three mature libraries.

### 3.3 Process model

- CLI: single process, synchronous, prints stage timings.
- Web: one uvicorn process; `queue.Queue` + **one** worker thread. Concurrency 1 is a feature — Whisper already uses every core, a second job would thrash and can OOM.
- Job state is a directory. No in-memory registry survives a restart; the UI reads `meta.json`.

## 4. Module design

Package layout and line budgets (estimates, not limits):

```
app/
  __init__.py
  config.py      ~40   env + defaults, one Options dataclass
  ingest.py      ~30   decode → 16 kHz mono wav
  asr.py         ~60   faster-whisper wrapper
  diarize.py     ~50   pyannote wrapper
  lid.py         ~80   windowing + smoothing + VoxLingua
  merge.py       ~70   assign + coalesce
  writers.py     ~90   json / srt / md
  pipeline.py    ~90   orchestration + stage timing + error mapping
  jobs.py        ~80   job dir, meta.json, state machine, worker thread  (built)
  cli.py         ~50   argparse
  web.py         ~120  routes + lifespan
  static/index.html ~120
```

### 4.1 Contracts

```python
# config.py
@dataclass(frozen=True)
class Options:
    asr_model: str = "small"          # tiny|base|small|medium
    asr_threads: int = 0              # 0 = cpu_count
    diar_model: str = "pyannote/speaker-diarization-3.1"
    lid_model: str = "speechbrain/lang-id-voxlingua107-ecapa"
    num_speakers: int | None = None
    min_speakers: int = 1
    max_speakers: int = 4
    max_duration_s: int = 3600
    min_utterance_gap_s: float = 0.8
    lid_min_window_s: float = 2.0
    hf_token: str | None = None

# ingest.py
def to_wav16k(src: Path, dst: Path) -> float        # returns duration in seconds

# asr.py
@dataclass
class Seg:
    start: float; end: float; text: str
    speaker: str = "SPEAKER_00"; lang: str = "und"

def transcribe(wav: Path, opt: Options) -> tuple[list[Seg], float]

# diarize.py
@dataclass
class Turn:
    start: float; end: float; speaker: str

def diarize(wav: Path, opt: Options) -> list[Turn]   # may return [] → single speaker

# lid.py
def tag_languages(wav: Path, segs: list[Seg], opt: Options) -> None

# merge.py
def assign_speakers(segs: list[Seg], turns: list[Turn]) -> None
def resolve_und(segs: list[Seg], fallback: str) -> None
def coalesce(segs: list[Seg], max_gap: float) -> list[Seg]

# writers.py
def write_all(result: dict, out_dir: Path) -> dict[str, Path]

# pipeline.py
def run(src: Path, out_dir: Path, opt: Options, on_stage=None) -> dict
```

`on_stage(name, pct)` is the only callback; the web layer uses it to update `meta.json`, the CLI to print.

### 4.2 Ingest

Decode with PyAV (already a faster-whisper dependency — no ffmpeg install), resample to 16 kHz mono s16, write with stdlib `wave`.

```python
resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
```

Output path is always `data/jobs/<id>/input.wav`, even for CLI (a temp dir cleaned afterwards). Every downstream stage reads exactly one format — this kills the whole class of "pyannote can't read m4a on Windows" bugs.

Reject when: no audio stream, duration 0, duration > `max_duration_s`.

### 4.3 ASR

```python
model = WhisperModel(opt.asr_model, device="cpu", compute_type="int8",
                     cpu_threads=opt.asr_threads or os.cpu_count())
segments, info = model.transcribe(
    str(wav),
    language=None,                  # detect; LT and EN share the model
    beam_size=5,
    vad_filter=True,                # Silero VAD = fragmentation requirement
    vad_parameters={"min_silence_duration_ms": 500},
    condition_on_previous_text=False,  # stops hallucination loops across switches
    word_timestamps=False,          # see §5.4
)
```

`info.language` / `info.duration` become the file-level fallback for `resolve_und`.

### 4.4 Diarization

```python
pipe = Pipeline.from_pretrained(opt.diar_model, token=opt.hf_token)  # 3.3+: token=, older: use_auth_token=
pipe.to(torch.device("cpu"))
diar = pipe(str(wav), num_speakers=opt.num_speakers,
            min_speakers=opt.min_speakers, max_speakers=opt.max_speakers)
# rapid iterations:
for turn, _, label in diar.itertracks(yield_label=True): ...
```

Version guard: if the returned object has `.speaker_diarization` (newer pipelines), iterate that attribute instead. Both paths in one 4-line helper.

If `num_speakers` is given it overrides min/max; that is the escape hatch when auto-detection merges two people into one label.

### 4.5 Language ID

VoxLingua107 ECAPA on 16 kHz windows; the model wants ≥ ~2 s of audio.

**Ordering decision:** LID runs on ASR segments **before** coalescing, because `lang` is a merge key. Coalescing first would require splitting later.

```python
# 1. per-segment window: extend short segments into same-speaker neighbours
for s in segs:
    wav = slice_extended(s, target=lid_min_window_s, same_speaker_only=True)
    label, score = classify(wav)          # text_lab[0] normalised: strip "[]", lower()
    s.lang = label if label in {"lt","en"} and score >= 0.5 else "und"

# 2. smoothing: a short island between two equal labels is a LID error
for prev, cur, nxt in triples(segs):
    if cur.lang != prev.lang and cur.lang == nxt.lang is False and (cur.end-cur.start) < 2.0:
        cur.lang = prev.lang

# 3. und → nearest resolved label of the SAME speaker, else file-level info.language, else "und"
#    (without diarization every segment is SPEAKER_00, so only the file language is used)
```

Rationale: Whisper's own per-window language detection is the alternative, but it is not exposed per segment in a stable way and it conflates "language of the audio" with "language the decoder chose". VoxLingua is a cheap independent opinion.

**Revision (Dec 2026, after the first prototype test).** On a synthetic lt/en conversation VoxLingua107 never output `lt` (Polish/Latin instead), `und` took the *previous* label regardless of speaker, so Lithuanian turns after English ones became `en`, and with `--language lt` the English turns came out partly Lithuanian. Changes:

1. Step 1 now has three sources, in order: VoxLingua's top label (`lt`/`en`, p ≥ 0.5); VoxLingua's lt-vs-en share P(lt)/(P(lt)+P(en)) ≥ 0.8 with P(lt)+P(en) ≥ 0.05 (the system only supports two languages, so a third-language top label still carries signal); Whisper `detect_language` on the same window, lt-vs-en share ≥ 0.7 with mass ≥ 0.2. Each segment records its source in `lang_src`.
2. Smoothing only inside one speaker's turns: a short "yes" from someone else may really be the other language.
3. `und` resolution by speaker (above).
4. New stage `redecode` (after LID, before coalescing): segments whose evidence-backed tag differs from the language Whisper decoded the file in are decoded again in their own language. Borrowed tags (`speaker`, `file`) are never re-decoded — decoding in the wrong language garbles good text.

### 4.6 Merge

```python
def assign_speakers(segs, turns):
    if not turns:
        for s in segs: s.speaker = "SPEAKER_00"
        return
    for s in segs:
        best, best_ov = None, 0.0
        for t in turns:
            ov = min(s.end, t.end) - max(s.start, t.start)
            if ov > best_ov:
                best, best_ov = t, ov
        if best is None:                       # segment sits in a diarization gap
            best = min(turns, key=lambda t: _gap(s, t))
        s.speaker = best.speaker
```

Complexity O(segments × turns); 10 min audio ≈ 200 × 60 = negligible. No interval tree.

```python
def coalesce(segs, max_gap):
    out = []
    for s in segs:
        p = out[-1] if out else None
        if p and p.speaker == s.speaker and p.lang == s.lang and s.start - p.end <= max_gap:
            p.end, p.text = s.end, (p.text + " " + s.text).strip()
        else:
            out.append(copy(s))
    return out
```

Known limit, accepted: a segment that straddles a speaker change gets one speaker (max overlap). Fixing it needs word timestamps; see §5.4.

### 4.7 Writers

- `result.json` — the schema in §5.1, UTF-8, `ensure_ascii=False`, `indent=2`.
- `out.srt` — `HH:MM:SS,mmm`, numbering from 1, block:
  `1\n00:00:00,000 --> 00:00:04,320\nSpeaker 1: text\n`
  Guard: `end = max(end, start + 0.01)`; strip newlines inside text.
- `out.md` — header (file, duration, models, speakers, language mix %) + `**[00:00] Speaker 1 (lt):** text`.

Timestamps are formatted with `int(ms)` truncation, not rounding, so no segment ever starts after it ends.

## 5. Data model

### 5.1 Result schema (frozen)

```json
{
  "schema": 1,
  "file": "meeting.m4a",
  "duration_s": 612.4,
  "created": "2026-12-04T20:10:00+02:00",
  "models": {"asr": "small/int8", "diar": "pyannote/speaker-diarization-3.1", "lid": "voxlingua107"},
  "timings_s": {"ingest": 4.1, "asr": 141.0, "diarize": 96.3, "lid": 3.2, "merge": 0.05},
  "speakers": [{"id": "SPEAKER_00", "label": "Speaker 1", "langs": ["lt"]}],
  "segments": [
    {"start": 0.0, "end": 4.32, "speaker": "SPEAKER_00", "lang": "lt", "text": "Sveiki, pradedam."}
  ],
  "warnings": ["1 speaker detected", "language ID confidence low: 12 segments"]
}
```

`schema` exists so v1.1 can change shape without silent breakage. `timings_s` is not decoration — it is the performance table for the write-up, produced by every run for free.

### 5.2 Job directory

```
data/jobs/<uuid32>/
  input.wav      normalised audio (deleted on success unless --keep)
  meta.json      {id, status, stage, pct, created, file, error, warnings}
  result.json
  out.srt
  out.md
```

`meta.json` writes are atomic: write `meta.json.tmp` in the same directory, then `os.replace`. The UI polls every 2 s and must never read a half-written file.

### 5.3 State machine

```
queued → ingesting → asr → diarize → lid → redecode → merge → writing → done
                                                   ↘ error(any state)
```

`error` carries `{code, message}` from the taxonomy in §7.

### 5.4 Explicit non-goals in the data model

No word-level timestamps, no confidence per word, no overlapping-speaker flags. Adding words[] costs 30–50 % ASR time on CPU and only pays off if a UI highlights mid-segment switches — which v1 does not.

## 6. Interfaces

### 6.1 CLI

```
python -m app.cli INPUT [-o OUTDIR] [--speakers N] [--model small|medium]
                        [--json-only] [--keep-wav] [--quiet]
```

Exit codes: `0` ok, `2` bad input/codec, `3` model/auth problem, `4` no speech detected, `5` internal.

### 6.2 HTTP

| Method | Path | Body / response |
|---|---|---|
| GET | `/` | HTML |
| POST | `/jobs` | multipart `file` → `{"id": "…"}` (202) |
| GET | `/jobs/{id}` | `meta.json` + `result.json` when done |
| POST | `/jobs/{id}/speakers` | `{"SPEAKER_00": "Medas"}` → rewrites `out.srt`, `out.md` |
| GET | `/jobs/{id}/export.srt|json|md` | file download |
| DELETE | `/jobs/{id}` | remove dir (privacy button) |

Rules: `id` must match `^[0-9a-z]{32}$` before any path join, then `Path.resolve().is_relative_to(DATA_DIR)`. Uploads stream to disk with a 200 MB cap and are rejected on the first byte over. No list endpoint, no auth — it binds `127.0.0.1` and that is the security model.

### 6.3 Configuration

| Env | Default | Purpose |
|---|---|---|
| `HF_TOKEN` | — | required for pyannote |
| `APP_DATA_DIR` | `./data` | job storage |
| `APP_ASR_MODEL` | `small` | CPU budget knob |
| `APP_MAX_DURATION_S` | `3600` | reject long files |
| `APP_MAX_UPLOAD_MB` | `200` | reject huge uploads |
| `HF_HUB_OFFLINE` | unset | `1` in the demo to prove FR-06 |

## 7. Error taxonomy

Every failure maps to one code, one user sentence, one HTTP status. No stack traces reach the UI.

| Code | Cause | Detection | User sees | HTTP |
|---|---|---|---|---|
| `NO_TOKEN` | no `HF_TOKEN` | pyannote/pipeline init | "Hugging Face token missing — see README" | 400 |
| `GATED_MODEL` | terms not accepted | HF 403/401 | "Accept the model terms on huggingface.co" | 400 |
| `BAD_CODEC` | ffmpeg-less decode failure | `av.error` | "Unsupported file — try wav/m4a/mp3" | 415 |
| `NO_AUDIO` | no audio stream / 0 s | ingest | "No audio track found" | 422 |
| `TOO_LONG` | > `max_duration_s` | probe | "File longer than 60 min" | 413 |
| `NO_SPEECH` | ASR returns 0 segments | asr | "No speech detected" (not an error state, a warning) | 200 |
| `OOM` | `MemoryError`/`RuntimeError` | pipeline | "Out of memory — try `--model base`" | 500 |
| `INTERNAL` | anything else | pipeline | "Processing failed, see server log" | 500 |

`NO_SPEECH` is deliberately a warning: a silent recording still yields a valid empty result.

## 8. Performance budget

Measured on day 1 and day 4; numbers below are expectations, not promises. 10 min of 16 kHz mono audio, 8 logical cores.

| Stage | Expected | Hard limit | If over limit |
|---|---|---|---|
| ingest | 3–8 s | 20 s | check decode loop is not per-frame Python |
| ASR `small` int8 | 90–240 s | 300 s | drop to `base`; shorten demo file |
| ASR `medium` int8 | 240–480 s | — | only if day-1 timing leaves headroom |
| diarization | 60–150 s | 240 s | reduce `max_speakers`, or accept 2× wait |
| LID | 2–10 s | 30 s | batch tensors, skip windows < 1 s |
| merge + write | < 0.5 s | 2 s | — |
| **total** | **3–6 min** | **9 min** | NFR-01 fails → fall back to `base` + drop LID to file-level |

Memory: models ~700 MB resident (`small`), diarization peak scales with file length — 2.2 GB measured at 10 min is expected; 60 min is where it gets uncomfortable and the cap exists.

## 9. Testing

Ponytail rule: new non-trivial logic gets a small check. The merge, the SRT formatter and the LID smoothing are the three places where a silent bug costs a day of confusion.

| Test | File | Asserts |
|---|---|---|
| overlap assignment | `tests/test_merge.py` | segment 2.0–6.0 over turns A[0–3] B[3–10] → B |
| gap fallback | `tests/test_merge.py` | segment in a diarization hole gets nearest turn's speaker |
| empty diarization | `tests/test_merge.py` | all segments → `SPEAKER_00`, no crash |
| coalesce | `tests/test_merge.py` | same speaker+lang merges; different lang does not; gap > 0.8 does not |
| LID smoothing | `tests/test_lid.py` | 1.2 s island between two LT segments becomes LT |
| SRT format | `tests/test_writers.py` | `00:00:00,000 --> 00:00:04,320`, end > start, UTF-8 diacritics intact |
| JSON schema | `tests/test_writers.py` | keys of §5.1 present, `segments` ordered by start |
| ingest | `tests/test_ingest.py` | stereo 48 kHz mp3 → mono 16 kHz wav, duration within 0.1 s |
| path safety | `tests/test_web.py` | `GET /jobs/../../etc/passwd` → 404 |

Fixtures: one 10 s clip committed under `samples/` (small, consented). ASR output is not asserted in unit tests — that is the eval harness's job.

Integration check (`make smoke`): 20 s clip through the real pipeline, assert non-empty segments and three files exist.

## 10. Evaluation methodology

`eval/eval.py` reads hand labels and a `result.json`, prints one table.

| Metric | Definition | Why this and not the textbook one |
|---|---|---|
| WER | `jiwer.wer` on 3 min hand-typed reference, normalised: lowercase, strip punctuation, keep diacritics | Standard; 3 min is enough to compare `small` vs `medium` |
| Speaker attribution | % of labelled turn-time correctly attributed | Full DER needs `pyannote.metrics` (extra dep, extra day); attribution accuracy is the number that explains the demo |
| LID accuracy | % of labelled segments with correct `lt`/`en` | Directly the FR-04 claim |
| Code-switch recall | % of segments where the speaker changed language *and* the label changed | The project's own risk, so it gets its own line |

Labels: `eval/labels/<name>.json` — `{"segments":[{"start":0,"end":4.3,"speaker":"A","lang":"lt"}]}` plus `eval/labels/<name>.txt` for WER. Speaker `A`/`B` map to pyannote labels by best-match (Hungarian or brute force over 4! permutations — brute force is fine at 4 speakers).

## 11. Security & privacy

- Audio and transcripts stay under `data/`; `.gitignore` covers `data/`, `samples/`, `.env`, `models/`.
- The only network use is HF model download on first run; `HF_HUB_OFFLINE=1` in the demo makes FR-06 falsifiable.
- Job ids are uuid4 hex, validated before path joins; no user filename is ever used as a path component.
- Uploaded files are deleted with the job (`DELETE /jobs/{id}`); startup sweep removes jobs older than 7 days.
- No shell calls anywhere; PyAV is the only decoder (no `ffmpeg` subprocess, no injection surface).
- Server binds `127.0.0.1`; exposing it on the LAN is out of scope and undocumented.

## 12. Work breakdown

Estimates include testing, not documentation. `T-` ids are stable — the commit message for each task is `T-07: coalesce by speaker+lang`.

| ID | Task | h | Depends | Done when |
|---|---|---|---|---|
| T-01 | venv, CPU torch, requirements, `.env.example`, `.gitignore` | 1 | — | imports succeed |
| T-02 | `config.py` Options + env loading | 0.5 | T-01 | `Options()` prints defaults |
| T-03 | `ingest.py` PyAV → wav16k | 2 | T-01 | m4a/stereo/48k → mono 16k, duration ±0.1 s |
| T-04 | `test_ingest.py` | 0.5 | T-03 | green |
| T-05 | `asr.py` + CLI `--asr-only` | 2 | T-02, T-03 | text printed, stage timing logged |
| T-06 | Day-1 timing run: `small` vs `medium`, record NFR-01 numbers | 1 | T-05 | model choice written down |
| T-07 | `diarize.py` + `--diarize-only` | 2.5 | T-05 | turns printed, runtime logged |
| T-08 | Hand-label 10 min speaker turns | 1.5 | — | `eval/labels/demo.json` exists |
| T-09 | `merge.assign_speakers` + gap fallback | 1.5 | T-07 | speaker on every segment |
| T-10 | `merge.coalesce` | 1 | T-09 | gaps/langs respected |
| T-11 | `test_merge.py` (4 cases) | 1 | T-09, T-10 | green |
| T-12 | `lid.py` windowing + VoxLingua | 2.5 | T-05 | `lt`/`en` on clean windows |
| T-13 | `lid.py` smoothing + `und` resolution | 1.5 | T-12 | islands corrected |
| T-14 | `writers.py` json/srt/md | 2 | T-10 | three files, valid format |
| T-15 | `test_writers.py` | 1 | T-14 | green |
| T-16 | `pipeline.py` orchestration + `timings_s` | 2 | T-03…T-14 | one call produces a result dict |
| T-17 | `test_pipeline` smoke on 20 s clip | 1 | T-16 | non-empty segments |
| T-18 | Hand-type 3 min LT/EN reference | 1.5 | — | labels `.txt` exists |
| T-19 | `eval/eval.py` WER + attribution + LID (+ permutation match) | 3 | T-16, T-18 | one table on stdout |
| T-20 | Tuning pass: `num_speakers`, VAD silence, `max_gap` | 2 | T-19 | numbers improve or are explained |
| T-21 | `jobs.py` state machine + atomic meta + worker thread | 2.5 | T-16 | CLI-less job runs to `done` |
| T-22 | `web.py` routes + lifespan worker | 2.5 | T-21 | upload via curl → 202 → done |
| T-23 | `index.html` upload/poll/table/rename/download | 4 | T-22 | full loop in browser |
| T-24 | `test_web.py` path safety + rename rewrites SRT | 1.5 | T-22, T-23 | green |
| T-25 | Error taxonomy wiring + user-facing strings | 2 | T-16 | each code reproduced once |
| T-26 | README: install, run, measured numbers, limits | 2 | T-20 | stranger can run it |
| T-27 | Offline proof run (`HF_HUB_OFFLINE=1`) | 0.5 | T-26 | same output, no network |
| T-28 | Demo rehearsal + 2 min recording | 1.5 | all | runs unattended |

**Total:** ~47 h ≈ six 8-hour days plus buffer. Critical path: T-01 → T-03 → T-05 → T-07 → T-09 → T-16 → T-21 → T-22 → T-23.

Cut line if the path slips, in order: T-28, T-27, T-23 (UI goes read-only), T-20, T-12–T-13 (LID → file-level tag), T-26 stays no matter what.

## 13. Risks

| Risk | Likelihood | Impact | Mitigation | Trigger |
|---|---|---|---|---|
| pyannote breaks on Windows (torch/torchaudio) | medium | blocks T-07 | pin torch 2.x CPU; wav-only input; fallback SpeechBrain+sklearn | > 4 h lost → fallback |
| HF gate friction | medium | blocks T-07 | do it on day 0, token in `.env` | 403 → `GATED_MODEL` path |
| CPU too slow for `medium` | high | quality drop | `small` is the default; measure, don't assume | > 5× realtime |
| VoxLingua label format drift | medium | T-12 | normalise `text_lab`, accept `lt`/`en` prefixes | attribute error |
| LID noise on short segments | high | bad tags | 2 s windows + smoothing; `und` allowed | < 70 % accuracy |
| Long file OOM in diarization | medium | crash | 60 min cap, chunked diarization documented as v1.1 | `MemoryError` |
| ASR hallucination on silence/music | high | garbage text | `vad_filter`, `condition_on_previous_text=False`, `no_speech` check | repeated phrases |
| Scope creep from "nice" transcript UI | high | blows the week | UI has exactly five controls | any sixth control |

## 14. Out of scope, named

Streaming, translation, summaries, search, cross-file speaker identity, overlapping speech, per-word language tags, word-level timestamps, GPU path, multi-user/auth, Docker, i18n of the UI. Each is a v1.1+ line in the README, not a stub in the code.

## Appendix A — dependencies

```
faster-whisper>=1.0
pyannote.audio>=3.1,<4
speechbrain>=1.0
torch                 # install separately from the CPU index
fastapi>=0.110
uvicorn[standard]>=0.29
python-multipart      # upload form
jiwer                 # eval only
pytest                # dev only
```

Install order matters: `pip install torch --index-url https://download.pytorch.org/whl/cpu` **before** `pip install -r requirements.txt`, otherwise pip resolves the CUDA wheel (~2.5 GB) on Windows.

## Appendix B — glossary (for the write-up)

| Lithuanian (slide) | English | Code |
|---|---|---|
| triukšmo mažinimas | noise reduction | cut (VAD only) |
| fragmentavimas | segmentation / VAD | `vad_filter` |
| kalbėtojų atskyrimas (diarizacija) | speaker diarization | `diarize.py` |
| kalbos atpažinimas (ASR) | speech recognition | `asr.py` |
| kalbos identifikavimas (LID) | language identification | `lid.py` |
| transkripcija su žymomis | labelled transcript | `merge.py` + `writers.py` |
| apimtis | scope | §2 |
| rizika | risk | §13 |

## Appendix C — open items

1. Does the course require a fixed document format (Word/PDF) for submission? If yes, this markdown converts cleanly — ask before formatting by hand.
2. Who owns consent for the demo recording? Needed before committing `samples/`.
3. Is a second machine (4-core) part of the demo? If yes, run T-06 on it too.
