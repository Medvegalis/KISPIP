# Meeting transcriber (LT + EN), local-first

One audio file in → `result.json` + `out.srt` + `out.md` out, with speaker labels and an
`lt` / `en` / `und` language tag per segment. CPU only, one process, no network after the
models are on disk.

This is the implementation of `TECHNICAL-DESIGN.md` — the pipeline (§4), the CLI (§6.1), the
local web UI with its job queue (§5.2–5.3, §6.2) and the evaluation script (§10).

## How it works

Seven stages, each in its own module, orchestrated by `app/pipeline.py`:

```
audio file → ingest → asr → diarize → lid → redecode → merge → write → result.json / out.srt / out.md
```

| Stage | Module | What happens |
|---|---|---|
| **ingest** | `app/ingest.py` | PyAV decodes wav/mp3/m4a/ogg/flac (no system ffmpeg needed — the wheel ships it) and normalises everything to one 16 kHz mono s16 wav, so every later stage reads a single format. The duration cap is enforced before decoding. |
| **asr** | `app/asr.py` | faster-whisper on CPU, int8, VAD on, no word timestamps. Returns timed segments plus the file-level detected language. `--language lt\|en` overrides detection; otherwise Whisper guesses from the first 30 s. |
| **diarize** | `app/diarize.py` | pyannote 3.x on CPU gives speaker turns. Compatibility shims keep pyannote 3.x working with `huggingface_hub >= 1.0` and `torch >= 2.6` (checkpoint loading). |
| **lid** | `app/lid.py` | Each ASR segment (extended to ≥ 2 s within the same speaker) gets `lt`/`en` from, in order: VoxLingua107's top label if it is `lt`/`en` with p ≥ 0.5; else VoxLingua's lt-vs-en share if ≥ 0.8 (and P(lt)+P(en) ≥ 0.05); else Whisper's own lt-vs-en probabilities on that window (≥ 0.7). Short islands inside one speaker's turns are smoothed; leftovers `und` take the nearest label **of the same speaker**, else the file language. |
| **redecode** | `app/asr.py` | Whisper decodes the whole file in one language, so the other language comes out transliterated. Segments whose tag (from audio evidence, not a borrowed one) differs from the decoding language are decoded again in their own language. `--no-redecode` skips it. |
| **merge** | `app/merge.py` | Each ASR segment takes the diarization turn it overlaps most (or the nearest turn if it falls in a gap). Same-speaker, same-language neighbours within 0.8 s are then coalesced into cues of at most 15 s, so the timestamps keep meaning something. |
| **write** | `app/writers.py` | `result.json` (frozen schema 1), `out.srt`, `out.md`. |

Design decisions that follow from this: the merge and LID windowing are the only original
logic — everything else is glue over three mature libraries; the stage order matters (LID
runs on ASR segments, before coalescing, because `lang` is a merge key); and a missing
optional stage degrades the result instead of failing the job (see below).

Audio never leaves the machine, but the first run does download models. Prove offline
operation afterwards with `HF_HUB_OFFLINE=1`.

## Output

| File | Contents |
|---|---|
| `result.json` | `file`, `duration_s`, `models`, `speakers`, `segments` (`start`, `end`, `speaker`, `lang`, `text`), `timings_s`, `warnings` — schema 1 |
| `out.srt` | speaker-labelled subtitles, `HH:MM:SS,mmm` timestamps |
| `out.md` | one-screen summary (`duration`, models, speakers, language mix) plus a readable transcript |
| `input.wav` | the normalised audio — only kept with `--keep-wav` |

```json
{
  "schema": 1,
  "duration_s": 612.4,
  "speakers": [{"id": "SPEAKER_00", "label": "Speaker 1", "langs": ["lt"]}],
  "segments": [
    {"start": 0.0, "end": 4.32, "speaker": "SPEAKER_00", "lang": "lt", "text": "Sveiki, pradedam."}
  ],
  "warnings": ["1 speaker detected"]
}
```

## Requirements

- **Python 3.12** (tested on 3.12.10; 3.13+ untested)
- ~4 GB free disk for the environment, plus ~1.5 GB of models cached on the first run
- No GPU, no system ffmpeg (PyAV ships its own decoders)

The heavy stack, installed by `requirements.txt`:

| Package | Used for |
|---|---|
| `torch` 2.8 / `torchaudio` 2.8 (CPU) | runtime for pyannote and speechbrain |
| `faster-whisper` | ASR (CTranslate2, int8 on CPU) |
| `pyannote.audio` 3.x | speaker diarization (gated model, needs a token) |
| `speechbrain` | VoxLingua107 per-segment language ID |
| `av`, `numpy`, `huggingface_hub`, `lightning` | audio decode, arrays, model download, checkpoint loading |

Both torch pins matter. Install torch **before** `requirements.txt`, or pip resolves the
~2.5 GB CUDA wheel on Windows; and torchaudio must be **2.8**, because pyannote 3.x imports
`torchaudio.AudioMetaData`, which 2.9 removed.

## Install

### Windows

```powershell
winget install -e --id Python.Python.3.12
```

Then from the project root (open a new terminal after the winget step):

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass -Force    # only if Activate.ps1 is blocked
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
```

The `--index-url` line is what keeps the download small on any platform: it installs the
~200 MB CPU wheel instead of the CUDA build. Then put your token in `.env` (next section).

## Hugging Face token

Only diarization needs it. Accept the terms on **both** pages, then put a read-scoped token
in `.env` as `HF_TOKEN=...`:

- <https://huggingface.co/pyannote/speaker-diarization-3.1>
- <https://huggingface.co/pyannote/segmentation-3.0>

Without a token the run still succeeds, with one speaker label and a warning.

## Run

```powershell
python -m app.cli meeting.m4a -o out\
python -m app.cli meeting.m4a -o out\ --language lt --speakers 3
python -m app.cli meeting.m4a -o out\ --speakers 2 --model base
```

`samples/` is gitignored — recordings used for testing are not in the repo, so pass a path
to your own audio file. The tests need no audio at all.

| Flag | Effect |
|---|---|
| `-o DIR` | output directory (default `APP_DATA_DIR`, `data/`) |
| `--speakers N` | exact speaker count; the fix when auto-detect merges two people |
| `--language` | `auto\|lt\|en` — force the spoken language. Auto-detect reads only the first 30 s and can guess wrong (Lithuanian came back as `ru` 0.60 on a real file) |
| `--model` | `tiny\|base\|small\|medium` (default `small`) |
| `--no-redecode` | don't decode other-language segments again (faster; worse on mixed lt/en) |
| `--json-only` | skip SRT and MD |
| `--keep-wav` | keep the normalised `input.wav` |
| `--quiet` | errors only |

Progress on stderr, one line per ~5 %; the last column is elapsed seconds, so a moving
number means it is alive:

```
[  2%] ingesting     1s
[  8%] asr           4s
[ 30%] asr          38s      <- ticks 8→52 % as segments decode
[ 55%] diarize      72s
[100%] done         96s
```

Expected for 3 min of audio on 8 cores: total ~1.5–2.5 min with `small`.
10 min of audio: 3–6 min.

Exit codes: `0` ok · `2` bad input/codec · `3` model/auth · `4` no speech · `5` internal.

## Web UI

```powershell
pip install fastapi "uvicorn[standard]" python-multipart
python -m app.web
```

Open <http://127.0.0.1:8000>: drop an audio file, pick the main language and the number of
speakers (or leave them on auto), watch the stage progress, then read the transcript with a
colour per speaker and an `lt`/`en` badge per segment. Rename speakers (rewrites the `.srt`
and `.md`), download `.srt` / `.md` / `.json`, or delete the job and its files.

One worker thread processes one job at a time (Whisper already uses every core). Each job is
a directory `data/jobs/<id>/` with an atomically written `meta.json`; the page polls it every
2 s. The uploaded file is deleted once processed, jobs older than 7 days are removed on
start, and a job that was running when the server stopped is marked as interrupted. The
server binds `127.0.0.1` only. `APP_MAX_UPLOAD_MB` (default 200) caps uploads,
`APP_PORT` (default 8000) changes the port.

| Method | Path | |
|---|---|---|
| POST | `/jobs` | multipart `file` (+ `language` auto/lt/en, `speakers` 1–8) → 202 `{"id"}` |
| GET | `/jobs/{id}` | `meta.json`, plus `result` when done |
| POST | `/jobs/{id}/speakers` | `{"SPEAKER_00": "Medas"}` |
| GET | `/jobs/{id}/export.srt\|json\|md` | download |
| DELETE | `/jobs/{id}` | remove the job directory |

## Evaluation

```powershell
python -m eval.eval data\jobs\<id>\result.json eval\labels\demo.json
```

Labels are `eval/labels/<name>.json` (`segments` with `start`, `end`, `speaker`, `lang`, and
optionally `text`) plus `eval/labels/<name>.txt` with the hand-typed reference text. Output:

| Metric | Meaning |
|---|---|
| WER (and WER per language) | word error rate; lowercase, punctuation stripped, diacritics kept. Per-language WER charges each error to the language of the reference word, so it stays right when a lt and an en turn were merged |
| Speaker attribution | share of labelled speech time given to the right speaker, after the best mapping of label speakers to `SPEAKER_xx` |
| LID accuracy | share of labelled segments whose predicted language (time-weighted) is right |
| Code-switch recall | among labelled segments in a different language from the one before, the share where the prediction switched too |

`python -m eval.make_synthetic samples\sintetinis.wav` (needs eSpeak NG) regenerates the
synthetic two-speaker lt/en conversation and its labels in `eval/labels/sintetinis.*`.
Its robotic voice shows the kinds of errors, not real accuracy.

## It degrades instead of failing

| Missing | Result |
|---|---|
| `HF_TOKEN` | transcript with one `SPEAKER_00`, warning `diarization skipped: …` |
| speechbrain | per-segment `lang` falls back to Whisper's file-level language |
| no speech at all | empty `segments`, warning `no speech detected`, exit `4`, files still written |

## Use as a library

```python
from pathlib import Path
from app.config import load_options
from app.pipeline import run

result = run(Path("meeting.m4a"), Path("out"), load_options(), on_stage=print)
```

`on_stage(name, pct)` is the only hook — a future web layer writes it into `meta.json`.

## Tests

```powershell
python -m unittest discover -s tests -t .
```

80 tests. No model weights needed: the heavy imports are lazy, and the pipeline, LID, re-decode
and web tests use fakes. The ingest tests skip unless PyAV is installed, the web tests unless
FastAPI is, and the LID/re-decode tests unless numpy/torch are.
Bugs they cover: overlap assignment, diarization gaps, coalescing, LID smoothing and source
order, `und` resolution per speaker, re-decoding only evidence-backed tags, SRT timestamps,
JSON schema, MP3→16 kHz mono, the no-token path, WER alignment, upload limits, path
traversal, speaker renaming.

## Troubleshooting

| What you see | Cause / fix |
|---|---|
| `py -3.12` → `no suitable Python runtime` | python.org 3.12 not installed: `winget install -e --id Python.Python.3.12`, then open a new terminal |
| `Activate.ps1 cannot be loaded ... execution policy` | `Set-ExecutionPolicy -Scope Process Bypass -Force` in that same window |
| `PyAV not installed` | fake error path only — `pip install -r requirements.txt` |
| `error: Accept the model terms on huggingface.co` | one of the two pyannote gates is not accepted, or the token in `.env` has no Read scope |
| `error: HF_TOKEN missing` (warning, not fatal) | expected: you get a transcript with one speaker. Add the token to `.env` and rerun |
| download hung at ~2.5 GB CUDA wheel | torch was installed *after* requirements: delete `.venv`, repeat the install order |
| `Out of memory — try --model base` | long file: rerun with `--model base`, or `APP_MAX_DURATION_S=600` |
| `exit code 4`, empty segments | no speech detected — check the file actually has audio |
| `lang` all `und` | speechbrain failed to load; the file language is still applied from Whisper |
| output in the wrong alphabet (Russian/Cyrillic for Lithuanian audio) | Whisper guessed the language from the first 30 s — rerun with `--language lt`, or set `APP_LANGUAGE=lt` in `.env` |
| `--speakers N` ignored / one label | diarization was skipped; read the warning above the output |
| `asr` line sits still for minutes | first run is downloading ~460 MB (the HF progress bar is separate); later runs: check `Get-Process python` CPU climbing = working, flat = blocked on disk/AV |
| download stalls mid-way, cache shows 0-byte `.incomplete` files | delete `%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-small` and rerun |
| Ctrl-C mid-run | safe — nothing is written until the `writing` stage, no partial output |

## Known limits

- Measured timings are **not** in this repo yet: `result.json → timings_s` fills the §8 table
  on your machine. Expect 3–6 min for 10 min of audio with `small` on 8 cores.
- One job at a time, one process, no resume. Ctrl-C loses the run.
- 60 min / 3 GB input cap (`APP_MAX_DURATION_S`); diarization memory grows with file length.
- A segment straddling a speaker change gets one speaker (max overlap) — §4.6.
- Audio never leaves the machine, but the first run downloads models. Prove it with
  `HF_HUB_OFFLINE=1`.
- Lithuanian language ID is the weak spot: on synthetic Lithuanian speech VoxLingua107 gave
  P(lt) ≈ 0 and Whisper guessed Latin. Pick the main language (`--language lt`, or in the
  UI) when you know it; the other language is still tagged and re-decoded.
- Re-decoding costs one Whisper pass per other-language segment (~6 s each on 2 cores).
  Use `--no-redecode` on long, heavily mixed files if time matters more than text.

## Repo layout

```
app/config.py    Options + .env        app/merge.py     assign + coalesce
app/ingest.py    PyAV → 16 kHz wav     app/writers.py   json/srt/md
app/asr.py       faster-whisper        app/pipeline.py  orchestration + timings
app/diarize.py   pyannote              app/cli.py       argparse + exit codes
app/lid.py       VoxLingua + smooth    app/errors.py    taxonomy (§7)
app/jobs.py      job dirs + worker     app/web.py       FastAPI routes
app/static/      index.html (the UI)   eval/            eval.py, labels, synthetic test
tests/           unittest suite        TECHNICAL-DESIGN.md  design doc
requirements.txt deps (torch first)    .env.example     config template
```

Ignored on purpose (see `.gitignore`): `.venv/`, `.env` (secrets), `models/` (downloaded
weights), `samples/` (test audio), `out/` and `data/` (generated), `.tmp/` (test scratch).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `HF_TOKEN` | — | Hugging Face token for the gated pyannote models |
| `APP_ASR_MODEL` | `small` | Whisper model size |
| `APP_LANGUAGE` | unset (auto) | force `lt` or `en` for every run |
| `APP_MAX_DURATION_S` | `3600` | reject longer inputs |
| `APP_DATA_DIR` | `data` | default output directory; the web UI keeps jobs in `data/jobs/` |
| `APP_MAX_UPLOAD_MB` | `200` | web UI upload cap |
| `APP_PORT` | `8000` | web UI port (always on 127.0.0.1) |

`.env` is loaded without overriding real environment variables; `.env.example` is the template.
