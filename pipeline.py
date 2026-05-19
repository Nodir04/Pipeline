"""
Automated qualitative interview analysis pipeline — VS Code edition.
YouTube URL → audio → transcription → Q&A extraction → Excel report.
All inference via Groq API (Whisper Large v3 Turbo + Llama 3.3 70B).
"""

import json
import math
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

from groq import Groq
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
OUTPUT_DIR = Path("./output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WHISPER_MODEL = "whisper-large-v3-turbo"
LLM_MODEL     = "llama-3.3-70b-versatile"

CHUNK_MINUTES = 8
OVERLAP_SECONDS = 8
TRANSCRIPT_CHUNK_CHARS = 7000
TRANSCRIPT_OVERLAP_LINES = 5
LLM_MAX_TOKENS = 4000

SLEEP_BETWEEN_WHISPER = 2    # seconds between Whisper API calls
SLEEP_BETWEEN_LLM     = 5    # seconds between LLM API calls

LANG_NAMES = {"uz": "Uzbek (O'zbek)", "ru": "Russian", "en": "English"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_retry_after(error_message: str) -> int | None:
    """Extract the suggested wait time from a Groq 429 error, plus 5s buffer."""
    match = re.search(r"try again in (\d+(?:\.\d+)?)s", str(error_message), re.IGNORECASE)
    if match:
        return int(float(match.group(1))) + 5
    return None


def _normalise_yt_url(url: str) -> str:
    """Convert any YouTube URL variant to https://www.youtube.com/watch?v=ID form."""
    url = url.strip()
    for pattern in [
        r"(?:youtube\.com/live/|youtu\.be/|youtube\.com/shorts/)([\w-]{11})",
        r"(?:v=|/v/)([\w-]{11})",
    ]:
        m = re.search(pattern, url)
        if m:
            return f"https://www.youtube.com/watch?v={m.group(1)}"
    return url


# ---------------------------------------------------------------------------
# Step 1 — Download audio
# ---------------------------------------------------------------------------

def get_yt_audio(url: str, stem: str = "interview") -> tuple[Path, str, int]:
    """
    Download YouTube audio as 16kHz mono FLAC via yt-dlp + ffmpeg.
    Returns (flac_path, video_title, duration_seconds).
    """
    url = _normalise_yt_url(url)
    out_template = str(OUTPUT_DIR / f"{stem}.%(ext)s")

    # Get title and duration first
    info = subprocess.run(
        ["yt-dlp", "--print", "%(title)s|||%(duration)s", "--no-playlist", url],
        capture_output=True, text=True,
    )
    title, duration = stem, 0
    if "|||" in info.stdout:
        parts = info.stdout.strip().split("|||")
        title = parts[0].strip()
        try:
            duration = int(float(parts[1]))
        except (ValueError, IndexError):
            pass

    print(f"Title    : {title}")
    print(f"Duration : {duration // 60}m {duration % 60}s")
    print("Downloading audio...")

    dl = subprocess.run(
        [
            "yt-dlp",
            "--extract-audio",
            "--audio-format", "flac",
            "--postprocessor-args", "ffmpeg:-ar 16000 -ac 1",
            "--audio-quality", "0",
            "--no-playlist",
            "--no-warnings",
            "-o", out_template,
            url,
        ],
        capture_output=True, text=True,
    )
    if dl.returncode != 0:
        raise RuntimeError(f"Download failed:\n{dl.stderr[-600:]}")

    flac_path = OUTPUT_DIR / f"{stem}.flac"
    if not flac_path.exists():
        # yt-dlp may have used a different extension before conversion
        candidates = list(OUTPUT_DIR.glob(f"{stem}.*"))
        if not candidates:
            raise FileNotFoundError("yt-dlp did not produce an output file.")
        flac_path = candidates[0]

    size_mb = flac_path.stat().st_size / 1e6
    print(f"Saved    : {flac_path.name}  ({size_mb:.1f} MB)")
    return flac_path, title, duration


# ---------------------------------------------------------------------------
# Step 2 — Split audio into chunks
# ---------------------------------------------------------------------------

def split_audio(path: Path, chunk_minutes: int = CHUNK_MINUTES) -> tuple[list[Path], list[float]]:
    """
    Split FLAC into chunks with OVERLAP_SECONDS of pre-overlap on each chunk after the first.
    Returns (chunk_paths[], logical_offsets[]).
    logical_offsets[i] = i * chunk_sec — the timestamp this chunk logically starts at.
    The actual file starts overlap_sec earlier so no words are lost at boundaries.
    """
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    total_sec = float(probe.stdout.strip())
    chunk_sec = chunk_minutes * 60
    n_chunks = math.ceil(total_sec / chunk_sec)

    if n_chunks == 1:
        print(f"[split] Single chunk ({total_sec/60:.1f} min), no split needed.")
        return [path], [0.0]

    print(f"[split] {n_chunks} chunks of ~{chunk_minutes} min from {total_sec/60:.1f} min audio")
    chunks: list[Path] = []
    offsets: list[float] = []

    for i in range(n_chunks):
        start = max(0.0, i * chunk_sec - OVERLAP_SECONDS)
        logical_start = float(i * chunk_sec)
        out_path = OUTPUT_DIR / f"{path.stem}_chunk{i:02d}.flac"

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(path),
                "-ss", str(start),
                "-t", str(chunk_sec + OVERLAP_SECONDS),
                "-ar", "16000", "-ac", "1",
                str(out_path),
                "-loglevel", "quiet",
            ],
            capture_output=True, check=True,
        )
        size_mb = out_path.stat().st_size / 1e6
        end_min = min(logical_start + chunk_sec, total_sec) / 60
        print(f"  Chunk {i+1}: {logical_start/60:.1f}m – {end_min:.1f}m  ({size_mb:.1f} MB)")
        chunks.append(out_path)
        offsets.append(logical_start)

    return chunks, offsets


# ---------------------------------------------------------------------------
# Step 3 — Transcribe
# ---------------------------------------------------------------------------

def transcribe_chunk(
    gc: Groq,
    path: Path,
    language: str = "ru",
    retries: int = 4,
):
    """Send one audio chunk to Groq Whisper. Returns response or None."""
    for attempt in range(retries):
        try:
            with open(path, "rb") as f:
                response = gc.audio.transcriptions.create(
                    file=(path.name, f),
                    model=WHISPER_MODEL,
                    language=language,
                    response_format="verbose_json",
                    temperature=0.0,
                    prompt=(
                        "Это качественное интервью о кредитных картах. "
                        "Интервьюер задаёт вопросы, респондент отвечает."
                        if (language or "ru") == "ru" else ""
                    ),
                )
            return response
        except Exception as exc:
            err = str(exc)
            if "413" in err or "too_large" in err.lower():
                size_mb = path.stat().st_size / 1e6
                print(f"  [whisper] File too large ({size_mb:.1f} MB) — reduce chunk_minutes.")
                return None
            if "429" in err or "rate_limit" in err.lower():
                wait = parse_retry_after(err) or (20 * (attempt + 1))
                print(f"  [whisper] Rate limit, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"  [whisper] Error (attempt {attempt+1}): {err[:200]}")
                return None
    return None


def transcribe_all(
    gc: Groq,
    chunks: list[Path],
    offsets: list[float],
    language: str = "ru",
) -> list[dict]:
    """
    Transcribe all chunks and merge into a flat list of absolute-timestamped segments.
    Skips near-silent segments (no_speech_prob > 0.8) and the overlap region on chunks 2+.
    """
    all_segments: list[dict] = []

    for i, (chunk_path, logical_offset) in enumerate(zip(chunks, offsets)):
        size_mb = chunk_path.stat().st_size / 1e6
        print(f"[whisper] Chunk {i+1}/{len(chunks)} ({size_mb:.1f} MB)...", end=" ", flush=True)
        t0 = time.time()

        result = transcribe_chunk(gc, chunk_path, language)
        if result is None:
            print("failed, skipping.")
            continue

        # Groq SDK may return segments as objects or dicts
        raw_segs = getattr(result, "segments", []) or []
        if raw_segs and isinstance(raw_segs[0], dict):
            get = lambda s, k, d=None: s.get(k, d)
        else:
            get = lambda s, k, d=None: getattr(s, k, d)

        added = 0
        for seg in raw_segs:
            if get(seg, "no_speech_prob", 0) > 0.8:
                continue
            text = (get(seg, "text") or "").strip()
            if len(text) < 3:
                continue

            seg_start = get(seg, "start", 0.0)
            seg_end   = get(seg, "end",   0.0)

            # Skip the overlap region for chunks after the first
            if i > 0 and seg_start < OVERLAP_SECONDS:
                continue

            all_segments.append({
                "start": round(logical_offset + seg_start, 2),
                "end":   round(logical_offset + seg_end, 2),
                "text":  text,
            })
            added += 1

        lang_detected = getattr(result, "language", "?")
        print(f"{added} segments | lang: {lang_detected} | {time.time()-t0:.1f}s")

        if i < len(chunks) - 1:
            time.sleep(SLEEP_BETWEEN_WHISPER)

    all_segments.sort(key=lambda s: s["start"])
    print(f"[whisper] Total: {len(all_segments)} segments")
    return all_segments


# ---------------------------------------------------------------------------
# Step 4 — Build plain-text transcript
# ---------------------------------------------------------------------------

def build_transcript(segs: list[dict]) -> str:
    """Format segments as '001. [MM:SS.s] text'"""
    lines = []
    for i, seg in enumerate(segs, 1):
        m, sc = divmod(seg["start"], 60)
        lines.append(f"{i:03d}. [{int(m):02d}:{sc:04.1f}] {seg['text']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 5 — LLM Q&A extraction
# ---------------------------------------------------------------------------

def build_qa_prompt(target_lang_name: str = "English") -> str:
    return f"""You are analysing a Russian-language qualitative research interview about credit cards in Uzbekistan.

Context:
- Deep-dive interview (глубинное интервью) about credit card usage experience.
- The INTERVIEWER is named Zina. She asks questions and guides the conversation.
- The RESPONDENT is the person being interviewed. They answer.
- The transcript may contain mixed Russian/Uzbek, transliterated text, or transcription noise — work around it.
- Cover the ENTIRE interview from start to finish. Do not skip any section.
- A full 45-60 min interview has roughly 15-25 questions total. Do not over-split; merge follow-up questions on the same topic.

Your task for each interviewer question:
1. Identify the question or topic Zina raises
2. Find the respondent's full answer (may span multiple lines)
3. Write key_points: 2-4 bullet points with the core facts only — actual findings, not meta-descriptions.
   BAD: "The respondent mentioned that monitoring is bad"
   GOOD: "• Приложение банка не показывает детализацию расходов\\n• Узнаёт о тратах только из SMS"
4. Translate question and key_points into {target_lang_name}

If a question is unclear, reconstruct it from what the respondent answered.

Return ONLY a JSON array, no markdown fences, no explanation:
[
  {{
    "question_number": 1,
    "question": "the interviewer's question (Russian, reconstructed if needed)",
    "question_translated": "in {target_lang_name}",
    "key_points": "condensed answer in the respondent's language",
    "key_points_translated": "in {target_lang_name}",
    "timestamp_start": "MM:SS",
    "answer_language": "ru/uz/mixed"
  }}
]"""


def chunk_transcript(text: str, max_chars: int = TRANSCRIPT_CHUNK_CHARS) -> list[str]:
    """Split transcript into overlapping chunks, preserving TRANSCRIPT_OVERLAP_LINES at boundaries."""
    if len(text) <= max_chars:
        return [text]
    lines = text.splitlines()
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for line in lines:
        cur.append(line)
        cur_len += len(line)
        if cur_len >= max_chars:
            chunks.append("\n".join(cur))
            cur = cur[-TRANSCRIPT_OVERLAP_LINES:]
            cur_len = sum(len(l) for l in cur)

    if cur:
        chunks.append("\n".join(cur))
    return chunks


def _recover_json(raw: str) -> list[dict]:
    """Parse JSON from LLM response; recover partial output if truncated."""
    raw = raw.strip()
    # Strip markdown fences
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"```\s*$", "", raw, flags=re.MULTILINE)
    raw = raw.strip()

    # Try to find the array directly
    m = re.search(r"(\[.*\])", raw, re.DOTALL)
    if m:
        raw = m.group(1)

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Truncated response — recover up to the last complete object
    last_brace = raw.rfind("}")
    if last_brace == -1:
        return []
    truncated = raw[: last_brace + 1] + "\n]"
    if not truncated.lstrip().startswith("["):
        truncated = "[" + truncated
    try:
        return json.loads(truncated)
    except json.JSONDecodeError:
        return []


def extract_chunk(
    gc: Groq,
    chunk: str,
    n: int,
    total: int,
    prompt: str,
    retries: int = 4,
) -> list[dict]:
    """Send one transcript chunk to Llama and return parsed Q&A list."""
    for attempt in range(retries):
        try:
            resp = gc.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"Chunk {n}/{total}:\n\n{chunk}\n\nJSON only."},
                ],
                temperature=0.1,
                max_tokens=LLM_MAX_TOKENS,
            )
            raw = resp.choices[0].message.content or ""
            result = _recover_json(raw)
            return result if isinstance(result, list) else []
        except Exception as exc:
            err = str(exc)
            if "429" in err or "rate_limit" in err.lower():
                wait = parse_retry_after(err) or (25 * (attempt + 1))
                print(f"  [llm] Rate limit, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"  [llm] Error (attempt {attempt+1}): {err[:120]}")
                return []
    return []


def extract_all_qa(gc: Groq, transcript: str, target_lang_name: str = "English") -> list[dict]:
    """
    Chunk transcript, extract Q&A from each chunk, deduplicate, renumber.
    Returns a flat list of Q&A dicts sorted by timestamp.
    """
    chunks = chunk_transcript(transcript)
    prompt = build_qa_prompt(target_lang_name)
    print(f"[llm] Sending {len(chunks)} chunk(s) to {LLM_MODEL}...")

    all_pairs: list[dict] = []
    seen: set[str] = set()

    for i, chunk in enumerate(chunks, 1):
        print(f"  chunk {i}/{len(chunks)}...", end=" ", flush=True)
        pairs = extract_chunk(gc, chunk, i, len(chunks), prompt)
        added = 0
        for p in pairs:
            key = " ".join((p.get("question") or "").lower().split())
            if key and key not in seen:
                seen.add(key)
                all_pairs.append(p)
                added += 1
        print(f"+{added} (total {len(all_pairs)})")
        if i < len(chunks):
            time.sleep(SLEEP_BETWEEN_LLM)

    # Sort by timestamp and renumber
    def _ts_sec(ts: str) -> float:
        try:
            parts = ts.split(":")
            return int(parts[0]) * 60 + float(parts[1])
        except Exception:
            return 0.0

    all_pairs.sort(key=lambda p: _ts_sec(p.get("timestamp_start", "0:00")))
    for idx, p in enumerate(all_pairs, 1):
        p["question_number"] = idx

    print(f"[llm] Done. {len(all_pairs)} Q&A pairs extracted.")
    return all_pairs


# ---------------------------------------------------------------------------
# Step 6 — Build Excel output
# ---------------------------------------------------------------------------

def _thin_border() -> Border:
    side = Side(style="thin", color="C9D9E8")
    return Border(left=side, right=side, top=side, bottom=side)


def _h_style(cell, fill_color: str = "1F5C99") -> None:
    cell.font = Font(name="Arial", bold=True, color="FFFFFF", size=10)
    cell.fill = PatternFill("solid", fgColor=fill_color)
    cell.border = _thin_border()


def _d_style(cell, fill_color: str = "FFFFFF", italic: bool = False, size: int = 10) -> None:
    cell.font = Font(name="Arial", size=size, italic=italic,
                     color="666666" if italic else "000000")
    cell.fill = PatternFill("solid", fgColor=fill_color)
    cell.border = _thin_border()


def make_excel(
    qa_pairs: list[dict],
    title: str,
    lang_code: str,
    out_path: Path,
) -> None:
    if not qa_pairs:
        print("[excel] No data to export.")
        return

    lang_label = LANG_NAMES.get(lang_code, lang_code)
    wb = Workbook()
    _make_summary_sheet(wb.active, qa_pairs, title, lang_code, lang_label)
    _make_detail_sheet(wb.create_sheet("Full detail"), qa_pairs, lang_label)
    wb.save(out_path)
    print(f"[excel] Saved: {out_path}")
    print(f"  Sheet 1 — Summary : {len(qa_pairs)} questions as columns")
    print(f"  Sheet 2 — Full detail : original + translated side by side")


def _make_summary_sheet(ws, qa_pairs: list[dict], title: str, lang_code: str, lang_label: str) -> None:
    ws.title = "Summary"
    n = len(qa_pairs)
    last_col = get_column_letter(4 + n)
    center   = Alignment(wrap_text=True, horizontal="center", vertical="center")
    wrap_top = Alignment(wrap_text=True, vertical="top")

    # Row 1 — title banner
    ws.merge_cells(f"A1:{last_col}1")
    ws["A1"] = title
    ws["A1"].font = Font(name="Arial", bold=True, size=14, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="1F3864")
    ws["A1"].alignment = center
    ws.row_dimensions[1].height = 36

    # Row 2 — subtitle
    ws.merge_cells(f"A2:{last_col}2")
    ws["A2"] = f"{lang_label} output  |  {n} questions  |  {datetime.now().strftime('%d %b %Y')}"
    ws["A2"].font = Font(name="Arial", size=9, color="AAAAAA")
    ws["A2"].fill = PatternFill("solid", fgColor="1F3864")
    ws["A2"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[2].height = 16

    # Row 3 — column headers
    for ci, h in enumerate(["#", "Interview", "Timestamp", "Language"], 1):
        c = ws.cell(row=3, column=ci, value=h)
        _h_style(c)
        c.alignment = center

    for qi, pair in enumerate(qa_pairs):
        q_text = pair.get("question_translated") or pair.get("question", "")
        c = ws.cell(row=3, column=5 + qi, value=f"Q{pair['question_number']}.  {q_text}")
        _h_style(c)
        c.alignment = wrap_top
    ws.row_dimensions[3].height = 55

    # Row 4 — translated key_points (main answer row)
    meta = [1, title, qa_pairs[0].get("timestamp_start", ""), (qa_pairs[0].get("answer_language") or "").upper()]
    for ci, val in enumerate(meta, 1):
        c = ws.cell(row=4, column=ci, value=val)
        c.font = Font(name="Arial", bold=True, size=10)
        c.fill = PatternFill("solid", fgColor="D6E4F0")
        c.border = _thin_border()
        c.alignment = center if ci != 2 else wrap_top

    for qi, pair in enumerate(qa_pairs):
        c = ws.cell(row=4, column=5 + qi, value=pair.get("key_points_translated") or pair.get("key_points", ""))
        _d_style(c, "FFFFFF")
        c.alignment = wrap_top
    ws.row_dimensions[4].height = 90

    # Row 5 — original-language key_points (reference)
    ws.merge_cells("A5:D5")
    ws["A5"] = "Original language (reference)"
    ws["A5"].font = Font(name="Arial", size=9, color="666666", italic=True)
    ws["A5"].fill = PatternFill("solid", fgColor="F2F2F2")
    ws["A5"].alignment = center
    ws["A5"].border = _thin_border()

    for qi, pair in enumerate(qa_pairs):
        c = ws.cell(row=5, column=5 + qi, value=pair.get("key_points", ""))
        _d_style(c, "F2F2F2", italic=True, size=9)
        c.alignment = wrap_top
    ws.row_dimensions[5].height = 70

    # Column widths
    ws.column_dimensions["A"].width = 5
    ws.column_dimensions["B"].width = 28
    ws.column_dimensions["C"].width = 12
    ws.column_dimensions["D"].width = 12
    for qi in range(n):
        ws.column_dimensions[get_column_letter(5 + qi)].width = 38

    ws.freeze_panes = "E4"


def _make_detail_sheet(ws, qa_pairs: list[dict], lang_label: str) -> None:
    ws.title = "Full detail"
    center   = Alignment(wrap_text=True, horizontal="center", vertical="center")
    wrap_top = Alignment(wrap_text=True, vertical="top")

    headers = [
        "Q#", "Timestamp", "Lang",
        "Question (original)",
        f"Question ({lang_label})",
        "Key points (original)",
        f"Key points ({lang_label})",
        "Full answer (original)",
    ]
    widths = [5, 10, 7, 32, 32, 32, 32, 45]

    for ci, h in enumerate(headers, 1):
        c = ws.cell(row=1, column=ci, value=h)
        _h_style(c)
        c.alignment = center
    ws.row_dimensions[1].height = 36

    for ri, pair in enumerate(qa_pairs, 2):
        fill_color = "EBF3FB" if ri % 2 == 0 else "FFFFFF"
        row_vals = [
            pair.get("question_number", ri - 1),
            pair.get("timestamp_start", ""),
            (pair.get("answer_language") or "").upper(),
            pair.get("question", ""),
            pair.get("question_translated", ""),
            pair.get("key_points", ""),
            pair.get("key_points_translated", ""),
            pair.get("full_answer", ""),
        ]
        for ci, val in enumerate(row_vals, 1):
            c = ws.cell(row=ri, column=ci, value=val)
            _d_style(c, fill_color)
            c.alignment = center if ci <= 3 else wrap_top
        ws.row_dimensions[ri].height = 75

    for ci, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(ci)].width = w
    ws.freeze_panes = "A2"


# ---------------------------------------------------------------------------
# Batch mode — multiple interviews → one combined Excel file
# ---------------------------------------------------------------------------

def run_batch(
    gc: Groq,
    links: list[tuple[str, str]],
    audio_language: str = "ru",
    target_lang_name: str = "English",
) -> list[tuple[str, str, str, list[dict]]]:
    """
    Process multiple (label, url) pairs.
    Returns [(label, title, url, qa_pairs), ...].
    """
    results = []
    for idx, (label, url) in enumerate(links, 1):
        print(f"\n[{idx}/{len(links)}] {label}")
        print(f"URL: {url}")
        print("-" * 50)
        try:
            stem = f"audio_{idx:02d}"
            audio_path, title, _ = get_yt_audio(url, stem)
            chunks, offsets = split_audio(audio_path)
            segments = transcribe_all(gc, chunks, offsets, audio_language)
            transcript = build_transcript(segments)
            (OUTPUT_DIR / f"transcript_{idx:02d}.txt").write_text(
                f"{label}\n{url}\n{'='*60}\n{transcript}", encoding="utf-8"
            )
            qa_pairs = extract_all_qa(gc, transcript, target_lang_name)
            results.append((label, title, url, qa_pairs))
            print(f"Done: {len(qa_pairs)} pairs")
        except Exception as exc:
            print(f"Failed: {exc}")
            results.append((label, label, url, []))
        if idx < len(links):
            print("Pausing 10s between interviews...")
            time.sleep(10)
    return results


def make_batch_excel(
    results: list[tuple[str, str, str, list[dict]]],
    lang_code: str,
    out_path: Path,
) -> None:
    """Build a single Excel file with all interviews as rows and all questions as columns."""
    # Collect all unique questions in order of first appearance
    all_q: list[dict] = []
    seen_q: set[str] = set()
    for _, _, _, pairs in results:
        for p in pairs:
            key = " ".join((p.get("question") or "").lower().split())
            if key not in seen_q:
                seen_q.add(key)
                all_q.append(p)

    if not all_q:
        print("[batch] No questions found.")
        return

    lang_label = LANG_NAMES.get(lang_code, lang_code)
    wb = Workbook()
    ws = wb.active
    ws.title = "Batch"
    center   = Alignment(wrap_text=True, horizontal="center", vertical="center")
    wrap_top = Alignment(wrap_text=True, vertical="top")

    # Build question → column index map
    q_col: dict[str, int] = {}
    for ci, h in enumerate(["#", "Respondent", "YouTube link"], 1):
        c = ws.cell(row=1, column=ci, value=h)
        _h_style(c)
        c.alignment = center

    for qi, q in enumerate(all_q):
        ci = 4 + qi
        key = " ".join((q.get("question") or "").lower().split())
        q_col[key] = ci
        label = q.get("question_translated") or q.get("question", "")
        c = ws.cell(row=1, column=ci, value=f"Q{qi+1}. {label}")
        _h_style(c)
        c.alignment = wrap_top
        ws.column_dimensions[get_column_letter(ci)].width = 38

    ws.row_dimensions[1].height = 55
    ws.column_dimensions["A"].width = 5
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 45

    for ri, (label, title, url, pairs) in enumerate(results, 2):
        fill_color = "EBF3FB" if ri % 2 == 0 else "FFFFFF"

        for ci, val in enumerate([ri - 1, label], 1):
            c = ws.cell(row=ri, column=ci, value=val)
            _d_style(c, fill_color)
            c.alignment = center if ci == 1 else wrap_top

        url_c = ws.cell(row=ri, column=3, value=url)
        url_c.hyperlink = url
        url_c.font = Font(name="Arial", size=10, color="0563C1", underline="single")
        url_c.fill = PatternFill("solid", fgColor=fill_color)
        url_c.alignment = wrap_top
        url_c.border = _thin_border()

        for p in pairs:
            key = " ".join((p.get("question") or "").lower().split())
            if key in q_col:
                c = ws.cell(row=ri, column=q_col[key],
                            value=p.get("key_points_translated") or p.get("key_points", ""))
                _d_style(c, fill_color)
                c.alignment = wrap_top

        ws.row_dimensions[ri].height = 80

    ws.freeze_panes = "D2"
    wb.save(out_path)
    print(f"[batch] Saved: {out_path}  ({len(results)} interviews, {len(all_q)} questions)")


# ---------------------------------------------------------------------------
# Preview helper
# ---------------------------------------------------------------------------

def preview_qa(qa_pairs: list[dict], title: str, target_lang_name: str) -> None:
    if not qa_pairs:
        print("Nothing extracted. Check output/raw_transcript.txt for transcription quality.")
        return
    print(f"{len(qa_pairs)} pairs | {title}")
    print(f"Output language: {target_lang_name}")
    print("=" * 70)
    for p in qa_pairs:
        print(f"\nQ{p['question_number']} [{p.get('timestamp_start', '?')}]")
        print(f"  Question   : {(p.get('question_translated') or p.get('question', ''))[:120]}")
        print(f"  Key points : {(p.get('key_points_translated') or p.get('key_points', ''))[:200]}")
        print("-" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not GROQ_API_KEY:
        raise EnvironmentError("Set the GROQ_API_KEY environment variable before running.")

    gc = Groq(api_key=GROQ_API_KEY)

    url          = input("YouTube URL: ").strip()
    lang_code    = input("Audio language code (default: ru): ").strip() or "ru"
    target_lang  = input("Output language (default: English): ").strip() or "English"

    print("\n=== Step 1: Download audio ===")
    flac_path, title, duration = get_yt_audio(url)

    print("\n=== Step 2: Split audio ===")
    chunks, offsets = split_audio(flac_path)

    print("\n=== Step 3: Transcribe ===")
    segments = transcribe_all(gc, chunks, offsets, language=lang_code)
    print(f"\nFirst segments:")
    for s in segments[:4]:
        m, sc = divmod(s["start"], 60)
        print(f"  [{int(m):02d}:{sc:04.1f}] {s['text']}")

    print("\n=== Step 4: Build transcript ===")
    transcript = build_transcript(segments)
    transcript_path = OUTPUT_DIR / "raw_transcript.txt"
    transcript_path.write_text(f"{title}\n{'='*60}\n{transcript}", encoding="utf-8")
    print(f"Saved: {transcript_path}  (~{len(transcript.split())} words)")

    print("\n=== Step 5: Extract Q&A ===")
    qa_pairs = extract_all_qa(gc, transcript, target_lang_name=target_lang)

    print("\n=== Preview ===")
    preview_qa(qa_pairs, title, target_lang)

    print("\n=== Step 6: Build Excel ===")
    out_path = OUTPUT_DIR / "interview_analysis.xlsx"
    make_excel(qa_pairs, title, lang_code, out_path)

    print(f"\nDone. Output: {out_path}")


if __name__ == "__main__":
    main()