#!/usr/bin/env python3
"""One-shot speech-to-text CLI for the stt project.

Bypasses the Flask server. Takes any audio/video file, converts to 16kHz mono
wav via ffmpeg, runs transcription through stslib.backends, emits JSON / SRT /
text. Designed for invocation from oh-my-agent skills via subprocess.run().

stdout is reserved for the final result; progress and errors go to stderr.
"""
import argparse
import atexit
import contextlib
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from stslib import cfg, tool, backends


_TEMPFILES: list[str] = []


def _cleanup_tempfiles() -> None:
    for path in list(_TEMPFILES):
        try:
            if path and os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


def _signal_cleanup(signum: int, _frame) -> None:
    _cleanup_tempfiles()
    sys.exit(128 + signum)


atexit.register(_cleanup_tempfiles)
signal.signal(signal.SIGTERM, _signal_cleanup)
signal.signal(signal.SIGINT, _signal_cleanup)


def _emit_error(kind: str, message: str, exit_code: int) -> None:
    print(
        json.dumps(
            {"status": "error", "kind": kind, "message": message},
            ensure_ascii=False,
        ),
        file=sys.stderr,
        flush=True,
    )
    sys.exit(exit_code)


def _convert_to_wav(input_path: str) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, prefix="stt-cli-")
    tmp.close()
    _TEMPFILES.append(tmp.name)
    rs = tool.runffmpeg(["-i", input_path, "-ar", "16000", "-ac", "1", tmp.name])
    if rs != "ok":
        _emit_error("ffmpeg_failed", f"ffmpeg conversion failed: {rs}", exit_code=2)
    return tmp.name


# Same filter as start.py:174 — drops segments that are pure punctuation/whitespace/digits.
_NOISE_RE = re.compile(
    r'^[，。、？‘’“”；：（｛｝【】）:;"\'\s \d`!@#$%^&*()_+=.,?/\\-]*$'
)
_HTML_ENTITY_RE = re.compile(r"&#\d+;")


def _clean_segment_text(text: str) -> Optional[str]:
    text = text.strip().replace("&#39;", "'")
    text = _HTML_ENTITY_RE.sub("", text)
    if not text or _NOISE_RE.match(text) or len(text) <= 1:
        return None
    if cfg.cc is not None:
        text = cfg.cc.convert(text)
    return text


def _transcribe(
    wav_path: str,
    *,
    engine: Optional[str],
    model: str,
    language: Optional[str],
    prompt: Optional[str],
) -> dict:
    sets = cfg.parse_ini()
    # Mirror _api_process: temperature=0 stays deterministic; otherwise default fallback list.
    temperature = 0 if sets.get("temperature") == 0 else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    # Redirect stdout → stderr so any HF/faster-whisper download bars never pollute
    # the CLI's JSON/SRT output stream.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            backend = backends.get_backend(model, engine=engine)
        except (RuntimeError, ValueError, ImportError) as e:
            _emit_error("model_unavailable", str(e), exit_code=1)

        try:
            t0 = time.time()
            iter_segs, total_duration = backend.transcribe(
                wav_path,
                language=language,
                prompt=prompt,
                temperature=temperature,
            )
            segments: list[dict] = []
            for seg in iter_segs:
                cleaned = _clean_segment_text(seg.text)
                if cleaned is None:
                    continue
                segments.append(
                    {"start": float(seg.start), "end": float(seg.end), "text": cleaned}
                )
            elapsed = time.time() - t0
        except Exception as e:  # noqa: BLE001
            _emit_error("transcribe_failed", f"{type(e).__name__}: {e}", exit_code=3)

    return {
        "engine": engine or sets.get("engine"),
        "model": model,
        "duration_seconds": round(total_duration, 2),
        "elapsed_seconds": round(elapsed, 2),
        "segments": segments,
    }


def _ts_srt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_srt(segments: list[dict]) -> str:
    parts = [
        f"{i}\n{_ts_srt(seg['start'])} --> {_ts_srt(seg['end'])}\n{seg['text']}\n"
        for i, seg in enumerate(segments, 1)
    ]
    return "\n".join(parts)


def _format_text(segments: list[dict]) -> str:
    return "\n".join(seg["text"] for seg in segments)


def _format_json(result: dict, language: str) -> str:
    payload = {
        "status": "ok",
        "engine": result["engine"],
        "model": result["model"],
        "language": language,
        "duration_seconds": result["duration_seconds"],
        "elapsed_seconds": result["elapsed_seconds"],
        "segments": result["segments"],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stt-cli",
        description="One-shot speech-to-text. Hand it a media file, get back JSON / SRT / text.",
    )
    parser.add_argument("input_file", help="Path to audio or video file.")
    parser.add_argument(
        "--engine",
        choices=["faster-whisper", "mlx"],
        default=None,
        help="Transcription backend; defaults to set.ini's `engine=`.",
    )
    parser.add_argument(
        "--model",
        default="large-v3-turbo",
        help="Whisper model name (default: large-v3-turbo).",
    )
    parser.add_argument(
        "--language",
        default="auto",
        help="Language code (e.g. zh, en) or 'auto' (default).",
    )
    parser.add_argument(
        "--format",
        choices=["json", "srt", "text"],
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write to file instead of stdout. A small status JSON still goes to stdout.",
    )
    parser.add_argument(
        "--initial-prompt",
        default=None,
        help="Initial prompt for whisper. Empty / unset falls back to set.ini's initial_prompt_zh.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print timing/progress lines to stderr.",
    )
    args = parser.parse_args(argv)

    if not os.path.isfile(args.input_file):
        _emit_error("invalid_input", f"file not found: {args.input_file}", exit_code=2)
    if not shutil.which("ffmpeg"):
        _emit_error(
            "invalid_input",
            "ffmpeg not found on PATH; install with `brew install ffmpeg` (macOS) or your system package manager",
            exit_code=2,
        )

    sets = cfg.parse_ini()
    prompt = args.initial_prompt or sets.get("initial_prompt_zh") or None

    if args.verbose:
        print("[stt-cli] converting input via ffmpeg...", file=sys.stderr, flush=True)
    wav_path = _convert_to_wav(args.input_file)

    try:
        if args.verbose:
            print(
                f"[stt-cli] transcribing (engine={args.engine or sets.get('engine')}, model={args.model})...",
                file=sys.stderr,
                flush=True,
            )
        language = args.language if args.language and args.language != "auto" else None
        result = _transcribe(
            wav_path,
            engine=args.engine,
            model=args.model,
            language=language,
            prompt=prompt,
        )
    finally:
        try:
            os.unlink(wav_path)
            if wav_path in _TEMPFILES:
                _TEMPFILES.remove(wav_path)
        except OSError:
            pass

    if args.format == "srt":
        body = _format_srt(result["segments"])
    elif args.format == "text":
        body = _format_text(result["segments"])
    else:
        body = _format_json(result, args.language)

    if args.output:
        Path(args.output).write_text(body, encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "ok",
                    "output": args.output,
                    "format": args.format,
                    "segments": len(result["segments"]),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    else:
        print(body, flush=True)

    if args.verbose:
        print(
            f"[stt-cli] done: {result['duration_seconds']}s audio in {result['elapsed_seconds']}s",
            file=sys.stderr,
            flush=True,
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        _emit_error("internal", f"{type(e).__name__}: {e}", exit_code=4)
