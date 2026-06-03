#!/usr/bin/env python3
"""Run Fun-ASR on the Estonian k6net6lke-benchmark ASR subset.

The script writes benchmark-compatible hypothesis files:

    <output-dir>/<item>.et.asr

and a JSONL metadata log with timing/model details for each decoded file.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

_AUDIO_EXTENSIONS = {".flac", ".wav", ".mp3", ".opus", ".m4a", ".aac"}
_LANGUAGE_ALIASES = {
    "et": "爱沙尼亚语",
    "est": "爱沙尼亚语",
    "eesti": "爱沙尼亚语",
    "estonian": "爱沙尼亚语",
    "爱沙尼亚": "爱沙尼亚语",
    "爱沙尼亚语": "爱沙尼亚语",
}


def _audio_files(data_dir: Path) -> list[Path]:
    return sorted(
        p for p in data_dir.glob("*.et.OS.*") if p.suffix.lower() in _AUDIO_EXTENSIONS
    )


def _item_name(audio_path: Path) -> str:
    suffix = ".et.OS"
    name = audio_path.name
    marker = name.find(suffix)
    if marker == -1:
        raise ValueError(f"Unexpected audio filename: {audio_path}")
    return name[:marker]


def _extract_text(result: object) -> str:
    if isinstance(result, list):
        parts = []
        for item in result:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")).strip())
        return " ".join(part for part in parts if part)
    if isinstance(result, dict):
        return str(result.get("text", "")).strip()
    return str(result).strip()


def _normalize_language(language: str | None) -> str | None:
    if language is None:
        return None
    language = language.strip()
    if not language or language.lower() == "auto":
        return None
    return _LANGUAGE_ALIASES.get(language.lower(), language)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Fun-ASR-MLT-Nano on k6net6lke Estonian audio."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/home/aivo/dev2/k6net6lke-benchmark/data/et"),
        help="Directory containing *.et.OS.<audio> files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/aivo/dev2/k6net6lke-benchmark/outputs/et/asr/"
            "fun-asr-mlt-nano-2512-et-forced"
        ),
        help="Directory where <item>.et.asr files will be written.",
    )
    parser.add_argument(
        "--model",
        default="FunAudioLLM/Fun-ASR-MLT-Nano-2512",
        help="Fun-ASR model id or local model path.",
    )
    parser.add_argument(
        "--language",
        default="et",
        help=(
            "Language hint passed to model.generate(). "
            "Aliases et/Estonian/Eesti are normalized to 爱沙尼亚语."
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override, e.g. cuda:0 or cpu. Defaults to CUDA when available.",
    )
    parser.add_argument(
        "--max-single-segment-ms",
        type=int,
        default=30_000,
        help="VAD max_single_segment_time in milliseconds.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="FunASR generation batch size.",
    )
    parser.add_argument(
        "--itn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Request inverse text normalization from the model.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing hypothesis files.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Decode only the first N files. Useful for smoke tests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    language = _normalize_language(args.language)

    from funasr import AutoModel

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.output_dir / "decode_meta.jsonl"

    files = _audio_files(args.data_dir)
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise SystemExit(f"No Estonian audio files found under {args.data_dir}")

    print(f"Loading {args.model} on {device}", flush=True)
    print(f"Language hint: {args.language!r} -> {language!r}", flush=True)
    load_started = time.time()
    model = AutoModel(
        model=args.model,
        trust_remote_code=True,
        remote_code="./model.py",
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": args.max_single_segment_ms},
        device=device,
        hub="hf",
        disable_update=True,
    )
    load_seconds = time.time() - load_started
    print(f"Loaded model in {load_seconds:.1f}s", flush=True)

    with meta_path.open("a", encoding="utf-8") as meta_f:
        for index, audio_path in enumerate(files, start=1):
            item = _item_name(audio_path)
            out_path = args.output_dir / f"{item}.et.asr"
            if out_path.exists() and not args.overwrite:
                print(f"[{index}/{len(files)}] skip existing {out_path.name}", flush=True)
                continue

            print(f"[{index}/{len(files)}] decoding {audio_path.name}", flush=True)
            started = time.time()
            result = model.generate(
                input=[str(audio_path)],
                cache={},
                batch_size=args.batch_size,
                language=language,
                itn=args.itn,
            )
            decode_seconds = time.time() - started
            text = _extract_text(result)
            out_path.write_text(text.strip() + "\n", encoding="utf-8")

            meta = {
                "item": item,
                "audio": str(audio_path),
                "output": str(out_path),
                "model": args.model,
                "language_arg": args.language,
                "language": language,
                "device": device,
                "itn": args.itn,
                "max_single_segment_ms": args.max_single_segment_ms,
                "decode_seconds": round(decode_seconds, 3),
                "text_chars": len(text),
                "result_count": len(result) if isinstance(result, list) else 1,
            }
            meta_f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            meta_f.flush()
            print(
                f"[{index}/{len(files)}] wrote {out_path.name} "
                f"({len(text)} chars, {decode_seconds:.1f}s)",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
