import sys
sys.path.insert(0, "backend")

from datetime import datetime
from pathlib import Path
from rapidfuzz import fuzz

from app.domain.value_objects.board_image import BoardImage
from app.infrastructure.ocr.paddle_ocr import PaddleOcrEngine

TARGETS = {
    "notebook": (
        Path("data/benchmark/notebook_capture.jpg"),
        Path("data/benchmark/ref_gemini_notebook.txt"),
    ),
    "td06": (
        Path("dataset/WhatsApp Image 2026-11-25 at 20.25.00.jpeg"),
        Path("data/benchmark/ref_gemini_td06.txt"),
    ),
    "sample0": (
        Path("dataset/WhatsApp Image 2026-11-25 at 20.24.11.jpeg"),
        Path("data/benchmark/ref_gemini_sample0.txt"),
    ),
    "sample1": (
        Path("dataset/WhatsApp Image 2026-11-25 at 20.24.17.jpeg"),
        Path("data/benchmark/ref_gemini_sample1.txt"),
    ),
}


def run_comparison(engine: PaddleOcrEngine, name: str, image_path: Path, ref_path: Path) -> dict:
    print(f"\n=======================================================", flush=True)
    print(f" TARGET: {name} | {image_path.name} vs {ref_path.name}", flush=True)
    print(f"=======================================================", flush=True)

    jpeg_bytes = image_path.read_bytes()
    ref_text = ref_path.read_text(encoding="utf-8").strip()

    board_img = BoardImage(
        jpeg_bytes=jpeg_bytes,
        width=1600,
        height=1200,
        captured_at=datetime.now(),
    )

    result = engine.read(board_img)

    print(f"\n--- LOCAL PADDLEOCR FULL DOCUMENT ({len(result.lines)} lines, {result.duration_s:.2f}s) ---", flush=True)
    print(result.raw_text, flush=True)

    print(f"\n--- LINE TYPES ---", flush=True)
    for idx, line in enumerate(result.lines):
        print(f"[{idx+1:02d}] ({line.kind.value:9s} | {line.confidence.value:6s}) {line.text}", flush=True)

    print(f"\n--- GEMINI REFERENCE ---", flush=True)
    print(ref_text, flush=True)

    local_full = result.raw_text
    sim_ratio = fuzz.ratio(local_full, ref_text)
    sim_token = fuzz.token_sort_ratio(local_full, ref_text)
    sim_partial = fuzz.partial_ratio(local_full, ref_text)
    ref_lines = [l.strip() for l in ref_text.splitlines() if l.strip()]

    print(f"\n--- COMPARATIVE METRICS ({name}) ---", flush=True)
    print(f"Levenshtein Similarity : {sim_ratio:.1f}%", flush=True)
    print(f"Token Sort Similarity  : {sim_token:.1f}%", flush=True)
    print(f"Partial Similarity     : {sim_partial:.1f}%", flush=True)
    print(f"Lines Extracted / Ref  : {len(result.lines)} / {len(ref_lines)}", flush=True)
    print(f"Duration               : {result.duration_s:.2f}s", flush=True)

    return {
        "name": name,
        "levenshtein": sim_ratio,
        "token_sort": sim_token,
        "partial": sim_partial,
        "lines": len(result.lines),
        "ref_lines": len(ref_lines),
        "duration_s": result.duration_s,
    }


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "notebook"
    engine = PaddleOcrEngine()

    if arg == "--all":
        selected = list(TARGETS.keys())
    elif arg in TARGETS:
        selected = [arg]
    elif arg == "0":
        selected = ["sample0"]
    elif arg == "1":
        selected = ["sample1"]
    else:
        print(f"Unknown target '{arg}'. Choose from: {', '.join(TARGETS.keys())}, --all")
        sys.exit(1)

    summaries = []
    for key in selected:
        img, ref = TARGETS[key]
        summaries.append(run_comparison(engine, key, img, ref))

    if len(summaries) > 1:
        print("\n=======================================================", flush=True)
        print(" SUMMARY ACROSS ALL BENCHMARK TARGETS", flush=True)
        print("=======================================================", flush=True)
        for s in summaries:
            print(
                f"{s['name']:10s} | Lev={s['levenshtein']:5.1f}% | Tok={s['token_sort']:5.1f}% | "
                f"Part={s['partial']:5.1f}% | Lines={s['lines']:2d}/{s['ref_lines']:2d} | {s['duration_s']:5.2f}s",
                flush=True,
            )
