"""Benchmark VisionLlmOcr on the 6 held-out test images (data/eval/test/) and compare vs PaddleOCR baseline."""

import json
import sys
import time
from pathlib import Path

import cv2
import httpx
import jiwer

sys.path.insert(0, "backend")
sys.path.insert(0, "backend/scripts")

from app.config import settings
from app.domain.value_objects.board_image import BoardImage
from app.infrastructure.ocr.vision_llm_ocr import VisionLlmOcr
from eval_step1 import normalize_eval_text


def main() -> None:
    manifest_path = Path("data/eval/manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_items = [item for item in manifest if item.get("split") == "test"]

    baseline_path = Path("data/eval/results/step1_baseline.json")
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    paddle_by_id = {row["id"]: row for row in baseline_data.get("per_image", [])}

    usage_records: list[dict] = []
    orig_post = httpx.Client.post

    def _recording_post(self, url, *args, **kwargs):
        resp = orig_post(self, url, *args, **kwargs)
        if resp.status_code == 200:
            try:
                body = resp.json()
                usage_records.append(body.get("usageMetadata", {}))
            except Exception:
                usage_records.append({})
        return resp

    httpx.Client.post = _recording_post

    ocr = VisionLlmOcr(
        api_key=settings.GEMINI_API_KEY,
        model=settings.LLM_MODEL,
        timeout_s=float(settings.OCR_TIMEOUT_S),
        max_retries=settings.API_RETRIES,
    )

    results = []
    try:
        for idx, item in enumerate(test_items):
            img_path = Path(item["image_path"])
            gt_path = Path(item["gt_path"])
            gt_text = gt_path.read_text(encoding="utf-8")

            bgr = cv2.imread(str(img_path))
            h, w = bgr.shape[:2]
            jpeg_bytes = img_path.read_bytes()

            board_image = BoardImage(
                jpeg_bytes=jpeg_bytes,
                captured_at=__import__("datetime").datetime.now(),
                width=w,
                height=h,
                change_ratio=1.0,
            )

            before_count = len(usage_records)
            t0 = time.perf_counter()
            res = ocr.read(board_image)
            elapsed = time.perf_counter() - t0
            usage = usage_records[-1] if len(usage_records) > before_count else {}

            pred_norm = normalize_eval_text(res.raw_text)
            gt_norm = normalize_eval_text(gt_text)
            cer = jiwer.cer(gt_norm, pred_norm) if gt_norm else 0.0
            wer = jiwer.wer(gt_norm, pred_norm) if gt_norm else 0.0

            paddle_row = paddle_by_id.get(item["id"], {})

            row = {
                "id": item["id"],
                "gt_verified": item.get("gt_verified", "unknown"),
                "vision_llm_engine": res.engine,
                "vision_llm_cer": round(cer, 4),
                "vision_llm_wer": round(wer, 4),
                "vision_llm_duration_s": round(elapsed, 3),
                "prompt_tokens": int(usage.get("promptTokenCount", 0) or 0),
                "output_tokens": int(usage.get("candidatesTokenCount", 0) or 0),
                "total_tokens": int(usage.get("totalTokenCount", 0) or 0),
                "paddle_cer": paddle_row.get("cer"),
                "paddle_wer": paddle_row.get("wer"),
                "paddle_duration_s": paddle_row.get("t_total"),
                "predicted_text": res.raw_text,
            }
            results.append(row)
            print(
                f"[{idx+1}/{len(test_items)}] {item['id']} | {res.engine} | "
                f"CER={cer*100:.1f}% WER={wer*100:.1f}% | t={elapsed:.2f}s | "
                f"tokens=({row['prompt_tokens']} in, {row['output_tokens']} out)"
            )
            if idx < len(test_items) - 1:
                time.sleep(1.5)
    finally:
        httpx.Client.post = orig_post

    n = len(results)
    summary = {
        "count": n,
        "vision_llm_avg_cer": round(sum(r["vision_llm_cer"] for r in results) / n, 4),
        "vision_llm_avg_wer": round(sum(r["vision_llm_wer"] for r in results) / n, 4),
        "vision_llm_avg_duration_s": round(sum(r["vision_llm_duration_s"] for r in results) / n, 3),
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in results) / n, 1),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in results) / n, 1),
        "paddle_avg_cer": round(sum(r["paddle_cer"] for r in results) / n, 4),
        "paddle_avg_wer": round(sum(r["paddle_wer"] for r in results) / n, 4),
        "paddle_avg_duration_s": round(sum(r["paddle_duration_s"] for r in results) / n, 3),
    }

    out_path = Path("data/eval/results/vision_llm_test.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "per_image": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
