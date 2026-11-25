"""Step 1 Baseline Measurement & Decoupled Detection/Recognition Diagnostic.

Runs the CURRENT UNMODIFIED PaddleOcrEngine on data/eval/ (dev + test splits),
measures normalized CER, WER, word recall, line coverage recall, box drop stats,
exact per-stage CPU timings, and saves color-coded debug overlays for every image.
"""

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "False"

sys.path.insert(0, "backend")

import cv2
import jiwer
import numpy as np
from rapidfuzz import fuzz

from app.domain.value_objects.board_image import BoardImage
from app.infrastructure.ocr.paddle_ocr import PaddleOcrEngine


def normalize_eval_text(text: str) -> str:
    """Normalize text fairly for CER/WER: case, whitespace, equivalent math symbols, accents kept."""
    s = unicodedata.normalize("NFKC", text)
    s = s.lower()
    # Normalize common equivalent symbols
    replacements = {
        "×": "x",
        "−": "-",
        "–": "-",
        "—": "-",
        "≈": "=",
        "’": "'",
        "‘": "'",
        "→": "->",
        "⇒": "->",
        "÷": "/",
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    # Normalize decimal commas (e.g. 7,87 -> 7.87)
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    # Remove punctuation noise while preserving letters (incl. French accents), digits, + - = / < >
    s = re.sub(r"[^\w\sÀ-ÖØ-öø-ÿ+\-=<>/]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class _TimedStage:
    """Transparent callable wrapper measuring exact wall-time spent inside a PaddleX stage."""

    def __init__(self, inner, timings: dict, key: str):
        self._inner = inner
        self._timings = timings
        self._key = key

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(self, *args, **kwargs):
        t0 = time.perf_counter()
        res = self._inner(*args, **kwargs)
        if hasattr(res, "__next__"):
            def _gen():
                t_start = t0
                for item in res:
                    self._timings[self._key] += time.perf_counter() - t_start
                    yield item
                    t_start = time.perf_counter()
            return _gen()
        self._timings[self._key] += time.perf_counter() - t0
        return res


def _unwrap_internal_pipeline(engine: PaddleOcrEngine):
    """Unwrap PaddleX parallel/wrapper object to the real OCRPipeline instance."""
    engine._ensure_initialized()
    pipe = getattr(engine._ocr, "paddlex_pipeline", None)
    if pipe is not None and hasattr(pipe, "_pipeline") and pipe._pipeline is not None:
        return pipe._pipeline
    return pipe


def install_stage_timers(engine: PaddleOcrEngine, timings: dict) -> None:
    """Attach transparent stage timers to the initialized PaddleX pipeline."""
    pipe = _unwrap_internal_pipeline(engine)
    if pipe is None:
        return

    if hasattr(pipe, "doc_preprocessor_pipeline") and pipe.doc_preprocessor_pipeline is not None:
        if not isinstance(pipe.doc_preprocessor_pipeline, _TimedStage):
            pipe.doc_preprocessor_pipeline = _TimedStage(pipe.doc_preprocessor_pipeline, timings, "doc_ori")
    if hasattr(pipe, "text_det_model") and pipe.text_det_model is not None:
        if not isinstance(pipe.text_det_model, _TimedStage):
            pipe.text_det_model = _TimedStage(pipe.text_det_model, timings, "detect")
    if hasattr(pipe, "textline_orientation_model") and pipe.textline_orientation_model is not None:
        if not isinstance(pipe.textline_orientation_model, _TimedStage):
            pipe.textline_orientation_model = _TimedStage(pipe.textline_orientation_model, timings, "textline_ori")
    if hasattr(pipe, "text_rec_model") and pipe.text_rec_model is not None:
        if not isinstance(pipe.text_rec_model, _TimedStage):
            pipe.text_rec_model = _TimedStage(pipe.text_rec_model, timings, "recognize")


def draw_debug_overlay(
    oriented_img: np.ndarray,
    raw_items: list[tuple],
    conf_thresh: float,
    engine: PaddleOcrEngine,
    out_path: Path,
) -> dict:
    """Draw every raw polygon color-coded by status and return box drop counts."""
    vis = oriented_img.copy()
    h, w = vis.shape[:2]

    kept = 0
    dropped_low_conf = 0
    dropped_osd = 0
    confs = []

    for idx, (box, text, score) in enumerate(raw_items):
        sc = float(score)
        confs.append(sc)
        clean_t = engine._clean_ocr_text(str(text))

        pts = np.array(box, dtype=np.int32)
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        min_x, max_x = int(min(xs)), int(max(xs))
        min_y, max_y = int(min(ys)), int(max(ys))
        bw, bh = max(max_x - min_x, 1), max(max_y - min_y, 1)

        if sc < conf_thresh or not clean_t:
            dropped_low_conf += 1
            color = (0, 0, 220)  # Red: low confidence / empty
            tag = "LOW"
        elif engine._is_camera_osd_or_noise(clean_t, (min_x, min_y, bw, bh), w, h):
            dropped_osd += 1
            color = (180, 0, 180)  # Purple: OSD/noise filtered
            tag = "NOISE"
        else:
            kept += 1
            color = (0, 170, 0) if sc >= 0.80 else (0, 140, 255)  # Green >=0.80, Orange 0.50-0.79
            tag = "OK"

        if len(pts) >= 4:
            cv2.polylines(vis, [pts.reshape((-1, 1, 2))], True, color, 2)
        else:
            cv2.rectangle(vis, (min_x, min_y), (max_x, max_y), color, 2)

        label = f"#{idx+1} ({sc:.2f} {tag}) {str(text).strip()[:28]}"
        ty = max(min_y - 5, 16)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(vis, (min_x, max(ty - th - 4, 0)), (min(min_x + tw + 6, w), ty + 3), color, -1)
        cv2.putText(
            vis,
            label,
            (min_x + 3, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)

    return {
        "raw_boxes_total": len(raw_items),
        "kept_boxes": kept,
        "dropped_low_conf": dropped_low_conf,
        "dropped_osd_noise": dropped_osd,
        "mean_box_conf": round(float(np.mean(confs)) if confs else 0.0, 4),
    }


def compute_recall_metrics(gt_text: str, raw_items: list[tuple]) -> dict:
    """Compute fuzzy word recall and line coverage recall using ALL raw detected boxes."""
    gt_lines = [l.strip() for l in gt_text.splitlines() if l.strip()]
    gt_norm = normalize_eval_text(gt_text)
    gt_words = [w for w in gt_norm.split() if len(w) >= 2]

    raw_texts_norm = [normalize_eval_text(str(t)) for _, t, _ in raw_items if str(t).strip()]
    raw_words = []
    for rt in raw_texts_norm:
        raw_words.extend(w for w in rt.split() if len(w) >= 2)

    matched_words = 0
    for gw in gt_words:
        if any(fuzz.ratio(gw, rw) >= 70.0 for rw in raw_words):
            matched_words += 1
    word_recall = (matched_words / len(gt_words)) if gt_words else 1.0

    covered_lines = 0
    for gl in gt_lines:
        gl_n = normalize_eval_text(gl)
        if not gl_n:
            continue
        # Line is considered detected if at least one raw box covers >=55% fuzzy partial match
        # or matches a significant token >=4 chars
        gl_tokens = [t for t in gl_n.split() if len(t) >= 3]
        best_part = max((fuzz.partial_ratio(rt, gl_n) for rt in raw_texts_norm if len(rt) >= 2), default=0.0)
        token_hit = any(
            fuzz.ratio(gt_tok, rw) >= 75.0
            for gt_tok in gl_tokens
            for rw in raw_words
        )
        if best_part >= 55.0 or (gl_tokens and token_hit):
            covered_lines += 1

    non_empty_gt = [l for l in gt_lines if normalize_eval_text(l)]
    line_recall = (covered_lines / len(non_empty_gt)) if non_empty_gt else 1.0

    return {
        "ref_lines": len(non_empty_gt),
        "ref_words": len(gt_words),
        "word_recall_fuzzy": round(word_recall, 4),
        "line_coverage_recall": round(line_recall, 4),
    }


def evaluate_single_image(engine: PaddleOcrEngine, item: dict, timings: dict, overlay_dir: Path) -> dict:
    """Run baseline OCR on one image with full per-stage timing and overlay generation."""
    img_path = Path(item["image_path"])
    gt_path = Path(item["gt_path"])
    gt_text = gt_path.read_text(encoding="utf-8").strip()
    jpeg_bytes = img_path.read_bytes()

    for k in timings:
        timings[k] = 0.0

    t_start = time.perf_counter()

    t0 = time.perf_counter()
    nparr = np.frombuffer(jpeg_bytes, np.uint8)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    processed_img = engine._preprocess_image(bgr)
    t_preprocess = time.perf_counter() - t0

    raw_results = engine._ocr.predict(processed_img)

    t_asm0 = time.perf_counter()
    oriented_img = engine._extract_oriented_image(raw_results, bgr)
    h, w = oriented_img.shape[:2]
    domain_lines, raw_text = engine._process_detections_with_layout(
        raw_results, image_width=w, image_height=h
    )
    t_assembly = time.perf_counter() - t_asm0
    t_total = time.perf_counter() - t_start

    raw_items = engine._flatten_raw_results(raw_results)
    overlay_path = overlay_dir / f"{item['id']}_overlay.jpg"
    box_stats = draw_debug_overlay(oriented_img, raw_items, engine._confidence_threshold, engine, overlay_path)

    # Also compute unfiltered raw text (all boxes sorted top-to-bottom without conf drop)
    raw_sorted = []
    for box, text, _score in raw_items:
        t_clean = engine._clean_ocr_text(str(text))
        if t_clean:
            ys = [float(p[1]) for p in box]
            xs = [float(p[0]) for p in box]
            raw_sorted.append((min(ys), min(xs), t_clean))
    raw_sorted.sort()
    unfiltered_text = "\n".join(x[2] for x in raw_sorted)

    gt_norm = normalize_eval_text(gt_text)
    pred_norm = normalize_eval_text(raw_text)
    unfilt_norm = normalize_eval_text(unfiltered_text)

    cer_val = jiwer.cer(gt_norm, pred_norm) if gt_norm else 0.0
    wer_val = jiwer.wer(gt_norm, pred_norm) if gt_norm else 0.0
    cer_unfilt = jiwer.cer(gt_norm, unfilt_norm) if gt_norm else 0.0
    wer_unfilt = jiwer.wer(gt_norm, unfilt_norm) if gt_norm else 0.0

    recall_stats = compute_recall_metrics(gt_text, raw_items)
    doc_angle = None
    if isinstance(raw_results, list | tuple) and raw_results:
        dp = raw_results[0].get("doc_preprocessor_res", {})
        if isinstance(dp, dict) or hasattr(dp, "get"):
            doc_angle = dp.get("angle")

    return {
        "id": item["id"],
        "split": item["split"],
        "category": item["category"],
        "image_shape": f"{bgr.shape[1]}x{bgr.shape[0]}",
        "doc_ori_angle": int(doc_angle) if doc_angle is not None else None,
        "cer": round(cer_val, 4),
        "wer": round(wer_val, 4),
        "cer_unfiltered": round(cer_unfilt, 4),
        "wer_unfiltered": round(wer_unfilt, 4),
        "clustered_lines": len(domain_lines),
        **recall_stats,
        **box_stats,
        "t_preprocess": round(t_preprocess, 3),
        "t_doc_ori": round(timings["doc_ori"], 3),
        "t_detect": round(timings["detect"], 3),
        "t_textline_ori": round(timings["textline_ori"], 3),
        "t_recognize": round(timings["recognize"], 3),
        "t_assembly": round(t_assembly, 3),
        "t_total": round(t_total, 3),
        "overlay_path": str(overlay_path).replace("\\", "/"),
        "predicted_text": raw_text,
    }


def extract_ink_band_crops(oriented_img: np.ndarray, crop_dir: Path) -> list[tuple[int, np.ndarray, Path]]:
    """Segment horizontal ink bands (for oracle-crop test when detector misses lines)."""
    gray = cv2.cvtColor(oriented_img, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold / background division just for finding horizontal text row coordinates
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    diff = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0, 255)
    binary = (diff > 18).astype(np.uint8)
    # Remove tiny noise speckles
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    row_sum = np.sum(dilated, axis=1)
    h, w = oriented_img.shape[:2]

    bands = []
    in_band = False
    y0 = 0
    for y in range(h):
        if row_sum[y] > max(12, w * 0.015) and not in_band:
            in_band = True
            y0 = y
        elif (row_sum[y] <= max(12, w * 0.015) or y == h - 1) and in_band:
            in_band = False
            y1 = y
            if y1 - y0 >= 14:
                # Tight horizontal bounds using col_sum inside band
                band_cols = np.sum(dilated[y0:y1, :], axis=0)
                nz = np.where(band_cols > 0)[0]
                if len(nz) > 0:
                    x0 = max(int(nz[0]) - 10, 0)
                    x1 = min(int(nz[-1]) + 10, w)
                    py0 = max(y0 - 6, 0)
                    py1 = min(y1 + 6, h)
                    crop = oriented_img[py0:py1, x0:x1]
                    bands.append((py0, x0, py1, x1, crop))

    crop_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for idx, (py0, x0, py1, x1, crop) in enumerate(bands):
        p = crop_dir / f"band_{idx+1:02d}.jpg"
        cv2.imwrite(str(p), crop)
        saved.append((idx, crop, p))
    return saved


def run_oracle_crops_diagnostic(engine: PaddleOcrEngine, manifest: list[dict]) -> list[dict]:
    """Step 1.4: Test PP-OCRv6 recognizer directly on clean polygon-warped line crops on 4 DEV images."""
    target_ids = {"01_notebook_dpi", "02_wb_rnn_prose", "04_wb_td06_zscore", "06_wb_pooling"}
    pipe = _unwrap_internal_pipeline(engine)
    rec_model = pipe.text_rec_model
    if isinstance(rec_model, _TimedStage):
        rec_model = rec_model._inner
    tline_model = pipe.textline_orientation_model
    if isinstance(tline_model, _TimedStage):
        tline_model = tline_model._inner

    results = []
    for item in manifest:
        if item["id"] not in target_ids:
            continue

        img_path = Path(item["image_path"])
        gt_text = Path(item["gt_path"]).read_text(encoding="utf-8").strip()
        bgr = cv2.imread(str(img_path))
        processed = engine._preprocess_image(bgr)
        raw_res = engine._ocr.predict(processed)
        oriented = engine._extract_oriented_image(raw_res, bgr)

        raw_items = engine._flatten_raw_results(raw_res)
        polys = [np.array(box, dtype=np.float32) for box, _t, _s in raw_items]
        warped_crops = list(pipe._crop_by_polys(oriented, polys)) if polys else []

        crops_meta = []
        crop_dir = Path("data/eval/crops") / item["id"]
        crop_dir.mkdir(parents=True, exist_ok=True)
        for old_f in crop_dir.glob("*.jpg"):
            old_f.unlink()

        for idx, ((box, _t, _s), crop) in enumerate(zip(raw_items, warped_crops, strict=False)):
            if crop.size == 0 or crop.shape[0] <= 0 or crop.shape[1] <= 0:
                continue
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            crops_meta.append((min(ys), min(xs), idx, crop))

        crops_meta.sort(key=lambda c: (c[0], c[1]))
        crop_imgs = [c[3] for c in crops_meta]

        # Apply textline orientation exactly as OCRPipeline does before recognition
        if tline_model is not None and crop_imgs:
            angles = [
                int(np.asarray(info["class_ids"], dtype=np.int64).ravel()[0])
                for info in tline_model(crop_imgs)
            ]
            crop_imgs = pipe.rotate_image(crop_imgs, angles)

        for idx, crop in enumerate(crop_imgs):
            cv2.imwrite(str(crop_dir / f"poly_crop_{idx+1:02d}.jpg"), crop)

        t0 = time.perf_counter()
        rec_texts = [""] * len(crop_imgs)
        rec_scores = [0.0] * len(crop_imgs)
        if crop_imgs:
            # Sort by aspect ratio for batched recognition just like OCRPipeline
            ratio_info = sorted(
                [(i, c.shape[1] / float(max(c.shape[0], 1))) for i, c in enumerate(crop_imgs)],
                key=lambda x: x[1],
            )
            sorted_imgs = [crop_imgs[i] for i, _ in ratio_info]
            for pos, r in enumerate(rec_model(sorted_imgs)):
                orig_i = ratio_info[pos][0]
                t = r.get("rec_text", "")
                if isinstance(t, list | tuple):
                    t = t[0]
                rec_texts[orig_i] = engine._clean_ocr_text(str(t))
                rec_scores[orig_i] = float(r.get("rec_score", 0.0))
        t_rec = time.perf_counter() - t0

        gt_norm = normalize_eval_text(gt_text)
        rec_joined = normalize_eval_text(" ".join(rec_texts))
        cer_full_oracle = jiwer.cer(gt_norm, rec_joined) if gt_norm else 0.0
        wer_full_oracle = jiwer.wer(gt_norm, rec_joined) if gt_norm else 0.0

        # Group crop predictions by spatial Y rows to compare against GT lines cleanly
        gt_lines = [normalize_eval_text(l) for l in gt_text.splitlines() if normalize_eval_text(l)]
        matched_words_gt = 0
        gt_words = [w for w in gt_norm.split() if len(w) >= 2]
        rec_words = [w for w in rec_joined.split() if len(w) >= 2]
        for gw in gt_words:
            if any(fuzz.ratio(gw, rw) >= 75.0 for rw in rec_words):
                matched_words_gt += 1
        word_acc = (matched_words_gt / len(gt_words)) if gt_words else 1.0

        results.append({
            "id": item["id"],
            "num_crops": len(crop_imgs),
            "rec_time_s": round(t_rec, 3),
            "ms_per_crop": round((t_rec * 1000.0 / len(crop_imgs)) if crop_imgs else 0.0, 1),
            "mean_crop_conf": round(float(np.mean(rec_scores)) if rec_scores else 0.0, 4),
            "oracle_cer": round(cer_full_oracle, 4),
            "oracle_wer": round(wer_full_oracle, 4),
            "oracle_word_match_pct": round(word_acc * 100.0, 1),
            "gt_lines_count": len(gt_lines),
        })
        print(
            f"[ORACLE] {item['id']:22s} | crops={len(crop_imgs):2d} ({results[-1]['ms_per_crop']:6.1f} ms/crop, total={t_rec:.2f}s) | "
            f"mean_conf={results[-1]['mean_crop_conf']:.2f} | Oracle CER={cer_full_oracle*100:5.1f}% WER={wer_full_oracle*100:5.1f}% | "
            f"WordMatch={results[-1]['oracle_word_match_pct']:5.1f}%",
            flush=True,
        )

    return results


def summarize_group(rows: list[dict], label: str) -> dict:
    if not rows:
        return {}
    keys = [
        "cer", "wer", "cer_unfiltered", "wer_unfiltered",
        "word_recall_fuzzy", "line_coverage_recall", "mean_box_conf",
        "raw_boxes_total", "kept_boxes", "dropped_low_conf",
        "t_preprocess", "t_doc_ori", "t_detect", "t_textline_ori",
        "t_recognize", "t_assembly", "t_total",
    ]
    summary = {"group": label, "count": len(rows)}
    for k in keys:
        summary[k] = round(float(np.mean([r[k] for r in rows])), 4)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Step 1 OCR Baseline Evaluator")
    parser.add_argument("--resume", action="store_true", help="Skip IDs already in results JSON")
    parser.add_argument("--force", action="store_true", help="Re-evaluate selected IDs while preserving other saved IDs")
    parser.add_argument("--id", type=str, default=None, help="Run single image ID")
    parser.add_argument("--split", type=str, default=None, choices=["dev", "test"])
    parser.add_argument("--oracle-crops", action="store_true", help="Run decoupled oracle-crop recognition diagnostic")
    args = parser.parse_args()

    manifest_path = Path("data/eval/manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    out_json = Path("data/eval/results/step1_baseline.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    overlay_dir = Path("data/eval/overlays/step1_baseline")

    existing = {}
    if (args.resume or args.force) and out_json.exists():
        saved = json.loads(out_json.read_text(encoding="utf-8"))
        for r in saved.get("per_image", []):
            existing[r["id"]] = r

    timings = {"doc_ori": 0.0, "detect": 0.0, "textline_ori": 0.0, "recognize": 0.0}
    engine = PaddleOcrEngine(lang="fr", confidence_threshold=0.50)
    install_stage_timers(engine, timings)

    if args.oracle_crops:
        oracle_res = run_oracle_crops_diagnostic(engine, manifest)
        oracle_out = Path("data/eval/results/step1_oracle_crops.json")
        oracle_out.write_text(json.dumps(oracle_res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved oracle diagnostic to {oracle_out}", flush=True)
        return

    per_image = dict(existing)
    for item in manifest:
        if args.id and item["id"] != args.id:
            continue
        if args.split and item["split"] != args.split:
            continue
        if args.resume and not args.force and item["id"] in per_image:
            print(f"[SKIP] {item['id']} already evaluated.", flush=True)
            continue

        print(f"[RUN] Evaluating {item['id']} ({item['split']})...", flush=True)
        row = evaluate_single_image(engine, item, timings, overlay_dir)
        per_image[item["id"]] = row
        print(
            f"  -> CER={row['cer']*100:5.1f}% | WER={row['wer']*100:5.1f}% | "
            f"WordRec={row['word_recall_fuzzy']*100:5.1f}% | LineRec={row['line_coverage_recall']*100:5.1f}% | "
            f"Boxes={row['kept_boxes']}/{row['raw_boxes_total']} (drop_low={row['dropped_low_conf']}) | "
            f"Time={row['t_total']:.2f}s (det={row['t_detect']:.2f}s, rec={row['t_recognize']:.2f}s, "
            f"tline={row['t_textline_ori']:.2f}s, doc={row['t_doc_ori']:.2f}s)",
            flush=True,
        )

        # Incremental save after every image
        ordered_rows = [per_image[m["id"]] for m in manifest if m["id"] in per_image]
        dev_rows = [r for r in ordered_rows if r["split"] == "dev"]
        test_rows = [r for r in ordered_rows if r["split"] == "test"]
        payload = {
            "generated_at": datetime.now().isoformat(),
            "per_image": ordered_rows,
            "summaries": {
                "dev": summarize_group(dev_rows, "dev"),
                "test": summarize_group(test_rows, "test"),
                "overall": summarize_group(ordered_rows, "overall"),
            },
        }
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print final summary
    ordered_rows = [per_image[m["id"]] for m in manifest if m["id"] in per_image]
    dev_rows = [r for r in ordered_rows if r["split"] == "dev"]
    test_rows = [r for r in ordered_rows if r["split"] == "test"]
    for label, grp in [("DEV", dev_rows), ("TEST", test_rows), ("OVERALL", ordered_rows)]:
        s = summarize_group(grp, label)
        if s:
            print(
                f"\n[{label} ({s['count']} imgs)] CER={s['cer']*100:.1f}% | WER={s['wer']*100:.1f}% | "
                f"WordRec={s['word_recall_fuzzy']*100:.1f}% | LineRec={s['line_coverage_recall']*100:.1f}% | "
                f"AvgTime={s['t_total']:.2f}s (doc={s['t_doc_ori']:.2f}s det={s['t_detect']:.2f}s "
                f"tline={s['t_textline_ori']:.2f}s rec={s['t_recognize']:.2f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
