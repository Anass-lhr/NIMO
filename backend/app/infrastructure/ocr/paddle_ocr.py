"""PaddleOCR Engine Adapter for universal full-page and whiteboard extraction.

Uses local deep learning OCR (PaddleOCR PP-OCRv6 + automatic document & line orientation) with:
1. Gentle adaptive LAB lighting normalization (no harsh binarization or CJK/handwriting distortion).
2. Automatic document orientation (handles sideways/rotated camera captures seamlessly).
3. Column-aware spatial line clustering and reading-order assembly into full-page structured text.
4. Universal text cleanup (fullwidth punctuation normalization, stray CJK artifact stripping).
5. Conservative mathematical formula classification & LaTeX normalization (never mangling prose).
"""

import logging
import os
import re
import time
from datetime import datetime

import cv2
import numpy as np

# PaddleX and Paddle Inference environment optimizations
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "False"

from app.domain.errors import OcrParseError, OcrUnavailableError
from app.domain.value_objects.board_image import BoardImage
from app.domain.value_objects.ocr import Confidence, LineKind, OcrLine, OcrResult

logger = logging.getLogger(__name__)

# Camera OSD & digital overlay filters (IP Webcam timestamps, IP, battery, ports)
OSD_TIMESTAMP_REGEX = re.compile(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b|\b\d{2}:\d{2}(:\d{2})?\b")
OSD_IP_REGEX = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?\b")
OSD_METRICS_REGEX = re.compile(
    r"\b(http://|https://|ip webcam|fps|1080p|720p|\d+%\s*battery|\d+\s*fps)\b",
    re.IGNORECASE,
)

# Standalone mathematical equations and operations
BASIC_MATH_EQUATION_REGEX = re.compile(
    r"([a-zA-Z0-9\)]\s*=\s*[a-zA-Z0-9\(\-\\√])|"  # e.g. x = 2, f(x) = 2x, 2 + 3 = 5
    r"([a-zA-Z0-9\)]\s*([<>≤≥]|\\le|\\ge)\s*[a-zA-Z0-9\(\-])|"  # inequalities
    r"(\b\d+\s*[\+\-\*×÷/]\s*\d+\b)|"  # arithmetic: 2 + 3, 10 * 4
    r"(\b\d*[a-zA-Z]\s*[\^~]\s*\d+)|"  # powers: x^2, x~2
    r"(O\([a-zA-Z0-9\s\+\*\^~]+\))|"  # Big-O complexity
    r"(\\sqrt|\\int|\\sum|\\frac|\\Delta|\\pi|\\alpha|\\beta|\\theta|\\sigma|\\mu|√|∫|∑|Δ|π|θ)|"
    r"((?<![a-zA-Z0-9])[a-zA-Z][2-9]\s*[=+\-])"  # variable powers in equations: b2 - 4ac
)

# Exponents and subscripts
VARIABLE_POWER_REGEX = re.compile(r"(?<![a-zA-Z0-9\\])([a-zA-Z])([2-9])\b")
SPACED_POWER_REGEX = re.compile(r"([a-zA-Z0-9\)])\s*[\^~]\s*([0-9a-zA-Z\+\-]+)")
SPACED_SUB_REGEX = re.compile(r"([a-zA-Z])\s*_\s*([0-9a-zA-Z\+\-]+)")

# Stray CJK / Hiragana / Katakana characters that CJK-capable models sometimes hallucinate on Latin cursive
CJK_ARTIFACT_REGEX = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf]+")
LATIN_LANGS = {"fr", "en", "es", "de", "it", "pt", "nl", "latin"}

FULLWIDTH_PUNCT_MAP = str.maketrans({
    "：": ":",
    "，": ",",
    "；": ";",
    "（": "(",
    "）": ")",
    "？": "?",
    "！": "!",
    "－": "-",
    "＋": "+",
    "＝": "=",
    "　": " ",
})

MATH_FUNCTION_WORDS = {"sin", "cos", "tan", "log", "exp", "max", "min", "abs", "lim", "mod", "det", "dim", "sqrt"}
PROSE_UNIT_INDICATORS = {"dpi", "mm", "cm", "km", "pouce", "pouces", "pixel", "pixels", "octet", "octets"}

# Greek letters dictionary
GREEK_LETTERS = {
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta",
    "θ": r"\theta", "λ": r"\lambda", "μ": r"\mu", "π": r"\pi",
    "σ": r"\sigma", "ω": r"\omega", "Δ": r"\Delta", "Ω": r"\Omega",
}


class PaddleOcrEngine:
    """Implements OcrEngine port using local PaddleOCR for general-purpose extraction.

    Extracts printed text, handwriting, numbers, lists, tables, matrices, and math
    from full notebook pages or classroom whiteboards.
    """

    def __init__(
        self,
        lang: str = "fr",
        confidence_threshold: float = 0.50,
    ):
        self._lang = lang
        self._confidence_threshold = confidence_threshold
        self._ocr = None

    def _ensure_initialized(self) -> None:
        if self._ocr is not None:
            return

        try:
            from paddleocr import PaddleOCR

            # Enable both document orientation (handles sideways phone captures)
            # and textline orientation; keep native resolution for recognition while
            # capping detection side length to 1280px for balanced CPU speed/detail.
            self._ocr = PaddleOCR(
                ocr_version="PP-OCRv6",
                use_doc_orientation_classify=True,
                use_doc_unwarping=False,
                use_textline_orientation=True,
                text_det_limit_side_len=1280,
                text_det_box_thresh=0.5,
                text_det_unclip_ratio=1.6,
                lang=self._lang,
            )
            logger.info("PaddleOCR PP-OCRv6 engine initialized with document & textline orientation.")
        except Exception as e:
            logger.error(f"Failed to initialize PaddleOCR: {e}")
            raise OcrUnavailableError(
                f"PaddleOCR is not available or failed to load weights: {e}"
            ) from e

    def _preprocess_image(self, img_bgr: np.ndarray) -> np.ndarray:
        """Apply gentle LAB contrast enhancement ONLY on dim/low-contrast captures.

        Preserves RGB ink color separation (e.g. blue ink vs grey squared paper grids)
        and avoids over-amplifying glare on bright whiteboards or distorting synthetic images.
        """
        try:
            lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_mean = float(np.mean(l_chan))
            l_std = float(np.std(l_chan))

            # Enhance ONLY dim captures (l_mean < 158) or very flat low-contrast boards (l_std < 28),
            # while leaving clean synthetic canvases (l_mean > 220) and well-lit mixed scenes untouched.
            if l_mean > 220.0 or (l_mean >= 158.0 and l_std >= 28.0):
                return img_bgr

            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l_chan)
            return cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
        except Exception as e:
            logger.debug(f"Preprocessing fallback to raw image: {e}")
            return img_bgr

    def _extract_oriented_image(self, raw_results, fallback_img: np.ndarray) -> np.ndarray:
        """Return the image rotated into the coordinate space used by PaddleOCR detections."""
        pages = raw_results if isinstance(raw_results, list | tuple) else [raw_results]
        for page in pages:
            if isinstance(page, dict) or hasattr(page, "get"):
                dp = page.get("doc_preprocessor_res")
                if isinstance(dp, dict) or hasattr(dp, "get"):
                    out_img = dp.get("output_img")
                    if isinstance(out_img, np.ndarray) and out_img.size > 0:
                        return out_img
                    angle = dp.get("angle")
                    if angle == 270:
                        return cv2.rotate(fallback_img, cv2.ROTATE_90_CLOCKWISE)
                    if angle == 90:
                        return cv2.rotate(fallback_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    if angle == 180:
                        return cv2.rotate(fallback_img, cv2.ROTATE_180)
                    return fallback_img
        return fallback_img

    def read(self, image: BoardImage) -> OcrResult:
        """Transcribe board or notebook page using PaddleOCR and layout-aware processing."""
        t0 = time.perf_counter()

        # 1. Decode JPEG bytes to OpenCV BGR image
        nparr = np.frombuffer(image.jpeg_bytes, np.uint8)
        bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise OcrParseError("Failed to decode image bytes into OpenCV matrix.")

        # 2. Gentle adaptive LAB preprocessing at native resolution (no pre-downscale)
        processed_img = self._preprocess_image(bgr)

        # 3. Run PaddleOCR inference (handles doc orientation + detection + recognition)
        self._ensure_initialized()
        try:
            if hasattr(self._ocr, "predict"):
                raw_results = self._ocr.predict(processed_img)
            else:
                raw_results = self._ocr.ocr(processed_img)
        except Exception as e:
            raise OcrUnavailableError(f"PaddleOCR inference failed: {e}") from e

        # 4. Align dimensions & debug image to doc-orientation coordinate space
        oriented_img = self._extract_oriented_image(raw_results, bgr)
        h, w = oriented_img.shape[:2]

        # 5. Layout clustering, column-aware ordering, text cleanup, math normalization & full document assembly
        domain_lines, raw_text = self._process_detections_with_layout(
            raw_results,
            image_width=w,
            image_height=h,
        )
        duration = time.perf_counter() - t0

        # 6. Save aligned debug visual overlay to disk
        self._save_debug_annotated_frame(oriented_img, domain_lines)

        return OcrResult(
            lines=domain_lines,
            raw_text=raw_text,
            engine="paddleocr (pp-ocr)",
            duration_s=duration,
            created_at=datetime.now(),
        )

    def _save_debug_annotated_frame(self, img: np.ndarray, lines: list[OcrLine]) -> None:
        """Save oriented image with recognized boxes and text to data/debug/."""
        try:
            debug_dir = os.path.join("data", "debug")
            os.makedirs(debug_dir, exist_ok=True)

            annotated = img.copy()
            for line in lines:
                if not line.box:
                    continue
                x, y, bw, bh = line.box
                color = (0, 200, 0) if line.kind == LineKind.FORMULA else (255, 120, 0)
                cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 2)
                label = f"[{line.kind.value}] {line.text}"
                cv2.putText(
                    annotated,
                    label[:50],
                    (x, max(y - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            cv2.imwrite(os.path.join(debug_dir, "last_ocr_debug.jpg"), annotated)
            cv2.imwrite(os.path.join(debug_dir, "last_raw_capture.jpg"), img)
        except Exception as e:
            logger.debug(f"Failed to save debug frame: {e}")

    def _is_camera_osd_or_noise(self, text: str, box: tuple, img_w: int, img_h: int) -> bool:
        """Filter out camera OSD overlays (timestamps, IP, port, battery, micro-artifacts)."""
        stripped = text.strip()

        if len(stripped) == 0 or stripped in (",", ".", ";", ":", "-", "_", "'", '"', "`", "~", "|"):
            return True

        if OSD_TIMESTAMP_REGEX.search(stripped) and len(stripped) <= 25:
            return True

        if OSD_IP_REGEX.search(stripped):
            return True

        if OSD_METRICS_REGEX.search(stripped):
            return True

        # Isolated single digit outside numeric columns/matrices
        if len(stripped) == 1 and stripped.isdigit():
            return True

        # Artifacts sitting right on the outer camera bezel
        min_x, min_y, bw, bh = box
        if img_w > 0 and img_h > 0:
            if min_y < (img_h * 0.015) or (min_y + bh) > (img_h * 0.985):
                if stripped.replace(" ", "").isdigit() or len(stripped) < 4:
                    return True

        return False

    def _flatten_raw_results(self, raw_results) -> list[tuple]:
        """Normalize different PaddleOCR output structures into (box, text, score)."""
        items = []
        if isinstance(raw_results, dict):
            raw_results = [raw_results]

        for page in raw_results:
            if not page:
                continue

            if isinstance(page, dict) or hasattr(page, "get"):
                boxes = (
                    page.get("dt_polys")
                    or page.get("rec_polys")
                    or page.get("boxes")
                    or []
                )
                texts = (
                    page.get("rec_texts")
                    or page.get("rec_text")
                    or page.get("texts")
                    or []
                )
                scores = (
                    page.get("rec_scores")
                    or page.get("rec_score")
                    or page.get("scores")
                    or []
                )

                if len(boxes) == 0 and "rec_boxes" in page:
                    r_boxes = page.get("rec_boxes")
                    if r_boxes is not None:
                        boxes = [
                            [
                                [b[0], b[1]],
                                [b[2], b[1]],
                                [b[2], b[3]],
                                [b[0], b[3]],
                            ]
                            for b in r_boxes
                        ]

                for box, text, score in zip(boxes, texts, scores, strict=False):
                    items.append((box, text, score))
            elif hasattr(page, "dt_polys") and (
                hasattr(page, "rec_texts") or hasattr(page, "rec_text")
            ):
                boxes = getattr(page, "dt_polys", [])
                texts = getattr(page, "rec_texts", None) or getattr(page, "rec_text", [])
                scores = getattr(page, "rec_scores", None) or getattr(
                    page, "rec_score", [1.0] * len(texts)
                )
                for box, text, score in zip(boxes, texts, scores, strict=False):
                    items.append((box, text, score))
            elif isinstance(page, list | tuple):
                for elem in page:
                    if isinstance(elem, list | tuple) and len(elem) == 2:
                        box, text_info = elem
                        if isinstance(text_info, tuple | list) and len(text_info) >= 2:
                            text, score = text_info[0], text_info[1]
                        else:
                            text, score = str(text_info), 1.0
                        items.append((box, text, score))
        return items

    def _detect_column_split(self, line_entries: list[dict], image_width: int) -> float | None:
        """Detect if lines form two clean side-by-side columns separated by a vertical gutter."""
        if len(line_entries) < 6 or image_width <= 0:
            return None

        best_split = None
        best_dist_to_mid = float("inf")
        mid_x = image_width * 0.5

        for step in range(35, 69, 2):
            split_x = image_width * (step / 100.0)
            crosses = any(e["min_x"] < split_x < e["max_x"] for e in line_entries)
            if crosses:
                continue

            left = [e for e in line_entries if e["max_x"] <= split_x]
            right = [e for e in line_entries if e["min_x"] >= split_x]
            if len(left) < 3 or len(right) < 3:
                continue

            # Require meaningful vertical overlap so an indented footer doesn't trigger a column split
            l_top, l_bot = min(e["min_y"] for e in left), max(e["max_y"] for e in left)
            r_top, r_bot = min(e["min_y"] for e in right), max(e["max_y"] for e in right)
            overlap_y = max(0.0, min(l_bot, r_bot) - max(l_top, r_top))
            min_span = min(max(l_bot - l_top, 1.0), max(r_bot - r_top, 1.0))
            if overlap_y / min_span < 0.25:
                continue

            dist = abs(split_x - mid_x)
            if dist < best_dist_to_mid:
                best_dist_to_mid = dist
                best_split = split_x

        return best_split

    def _process_detections(
        self,
        raw_results,
        image_width: int = 1920,
        image_height: int = 1080,
    ) -> list[OcrLine]:
        """Filter noise/OSD, cluster lines, classify, and normalize."""
        lines, _ = self._process_detections_with_layout(
            raw_results,
            image_width=image_width,
            image_height=image_height,
        )
        return lines

    def _process_detections_with_layout(
        self,
        raw_results,
        image_width: int = 1920,
        image_height: int = 1080,
    ) -> tuple[list[OcrLine], str]:
        """Full layout-aware detection processing returning structured lines and full-page text."""
        if not raw_results:
            return [], ""

        detections = []
        raw_items = self._flatten_raw_results(raw_results)

        for box, text, score in raw_items:
            clean_text = self._clean_ocr_text(str(text))
            if float(score) < self._confidence_threshold or not clean_text:
                continue

            try:
                xs = [pt[0] for pt in box]
                ys = [pt[1] for pt in box]
                min_x, max_x = float(min(xs)), float(max(xs))
                min_y, max_y = float(min(ys)), float(max(ys))
                center_y = (min_y + max_y) / 2.0
                height = max(max_y - min_y, 1.0)
                box_tuple = (int(min_x), int(min_y), int(max(max_x - min_x, 1.0)), int(height))

                if self._is_camera_osd_or_noise(clean_text, box_tuple, image_width, image_height):
                    continue

                detections.append({
                    "text": clean_text,
                    "score": float(score),
                    "min_x": min_x,
                    "max_x": max_x,
                    "min_y": min_y,
                    "max_y": max_y,
                    "center_y": center_y,
                    "height": height,
                    "box": box_tuple,
                })
            except (IndexError, TypeError, ValueError):
                continue

        if not detections:
            return [], ""

        median_h = float(np.median([d["height"] for d in detections]))

        # Sort primarily top-to-bottom, then left-to-right
        detections.sort(key=lambda d: (d["min_y"], d["min_x"]))

        # Cluster detections onto the same horizontal line only when vertically aligned,
        # horizontally non-overlapping, and separated by a reasonable word/segment gap.
        lines_clusters: list[list[dict]] = []
        for det in detections:
            best_cluster = None
            min_dist = float("inf")

            for cluster in lines_clusters:
                c_min_y = sum(item["min_y"] for item in cluster) / len(cluster)
                c_max_y = sum(item["max_y"] for item in cluster) / len(cluster)
                avg_y = sum(item["center_y"] for item in cluster) / len(cluster)
                avg_h = sum(item["height"] for item in cluster) / len(cluster)

                v_overlap = max(0.0, min(det["max_y"], c_max_y) - max(det["min_y"], c_min_y))
                v_ratio = v_overlap / max(min(det["height"], avg_h), 1.0)
                dist_y = abs(det["center_y"] - avg_y)

                if v_ratio < 0.40 and dist_y > (avg_h * 0.45):
                    continue

                has_horizontal_collision = False
                min_h_gap = float("inf")
                for item in cluster:
                    overlap_start = max(item["min_x"], det["min_x"])
                    overlap_end = min(item["max_x"], det["max_x"])
                    if overlap_end > overlap_start:
                        overlap_w = overlap_end - overlap_start
                        min_w = min(item["box"][2], det["box"][2])
                        if overlap_w > (min_w * 0.15):
                            has_horizontal_collision = True
                            break
                        min_h_gap = 0.0
                    else:
                        gap = overlap_start - overlap_end
                        if gap < min_h_gap:
                            min_h_gap = gap

                max_allowed_gap = max(avg_h * 4.5, image_width * 0.18)
                if not has_horizontal_collision and min_h_gap <= max_allowed_gap and dist_y < min_dist:
                    best_cluster = cluster
                    min_dist = dist_y

            if best_cluster is not None:
                best_cluster.append(det)
            else:
                lines_clusters.append([det])

        # Build line metadata entries for column-aware reading order
        line_entries: list[dict] = []
        for cluster in lines_clusters:
            cluster.sort(key=lambda item: item["min_x"])
            line_text = self._clean_ocr_text(" ".join(item["text"] for item in cluster))
            if not line_text:
                continue
            avg_score = sum(item["score"] for item in cluster) / len(cluster)
            avg_height = sum(item["height"] for item in cluster) / len(cluster)
            min_x = min(item["box"][0] for item in cluster)
            min_y = min(item["box"][1] for item in cluster)
            max_r = max(item["box"][0] + item["box"][2] for item in cluster)
            max_b = max(item["box"][1] + item["box"][3] for item in cluster)

            line_entries.append({
                "text": line_text,
                "score": avg_score,
                "height": avg_height,
                "min_x": float(min_x),
                "max_x": float(max_r),
                "min_y": float(min_y),
                "max_y": float(max_b),
                "center_y": (min_y + max_b) / 2.0,
                "box": (min_x, min_y, max_r - min_x, max_b - min_y),
                "col": 0,
            })

        # Order lines: left-column top-to-bottom then right-column top-to-bottom if split, else global top-to-bottom
        split_x = self._detect_column_split(line_entries, image_width)
        if split_x is not None:
            left_col = sorted([e for e in line_entries if e["max_x"] <= split_x], key=lambda e: (e["center_y"], e["min_x"]))
            right_col = sorted([e for e in line_entries if e["min_x"] >= split_x], key=lambda e: (e["center_y"], e["min_x"]))
            for e in right_col:
                e["col"] = 1
            ordered_entries = left_col + right_col
        else:
            ordered_entries = sorted(line_entries, key=lambda e: (e["center_y"], e["min_x"]))

        domain_lines: list[OcrLine] = []
        col_tags: list[int] = []
        for idx, entry in enumerate(ordered_entries):
            text = entry["text"]
            kind = self._classify_line(text, entry["height"])
            confidence = self._map_confidence(entry["score"])
            if kind == LineKind.FORMULA:
                text = self._normalize_math_formula(text)

            domain_lines.append(
                OcrLine(
                    text=text,
                    order_index=idx,
                    kind=kind,
                    confidence=confidence,
                    box=entry["box"],
                )
            )
            col_tags.append(entry["col"])

        # Group vertically close numeric matrix rows into clean LaTeX bmatrix blocks
        domain_lines, col_tags = self._format_matrix_blocks_with_cols(domain_lines, col_tags)

        # Assemble clean structured full-document text for user view and LLM handoff
        raw_text = self._assemble_raw_text(domain_lines, col_tags, median_h)
        return domain_lines, raw_text

    def _assemble_raw_text(
        self,
        lines: list[OcrLine],
        col_tags: list[int],
        median_h: float,
    ) -> str:
        """Join extracted lines with paragraph and column breaks."""
        if not lines:
            return ""

        parts: list[str] = [lines[0].text]
        gap_threshold = max(median_h * 1.8, 20.0)

        for i in range(1, len(lines)):
            prev = lines[i - 1]
            curr = lines[i]
            switched_col = col_tags[i] != col_tags[i - 1]
            large_v_gap = False
            if prev.box and curr.box and not switched_col:
                v_gap = curr.box[1] - (prev.box[1] + prev.box[3])
                if v_gap > gap_threshold:
                    large_v_gap = True

            if switched_col or large_v_gap:
                parts.append("\n\n" + curr.text)
            else:
                parts.append("\n" + curr.text)

        return "".join(parts).strip()

    def _clean_ocr_text(self, text: str) -> str:
        """Universal OCR text cleanup: fullwidth normalization, stray CJK stripping, spacing."""
        s = text.translate(FULLWIDTH_PUNCT_MAP)

        if self._lang.lower() in LATIN_LANGS:
            s = CJK_ARTIFACT_REGEX.sub("", s)

        # Normalize spacing around arrows and semicolons without breaking decimals or units
        s = re.sub(r"\s*;\s*", "; ", s)
        s = re.sub(r"\s*→\s*", " → ", s)
        s = re.sub(r"\s*⇒\s*", " ⇒ ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def _classify_line(self, text: str, height: float) -> LineKind:
        """Classify line as TITLE, FORMULA (pure math), LIST_ITEM, or TEXT."""
        stripped = text.strip()
        upper = stripped.upper()

        if upper.startswith("NIMO:"):
            return LineKind.TEXT

        # Explicit LaTeX matrix/fraction/integral expressions are always FORMULA
        if (
            stripped.startswith(r"\begin{bmatrix}")
            or any(tok in stripped for tok in (r"\frac", r"\sqrt", r"\sum", r"\int", r"\Delta"))
        ):
            return LineKind.FORMULA

        # Bullet points and numbered list items (e.g. "- item", "1) ...", "2. ...")
        if stripped.startswith(("-", "•", "*")) or re.match(r"^\d{1,2}[\)\.]\s*\S", stripped):
            # Keep standalone arithmetic/equations like "2.5 * 4 = 10" checkable only if not a list marker
            if stripped.startswith(("-", "•", "*")) or re.match(r"^\d{1,2}[\)\.]\s*[A-Za-zÀ-ÖØ-öø-ÿ]", stripped):
                return LineKind.LIST_ITEM
            if re.match(r"^\d{1,2}\)\s*", stripped):
                return LineKind.LIST_ITEM

        if stripped.startswith(("a)", "b)", "c)", "d)")):
            return LineKind.LIST_ITEM

        # Check standalone math formulas conservatively: NEVER tag prose or unit tables as FORMULA
        if BASIC_MATH_EQUATION_REGEX.search(stripped):
            alpha_words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{3,}", stripped)
            non_math_words = [w for w in alpha_words if w.lower() not in MATH_FUNCTION_WORDS]
            has_unit_or_table = "|" in stripped or any(w.lower() in PROSE_UNIT_INDICATORS for w in alpha_words)
            if len(non_math_words) <= 2 and not has_unit_or_table:
                return LineKind.FORMULA

        # Headings or section titles
        words = stripped.split()
        has_letters = any(c.isalpha() for c in stripped)
        if (stripped.isupper() and has_letters and len(stripped) > 4) or (
            len(words) <= 6
            and any(
                stripped.startswith(prefix)
                for prefix in ("Chapitre", "Section", "Partie", "Exercice", "TD-", "I.", "II.", "III.", "IV.")
            )
        ):
            return LineKind.TITLE

        return LineKind.TEXT

    def _normalize_math_formula(self, text: str) -> str:
        """Normalize genuine standalone math formulas into clean LaTeX for KaTeX."""
        s = text.strip()
        if s.startswith(r"\begin{bmatrix}"):
            return s

        for char, latex in GREEK_LETTERS.items():
            s = s.replace(char, latex + " ")

        s = re.sub(r"(\d+)\s*[x×\*]\s*(\d+)", r"\1 \\times \2", s)
        s = re.sub(r"([a-zA-Z0-9\)])\s*~\s*([0-9a-zA-Z\+\-]+)", r"\1^{\2}", s)
        s = SPACED_POWER_REGEX.sub(r"\1^{\2}", s)
        s = VARIABLE_POWER_REGEX.sub(r"\1^{\2}", s)
        s = SPACED_SUB_REGEX.sub(r"\1_{\2}", s)

        s = re.sub(r"\s*<=\s*|\s*≤\s*", r" \\le ", s)
        s = re.sub(r"\s*>=\s*|\s*≥\s*", r" \\ge ", s)
        s = re.sub(r"\s*!=\s*|\s*≠\s*", r" \\ne ", s)
        s = re.sub(r"\s*~=\s*|\s*≈\s*", r" \\approx ", s)
        s = re.sub(r"\s*\+-\s*|\s*\+/-\s*|\s*±\s*", r" \\pm ", s)
        s = re.sub(r"\s*->\s*|\s*→\s*", r" \\to ", s)
        s = re.sub(r"\s*=>\s*|\s*⇒\s*", r" \\implies ", s)

        s = re.sub(r"sqrt\s*\(([^)]+)\)", r"\\sqrt{\1}", s, flags=re.IGNORECASE)
        s = re.sub(r"√\s*\(([^)]+)\)", r"\\sqrt{\1}", s)
        s = re.sub(r"√\s*([a-zA-Z0-9]+)", r"\\sqrt{\1}", s)

        s = re.sub(r"\s+", " ", s).strip()
        return s

    def _map_confidence(self, score: float) -> Confidence:
        if score >= 0.85:
            return Confidence.HIGH
        if score >= 0.70:
            return Confidence.MEDIUM
        return Confidence.LOW

    def _is_matrix_row(self, text: str) -> list[str] | None:
        """Check if line is a row of numeric values in a matrix."""
        stripped = text.strip()
        if stripped.isdigit() and 2 <= len(stripped) <= 6:
            return list(stripped)
        tokens = [t.strip(",;") for t in stripped.split()]
        if len(tokens) >= 2 and all(t.lstrip("-+").isdigit() for t in tokens if t):
            return tokens
        return None

    def _can_merge_matrix_rows(self, prev_line: OcrLine, curr_line: OcrLine) -> bool:
        """Ensure candidate matrix rows are spatially close and horizontally aligned."""
        if not prev_line.box or not curr_line.box:
            return True
        px, py, pw, ph = prev_line.box
        cx, cy, cw, ch = curr_line.box
        gap_y = cy - (py + ph)
        if gap_y > max(ph, ch, 10) * 2.2 or gap_y < -min(ph, ch):
            return False
        prev_cx = px + pw / 2.0
        curr_cx = cx + cw / 2.0
        return abs(prev_cx - curr_cx) <= max(pw, cw, 20) * 0.85

    def _format_matrix_blocks(self, lines: list[OcrLine]) -> list[OcrLine]:
        """Group consecutive spatially aligned numeric matrix rows into a LaTeX bmatrix."""
        merged, _ = self._format_matrix_blocks_with_cols(lines, [0] * len(lines))
        return merged

    def _format_matrix_blocks_with_cols(
        self,
        lines: list[OcrLine],
        col_tags: list[int],
    ) -> tuple[list[OcrLine], list[int]]:
        if not lines:
            return [], []

        out_lines: list[OcrLine] = []
        out_cols: list[int] = []
        i = 0
        n = len(lines)

        while i < n:
            row_items = self._is_matrix_row(lines[i].text)
            if row_items is not None:
                group = [(lines[i], row_items)]
                j = i + 1
                while j < n:
                    if col_tags[j] != col_tags[i]:
                        break
                    next_items = self._is_matrix_row(lines[j].text)
                    if (
                        next_items is not None
                        and abs(len(next_items) - len(row_items)) <= 1
                        and self._can_merge_matrix_rows(group[-1][0], lines[j])
                    ):
                        group.append((lines[j], next_items))
                        j += 1
                    else:
                        break

                if len(group) >= 2:
                    rows_latex = [" & ".join(items) for _, items in group]
                    matrix_text = r"\begin{bmatrix} " + " \\\\ ".join(rows_latex) + r" \end{bmatrix}"

                    boxes = [l.box for l, _ in group if l.box]
                    box = None
                    if boxes:
                        min_x = min(b[0] for b in boxes)
                        min_y = min(b[1] for b in boxes)
                        max_r = max(b[0] + b[2] for b in boxes)
                        max_b = max(b[1] + b[3] for b in boxes)
                        box = (min_x, min_y, max_r - min_x, max_b - min_y)

                    out_lines.append(
                        OcrLine(
                            text=matrix_text,
                            order_index=len(out_lines),
                            kind=LineKind.FORMULA,
                            confidence=group[0][0].confidence,
                            box=box,
                        )
                    )
                    out_cols.append(col_tags[i])
                    i = j
                    continue

            line = lines[i]
            out_lines.append(
                OcrLine(
                    text=line.text,
                    order_index=len(out_lines),
                    kind=line.kind,
                    confidence=line.confidence,
                    box=line.box,
                )
            )
            out_cols.append(col_tags[i])
            i += 1

        return out_lines, out_cols
