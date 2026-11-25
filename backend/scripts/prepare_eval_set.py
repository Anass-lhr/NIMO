import base64
import json
import os
import shutil
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY", "").strip("\"'")

EVAL_ITEMS = [
    # --- DEV SPLIT (8 images) ---
    {
        "id": "01_notebook_dpi",
        "split": "dev",
        "source": "data/benchmark/notebook_capture.jpg",
        "seed_ref": "data/benchmark/ref_gemini_notebook.txt",
        "category": "notebook_handwriting",
        "lighting": "dim_indoor",
        "angle": "rotated_270",
        "notes": "Squared paper notebook, French prose + DPI math calculations, blue pen",
    },
    {
        "id": "02_wb_rnn_prose",
        "split": "dev",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.24.51.jpeg",
        "seed_ref": None,
        "category": "whiteboard_prose",
        "lighting": "even_dim",
        "angle": "slight_tilt",
        "notes": "Dense French prose explaining RNN hidden state, faint black marker",
    },
    {
        "id": "03_wb_nlp_outline",
        "split": "dev",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.25.51 (1).jpeg",
        "seed_ref": None,
        "category": "whiteboard_outline",
        "lighting": "glare_top_left",
        "angle": "angled_left",
        "notes": "NLP pipeline outline, green and black markers, large braces",
    },
    {
        "id": "04_wb_td06_zscore",
        "split": "dev",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.25.00.jpeg",
        "seed_ref": "data/benchmark/ref_gemini_td06.txt",
        "category": "whiteboard_2col_math",
        "lighting": "ceiling_glare",
        "angle": "angled_wide",
        "notes": "2-column TD-06 Z-score statistics board, fractions + prose + boxed values",
    },
    {
        "id": "05_wb_cnn_memory",
        "split": "dev",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.24.11.jpeg",
        "seed_ref": "data/benchmark/ref_gemini_sample0.txt",
        "category": "whiteboard_diagram_prose",
        "lighting": "faint_ink_even",
        "angle": "straight",
        "notes": "French CNN memory prose + 3x3 filter coordinate diagram",
    },
    {
        "id": "06_wb_pooling",
        "split": "dev",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.24.17.jpeg",
        "seed_ref": "data/benchmark/ref_gemini_sample1.txt",
        "category": "whiteboard_matrix_prose",
        "lighting": "faint_blue_ink",
        "angle": "straight",
        "notes": "Max/Average pooling prose + 4x4 and 3x3 numeric matrices",
    },
    {
        "id": "07_wb_pytorch_code",
        "split": "dev",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.24.24.jpeg",
        "seed_ref": None,
        "category": "whiteboard_code",
        "lighting": "even",
        "angle": "angled_right",
        "notes": "PyTorch Conv2d code + red/black French annotations",
    },
    {
        "id": "08_wb_dpi_table",
        "split": "dev",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.25.41.jpeg",
        "seed_ref": None,
        "category": "whiteboard_2col_table",
        "lighting": "distant_dim",
        "angle": "straight_distant",
        "notes": "Distant board with background floor/wall, 2 columns, units/octets",
    },
    # --- HELD-OUT TEST SPLIT (6 images) ---
    {
        "id": "09_wb_rotation_closeup",
        "split": "test",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.25.49 (2).jpeg",
        "seed_ref": None,
        "category": "whiteboard_closeup_math",
        "lighting": "even_bright",
        "angle": "straight_closeup",
        "notes": "Close-up rotation matrix + crisp French heading and arithmetic",
    },
    {
        "id": "10_wb_outliers_prose",
        "split": "test",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.25.20.jpeg",
        "seed_ref": None,
        "category": "whiteboard_2col_prose",
        "lighting": "ceiling_glare",
        "angle": "angled_wide",
        "notes": "2-column IQR + outlier decision/justification French prose, black & red ink",
    },
    {
        "id": "11_wb_truncated_mean",
        "split": "test",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.25.48 (6).jpeg",
        "seed_ref": None,
        "category": "whiteboard_closeup_prose",
        "lighting": "even_closeup",
        "angle": "straight_closeup",
        "notes": "Close-up truncated mean exercise with French conclusion",
    },
    {
        "id": "12_wb_cosine_table",
        "split": "test",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.25.51 (5).jpeg",
        "seed_ref": None,
        "category": "whiteboard_2col_table",
        "lighting": "even",
        "angle": "straight",
        "notes": "2-column word frequency table + cosine similarity + French conclusion",
    },
    {
        "id": "13_wb_3col_gamma",
        "split": "test",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.25.48 (2).jpeg",
        "seed_ref": None,
        "category": "whiteboard_3col_mixed",
        "lighting": "even_distant",
        "angle": "straight",
        "notes": "3-column board with French prose, gamma formulas, and histogram table",
    },
    {
        "id": "14_wb_tfidf_faint",
        "split": "test",
        "source": "dataset/WhatsApp Image 2026-11-25 at 20.25.51 (6).jpeg",
        "seed_ref": None,
        "category": "whiteboard_2col_faint",
        "lighting": "faint_blue_glare",
        "angle": "straight",
        "notes": "2-column TF-IDF exercise with faint blue marker + black marker",
    },
]

GEMINI_GT_PROMPT = (
    "You are transcribing a handwritten classroom whiteboard or notebook page as ground truth for an OCR benchmark.\n"
    "Transcribe ALL visible handwritten content: headings, prose text, lists, code, tables, numbers, units, and math expressions.\n"
    "Rules:\n"
    "1. Output ONLY the exact transcribed content. NO intro sentence, NO markdown code blocks, NO $$ LaTeX wrappers, NO commentary.\n"
    "2. Read left-to-right, top-to-bottom. If the board is split into columns, transcribe the leftmost column completely first, then the next column.\n"
    "3. Keep French words, accents, numbers, and punctuation exact. For math/fractions/matrices, write clean readable plain Unicode lines (e.g. 'μ = Σxi / n', 'cos(X, Y) = ...', matrices row by row with spaces) rather than raw LaTeX commands.\n"
    "4. Do NOT invent or summarize text; transcribe faithfully."
)


def call_gemini_gt(image_path: Path) -> str:
    if not API_KEY:
        raise RuntimeError("GEMINI_API_KEY missing in environment/.env")
    img_bytes = image_path.read_bytes()
    b64_data = base64.b64encode(img_bytes).decode("utf-8")
    models = ["gemini-3.1-flash-lite", "gemini-flash-latest"]
    last_err = ""
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={API_KEY}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": GEMINI_GT_PROMPT},
                        {"inlineData": {"mimeType": "image/jpeg", "data": b64_data}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 4096},
        }
        try:
            print(f"  Calling Gemini ({model}) for {image_path.name}...", flush=True)
            resp = httpx.post(url, json=payload, timeout=45.0)
            if resp.status_code == 200:
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
            last_err = f"{resp.status_code}: {resp.text[:160]}"
            print(f"  {model} failed: {last_err}", flush=True)
            if resp.status_code == 429:
                raise RuntimeError(f"Rate limit 429 from Gemini: {last_err}")
        except httpx.HTTPError as e:
            last_err = str(e)
            print(f"  {model} HTTP error: {e}", flush=True)
    raise RuntimeError(f"All Gemini models failed for {image_path.name}: {last_err}")


def main() -> None:
    copy_only = "--copy-only" in sys.argv
    eval_root = Path("data/eval")
    for sub in ("dev", "test", "overlays/step1_baseline", "crops", "results"):
        (eval_root / sub).mkdir(parents=True, exist_ok=True)

    manifest = []
    for item in EVAL_ITEMS:
        src = Path(item["source"])
        if not src.exists():
            raise FileNotFoundError(f"Missing source image: {src}")

        split_dir = eval_root / item["split"]
        dst_img = split_dir / f"{item['id']}.jpg"
        dst_gt = split_dir / f"{item['id']}.txt"

        if not dst_img.exists():
            shutil.copy2(src, dst_img)

        gt_status = "agent_checked"
        if not dst_gt.exists():
            if item["seed_ref"] and Path(item["seed_ref"]).exists():
                dst_gt.write_text(Path(item["seed_ref"]).read_text(encoding="utf-8").strip() + "\n", encoding="utf-8")
                print(f"[SEEDED] {dst_gt}", flush=True)
            elif copy_only:
                gt_status = "pending_gt"
                print(f"[IMAGE ONLY] {dst_img}", flush=True)
            else:
                text = call_gemini_gt(dst_img)
                dst_gt.write_text(text.strip() + "\n", encoding="utf-8")
                gt_status = "gemini_draft_needs_check"
                print(f"[GEMINI] Saved draft GT to {dst_gt}", flush=True)
                time.sleep(1.0)
        else:
            print(f"[EXISTS] {dst_gt}", flush=True)

        manifest.append({
            "id": item["id"],
            "split": item["split"],
            "source_path": item["source"],
            "image_path": str(dst_img).replace("\\", "/"),
            "gt_path": str(dst_gt).replace("\\", "/"),
            "category": item["category"],
            "lighting": item["lighting"],
            "angle": item["angle"],
            "notes": item["notes"],
            "gt_verified": gt_status,
        })

    manifest_path = eval_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nManifest written to {manifest_path} ({len(manifest)} images).", flush=True)


if __name__ == "__main__":
    main()
