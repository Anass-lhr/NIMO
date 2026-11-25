import base64
import os
import sys
from pathlib import Path

import cv2
import httpx
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY", "").strip("\"'")


def extract_with_gemini(
    image_path: Path,
    models_to_try: list[str] | None = None,
    rotate_cw: int = 0,
) -> str:
    if models_to_try is None:
        models_to_try = ["gemini-3.1-flash-lite", "gemini-flash-latest", "gemini-3.8-flash"]

    if rotate_cw in (90, 180, 270):
        img = cv2.imread(str(image_path))
        rot_map = {
            90: cv2.ROTATE_90_CLOCKWISE,
            180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE,
        }
        img = cv2.rotate(img, rot_map[rotate_cw])
        ok, buf = cv2.imencode(".jpg", img)
        if not ok:
            raise RuntimeError(f"Failed to encode rotated image: {image_path}")
        img_bytes = buf.tobytes()
    else:
        with open(image_path, "rb") as f:
            img_bytes = f.read()

    b64_data = base64.b64encode(img_bytes).decode("utf-8")
    mime_type = "image/jpeg"

    prompt = (
        "You are an expert OCR transcription system for university classroom whiteboards and handwritten notebooks.\n"
        "Carefully transcribe ALL visible content: headings, prose text, bullet/numbered lists, tables, numbers, and mathematical formulas.\n"
        "Rules:\n"
        "1. Output ONLY the exact transcribed content, with NO preamble, NO intro sentence, and NO commentary.\n"
        "2. Transcribe line by line from top to bottom, left to right (if there are distinct columns, transcribe the left column completely first, then the right column).\n"
        "3. Keep French accents and punctuation faithful to what is written. Keep plain numbers/units/prose as plain text, and represent pure math formulas/fractions cleanly.\n"
        "4. Separate distinct sections/paragraphs with a blank line."
    )

    last_err = ""
    for model in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {
                            "inlineData": {
                                "mimeType": mime_type,
                                "data": b64_data,
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 4096,
            },
        }
        try:
            print(f"Trying Gemini model: {model}...")
            resp = httpx.post(url, json=payload, timeout=45.0)
            if resp.status_code == 200:
                data = resp.json()
                print(f"Success with model {model}!")
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
            last_err = f"{resp.status_code}: {resp.text}"
            print(f"Model {model} failed: {last_err[:120]}")
        except Exception as e:
            last_err = str(e)
            print(f"Model {model} error: {e}")

    raise RuntimeError(f"All Gemini models failed: {last_err}")


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        img_path = Path(sys.argv[1])
        out_path = Path(sys.argv[2])
        rotate_cw = int(sys.argv[3]) if len(sys.argv) >= 4 else 0
    else:
        img_path = Path("dataset/WhatsApp Image 2026-11-25 at 20.24.11.jpeg")
        out_path = Path("data/benchmark/ref_gemini_sample0.txt")
        rotate_cw = 0

    print(f"Calling Gemini on {img_path} (rotate_cw={rotate_cw})...")
    text = extract_with_gemini(img_path, rotate_cw=rotate_cw)
    print("\n=== GEMINI REFERENCE EXTRACTION ===")
    print(text)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\nSaved reference to {out_path}")
