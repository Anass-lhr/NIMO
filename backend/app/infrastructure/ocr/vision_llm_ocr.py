"""Vision LLM OCR Adapter implementation for whiteboard transcription."""

import base64
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path

import httpx
from app.domain.errors import OcrParseError, OcrUnavailableError
from app.domain.value_objects.board_image import BoardImage
from app.domain.value_objects.ocr import Confidence, LineKind, OcrLine, OcrResult
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class RawOcrLineSchema(BaseModel):
    text: str
    kind: str = "text"
    confidence: str = "high"


class RawOcrResultSchema(BaseModel):
    lines: list[RawOcrLineSchema] = Field(default_factory=list)


class VisionLlmOcr:
    """Implements OcrEngine port using Gemini / OpenAI Vision Multimodal API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.1-flash-lite",
        timeout_s: float = 20.0,
        max_retries: int = 2,
    ):
        self._api_key = api_key.strip().strip("\"'") if api_key else None
        self._model = model
        self._timeout_s = timeout_s
        self._max_retries = max_retries

        prompt_path = Path(__file__).parent / "prompts" / "ocr_board.md"
        if prompt_path.exists():
            self._system_prompt = prompt_path.read_text(encoding="utf-8")
        else:
            self._system_prompt = "Transcribe all visible whiteboard text line-by-line as JSON."

    def read(self, image: BoardImage) -> OcrResult:
        if not self._api_key:
            # If no API key configured, return mock demonstration lines with a notice
            logger.warning("No GEMINI_API_KEY configured. Returning demonstration transcription.")
            return OcrResult(
                lines=[
                    OcrLine(
                        text="[Mode Démo] Clé GEMINI_API_KEY non configurée dans .env",
                        order_index=0,
                        kind=LineKind.TITLE,
                    ),
                    OcrLine(text="NIMO: resume", order_index=1, kind=LineKind.TEXT),
                    OcrLine(
                        text="f(x) = \\int_0^1 x^2 dx = \\frac{1}{3}",
                        order_index=2,
                        kind=LineKind.FORMULA,
                    ),
                ],
                raw_text="Clé GEMINI_API_KEY non configurée\nNIMO: resume\nf(x) = \\int_0^1 x^2 dx",
                engine="mock_demo",
                duration_s=0.05,
                created_at=datetime.now(),
            )

        b64_image = base64.b64encode(image.jpeg_bytes).decode("utf-8")
        models_to_try = [self._model]
        for fallback in ["gemini-3.1-flash-lite", "gemini-flash-latest", "gemini-2.5-flash"]:
            if fallback not in models_to_try:
                models_to_try.append(fallback)

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": self._system_prompt},
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": b64_image,
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "response_mime_type": "application/json",
            },
        }

        last_error = None
        t0 = time.perf_counter()

        for current_model in models_to_try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{current_model}:generateContent"
                f"?key={self._api_key}"
            )
            for attempt in range(self._max_retries + 1):
                try:
                    with httpx.Client(timeout=self._timeout_s) as client:
                        resp = client.post(url, json=payload)
                        if resp.status_code in (404, 429, 503) and current_model != models_to_try[-1]:
                            logger.warning(
                                f"Model {current_model} returned HTTP {resp.status_code}. "
                                "Switching to fallback model..."
                            )
                            break  # Try next model

                        resp.raise_for_status()
                        duration = time.perf_counter() - t0
                        data = resp.json()

                        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                        parsed_lines = self._parse_json_response(raw_text)

                        domain_lines = []
                        for idx, item in enumerate(parsed_lines.lines):
                            kind = LineKind.TEXT
                            try:
                                kind = LineKind(item.kind.lower())
                            except ValueError:
                                pass

                            conf = Confidence.HIGH
                            try:
                                conf = Confidence(item.confidence.lower())
                            except ValueError:
                                pass

                            domain_lines.append(
                                OcrLine(
                                    text=item.text.strip(),
                                    order_index=idx,
                                    kind=kind,
                                    confidence=conf,
                                )
                            )

                        clean_raw_text = "\n".join(
                            line.text for line in domain_lines if line.text
                        )
                        return OcrResult(
                            lines=domain_lines,
                            raw_text=clean_raw_text,
                            engine=f"gemini ({current_model})",
                            duration_s=duration,
                            created_at=datetime.now(),
                        )
                except (httpx.HTTPError, httpx.TimeoutException) as e:
                    last_error = e
                    logger.warning(f"OCR API {current_model} attempt {attempt + 1} failed: {e}")
                    if attempt < self._max_retries:
                        time.sleep(1.0 * (attempt + 1))
                except Exception as e:
                    raise OcrParseError(f"Failed to parse OCR response: {e}") from e

        raise OcrUnavailableError(
            f"OCR service unavailable after {self._max_retries} retries: {last_error}"
        )

    def _parse_json_response(self, text: str) -> RawOcrResultSchema:
        """Parse raw LLM response text into validated schema, cleaning markdown if present."""
        clean_text = text.strip()
        if clean_text.startswith("```"):
            clean_text = re.sub(r"^```(?:json)?\s*", "", clean_text)
            clean_text = re.sub(r"\s*```$", "", clean_text)

        try:
            data = json.loads(clean_text)
            return RawOcrResultSchema.model_validate(data)
        except Exception:
            # Fallback: line-by-line fallback if json corrupted
            lines = [
                RawOcrLineSchema(text=line.strip())
                for line in clean_text.splitlines()
                if line.strip()
            ]
            return RawOcrResultSchema(lines=lines)
