"""Extracts text and structured OCR lines from uploaded images, PDFs, DOCX, and text files."""

import io
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import cv2
import numpy as np
from pypdf import PdfReader

from app.application.dto import OcrLineDTO
from app.domain.errors import ValidationError
from app.domain.ports.ocr import OcrEngine
from app.domain.value_objects.board_image import BoardImage

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_TEXT_EXTS = {".txt", ".md", ".csv", ".py", ".json", ".tex", ".rst", ".log"}
_MAX_FILE_BYTES = 15 * 1024 * 1024


class MultiFormatAttachmentExtractor:
    """Implements AttachmentExtractor using OCR for images and parsers for PDF/DOCX/text."""

    def __init__(self, ocr_engine: OcrEngine):
        self._ocr_engine = ocr_engine

    def extract(
        self,
        *,
        filename: str,
        content_type: str,
        data: bytes,
    ) -> tuple[str, list[OcrLineDTO] | None]:
        if not data:
            raise ValidationError("Le fichier envoyé est vide")
        if len(data) > _MAX_FILE_BYTES:
            raise ValidationError("Le fichier dépasse la limite maximale de 15 Mo")

        ext = Path(filename or "fichier").suffix.lower()
        ctype = (content_type or "").lower()

        if ext in _IMAGE_EXTS or ctype.startswith("image/"):
            return self._extract_image(data)
        if ext == ".pdf" or ctype == "application/pdf":
            return self._extract_pdf(data), None
        if ext == ".docx" or "wordprocessingml" in ctype:
            return self._extract_docx(data), None
        if ext in _TEXT_EXTS or ctype.startswith("text/"):
            return self._extract_text(data), None

        raise ValidationError(
            f"Format de fichier non supporté ({ext or ctype or 'inconnu'}). "
            "Formats acceptés : images, PDF, DOCX, TXT, MD, CSV."
        )

    def _extract_image(self, data: bytes) -> tuple[str, list[OcrLineDTO] | None]:
        arr = np.frombuffer(data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValidationError("Impossible de décoder l'image envoyée")
        h, w = bgr.shape[:2]
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        jpeg_bytes = encoded.tobytes() if ok else data

        board_img = BoardImage(
            jpeg_bytes=jpeg_bytes,
            captured_at=datetime.now(),
            width=w,
            height=h,
            change_ratio=1.0,
        )
        ocr_res = self._ocr_engine.read(board_img)
        dtos = [
            OcrLineDTO(
                text=line.text,
                order_index=line.order_index,
                kind=str(line.kind),
                confidence=str(line.confidence),
            )
            for line in ocr_res.lines
        ]
        clean = (ocr_res.raw_text or "").strip()
        if not clean:
            raise ValidationError("Aucun texte détecté dans l'image envoyée")
        return clean, dtos

    @staticmethod
    def _extract_pdf(data: bytes) -> str:
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [page.extract_text() or "" for page in reader.pages]
        except Exception as exc:
            raise ValidationError(f"Impossible de lire le fichier PDF : {exc}") from exc

        text = "\n\n".join(p.strip() for p in pages if p.strip()).strip()
        if not text:
            raise ValidationError("Le PDF ne contient aucun texte extractible")
        return text

    @staticmethod
    def _extract_docx(data: bytes) -> str:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                xml_bytes = zf.read("word/document.xml")
            root = ElementTree.fromstring(xml_bytes)
        except Exception as exc:
            raise ValidationError(f"Impossible de lire le document DOCX : {exc}") from exc

        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paragraphs: list[str] = []
        for p in root.iter(f"{ns}p"):
            parts = [t.text for t in p.iter(f"{ns}t") if t.text]
            joined = "".join(parts).strip()
            if joined:
                paragraphs.append(joined)
        text = "\n".join(paragraphs).strip()
        if not text:
            raise ValidationError("Le document DOCX est vide")
        return text

    @staticmethod
    def _extract_text(data: bytes) -> str:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1", errors="replace")
        clean = text.strip()
        if not clean:
            raise ValidationError("Le fichier texte est vide")
        return clean
