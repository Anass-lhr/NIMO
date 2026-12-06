"""Structures raw OCR whiteboard extractions into semantic, RAG-ready sections."""

import re
import uuid
from dataclasses import dataclass, field
from typing import Sequence

from app.application.dto import OcrLineDTO

_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s+|(?:chapitre|partie|section|exercice|exo|td|tp|th[eé]or[eè]me|d[eé]finition|"
    r"propri[eé]t[eé]|probl[eè]me)\b|"
    r"(?:[IVXLCDM]+\.|[A-Z]\.|[0-9]+[\)\.])\s+\S)",
    re.IGNORECASE,
)
_NIMO_CMD_RE = re.compile(r"^nimo\s*:", re.IGNORECASE)
_CODE_RE = re.compile(
    r"^(?:def\s+|class\s+|import\s+|from\s+\S+\s+import|for\s+\w+\s+in|if\s+.*:|"
    r"SELECT\s+|CREATE\s+TABLE|return\s+|print\()",
    re.IGNORECASE,
)
_FORMULA_HINT_RE = re.compile(r"(\$.+\$|[=≈≤≥≠⇒⇔∑∫√∈∉∀∃±×÷^]|\\frac|\\sum|\\sqrt|\\begin)")
_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9_-]+")
_STOPWORDS = frozenset(
    {
        "dans",
        "pour",
        "avec",
        "sans",
        "sous",
        "entre",
        "vers",
        "chez",
        "mais",
        "donc",
        "alors",
        "ainsi",
        "comme",
        "cette",
        "cest",
        "sont",
        "etre",
        "être",
        "avoir",
        "fait",
        "plus",
        "moins",
        "tout",
        "tous",
        "toute",
        "toutes",
        "nous",
        "vous",
        "elle",
        "elles",
        "leur",
        "leurs",
        "exemple",
        "partie",
        "section",
        "tableau",
        "cours",
        "note",
        "notes",
    }
)


@dataclass
class StructuredBoardChunk:
    """Single semantic unit extracted from a whiteboard capture for vector storage."""

    title: str
    chunk_type: str
    body: str
    formulas: list[str] = field(default_factory=list)
    key_concepts: list[str] = field(default_factory=list)
    structured_markdown: str = ""
    embedding_text: str = ""
    chunk_index: int = 0


@dataclass
class StructuredBoardCapture:
    """Full structured representation of one whiteboard capture."""

    capture_id: str
    cleaned_markdown: str
    chunks: list[StructuredBoardChunk] = field(default_factory=list)


def _infer_kind(text: str) -> str:
    clean = text.strip()
    if not clean:
        return "text"
    if not clean.endswith(".") and _HEADING_RE.match(clean):
        return "title"
    letters = [ch for ch in clean if ch.isalpha()]
    if len(clean) <= 72 and len(letters) >= 4 and clean == clean.upper() and "=" not in clean:
        return "title"
    if _CODE_RE.match(clean):
        return "code"
    if _FORMULA_HINT_RE.search(clean):
        if "$" in clean or "\\" in clean:
            return "formula"
        prose_words = [w for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{4,}", clean)]
        if len(prose_words) <= 3:
            return "formula"
    return "text"


def _clean_heading(text: str) -> str:
    stripped = re.sub(r"^#{1,6}\s*", "", text.strip())
    return stripped[:120] if stripped else "Contenu du tableau"


def _classify_chunk_type(title: str, kinds: list[str], formulas: list[str]) -> str:
    lower_title = title.lower()
    if any(k in lower_title for k in ("exercice", "exo", "td", "tp", "question", "problème", "application")):
        return "exercise"
    if any(k in lower_title for k in ("définition", "definition", "théorème", "theoreme", "propriété", "propriete")):
        return "definition"
    if "code" in kinds:
        return "code"
    if formulas or (kinds and kinds.count("formula") >= max(1, len(kinds) // 2)):
        return "formula"
    return "section"


def _extract_key_concepts(text: str, limit: int = 6) -> list[str]:
    seen: set[str] = set()
    concepts: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        low = tok.lower()
        if len(low) < 4 or low.isdigit() or low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        concepts.append(tok)
        if len(concepts) >= limit:
            break
    return concepts


def _split_long_lines(items: list[tuple[str, str]], max_chars: int = 900) -> list[list[tuple[str, str]]]:
    groups: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    current_len = 0

    for text, kind in items:
        if current and current_len + len(text) + 1 > max_chars:
            groups.append(current)
            current = [(text, kind)]
            current_len = len(text)
        else:
            current.append((text, kind))
            current_len += len(text) + 1

    if current:
        groups.append(current)
    return groups


def _finalize_chunk(
    *,
    title: str,
    items: list[tuple[str, str]],
    chunk_index: int,
) -> StructuredBoardChunk:
    clean_title = _clean_heading(title)
    kinds = [kind for _, kind in items]
    formulas: list[str] = []
    seen_formulas: set[str] = set()
    body_lines: list[str] = []

    for text, kind in items:
        body_lines.append(text)
        if kind == "formula" and text not in seen_formulas:
            seen_formulas.add(text)
            formulas.append(text)

    body = "\n".join(body_lines).strip()
    chunk_type = _classify_chunk_type(clean_title, kinds, formulas)
    concepts = _extract_key_concepts(f"{clean_title}\n{body}")

    md_parts = [f"### {clean_title}"]
    if body:
        md_parts.append(body)
    structured_markdown = "\n".join(md_parts)

    emb_parts = [f"Section: {clean_title}", f"Type: {chunk_type}"]
    if concepts:
        emb_parts.append(f"Concepts: {', '.join(concepts)}")
    if formulas:
        emb_parts.append("Formules: " + " | ".join(formulas))
    if body:
        emb_parts.append(body)
    embedding_text = "\n".join(emb_parts)

    return StructuredBoardChunk(
        title=clean_title,
        chunk_type=chunk_type,
        body=body,
        formulas=formulas,
        key_concepts=concepts,
        structured_markdown=structured_markdown,
        embedding_text=embedding_text,
        chunk_index=chunk_index,
    )


class BoardStructurer:
    """Transforms raw whiteboard OCR output into clean semantic chunks with metadata."""

    @classmethod
    def structure(
        cls,
        raw_text: str,
        *,
        lines: Sequence[OcrLineDTO] | None = None,
        capture_id: str | None = None,
    ) -> StructuredBoardCapture:
        cid = capture_id or uuid.uuid4().hex[:12]

        parsed_lines: list[tuple[str, str]] = []
        if lines:
            for item in sorted(lines, key=lambda x: x.order_index):
                txt = (item.text or "").strip()
                if not txt or _NIMO_CMD_RE.match(txt):
                    continue
                kind = str(item.kind or "").lower() or _infer_kind(txt)
                parsed_lines.append((txt, kind))
        else:
            for raw_line in (raw_text or "").splitlines():
                txt = raw_line.strip()
                if not txt or _NIMO_CMD_RE.match(txt):
                    continue
                parsed_lines.append((txt, _infer_kind(txt)))

        if not parsed_lines:
            return StructuredBoardCapture(capture_id=cid, cleaned_markdown="", chunks=[])

        sections: list[tuple[str, list[tuple[str, str]]]] = []
        current_title: str | None = None
        current_items: list[tuple[str, str]] = []

        for txt, kind in parsed_lines:
            if kind == "title":
                if current_items:
                    sections.append((current_title or "Notes du tableau", current_items))
                    current_items = []
                elif current_title is not None:
                    sections.append((current_title, [(current_title, "title")]))
                current_title = _clean_heading(txt)
            else:
                if current_title is None:
                    current_title = "Notes du tableau"
                current_items.append((txt, kind))

        if current_items:
            sections.append((current_title or "Notes du tableau", current_items))
        elif current_title is not None:
            sections.append((current_title, [(current_title, "title")]))

        chunks: list[StructuredBoardChunk] = []
        idx = 0
        for sec_title, sec_items in sections:
            split_groups = _split_long_lines(sec_items, max_chars=900)
            total_parts = len(split_groups)
            for part_i, group in enumerate(split_groups):
                part_title = sec_title if total_parts == 1 else f"{sec_title} ({part_i + 1}/{total_parts})"
                chunks.append(_finalize_chunk(title=part_title, items=group, chunk_index=idx))
                idx += 1

        cleaned_markdown = "\n\n".join(c.structured_markdown for c in chunks if c.structured_markdown)
        return StructuredBoardCapture(
            capture_id=cid,
            cleaned_markdown=cleaned_markdown,
            chunks=chunks,
        )
