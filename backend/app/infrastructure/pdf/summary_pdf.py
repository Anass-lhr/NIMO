"""ReportLab PDF exporter for validated student study summaries."""

import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

_BOLD_ITALIC_RE = re.compile(r"\*\*\*(.+?)\*\*\*")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_CODE_RE = re.compile(r"`([^`]+)`")
_ORDERED_RE = re.compile(r"^(\d+[\.\)])\s+(.*)$")


def format_inline_markdown(text: str) -> str:
    """Escape XML chars then convert inline Markdown (**bold**, *italic*, `code`) for ReportLab."""
    clean = (text or "").replace("$$", "").replace("$", "")
    escaped = escape(clean)

    code_tokens: list[str] = []

    def _stash_code(match: re.Match) -> str:
        idx = len(code_tokens)
        code_tokens.append(f'<font name="Courier">{match.group(1)}</font>')
        return f"\x00CODE{idx}\x00"

    escaped = _CODE_RE.sub(_stash_code, escaped)
    escaped = _BOLD_ITALIC_RE.sub(r"<b><i>\1</i></b>", escaped)
    escaped = _BOLD_RE.sub(r"<b>\1</b>", escaped)
    escaped = _ITALIC_RE.sub(r"<i>\1</i>", escaped)

    for idx, snippet in enumerate(code_tokens):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", snippet)
    return escaped


class ReportLabPdfExporter:
    """Implements PdfExporter port to produce clean A4 study summary PDFs."""

    def __init__(self, output_dir: Path):
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def export_summary(
        self,
        seance_id: int,
        title: str,
        class_label: str,
        markdown_content: str,
    ) -> str:
        out_path = self._output_dir / f"seance_{seance_id}_fiche.pdf"

        styles = getSampleStyleSheet()
        h1_style = ParagraphStyle(
            "NimoH1",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=8,
            spaceAfter=4,
        )
        h2_style = ParagraphStyle(
            "NimoH2",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor("#1E40AF"),
            spaceBefore=7,
            spaceAfter=3,
        )
        body_style = ParagraphStyle(
            "NimoBody",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=4,
        )
        bullet_style = ParagraphStyle(
            "NimoBullet",
            parent=body_style,
            leftIndent=14,
            firstLineIndent=-8,
            spaceAfter=3,
        )
        banner_title = ParagraphStyle(
            "BannerTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=colors.white,
        )
        banner_sub = ParagraphStyle(
            "BannerSub",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#E2E8F0"),
        )

        story = []
        banner = Table(
            [
                [Paragraph(escape(title), banner_title)],
                [Paragraph(f"NIMO — Fiche de cours validée | {escape(class_label)}", banner_sub)],
            ],
            colWidths=[174 * mm],
        )
        banner.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1E3A8A")),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        story.append(banner)
        story.append(Spacer(1, 5 * mm))

        for raw_line in (markdown_content or "").splitlines():
            line = raw_line.strip()
            if not line:
                story.append(Spacer(1, 2.5 * mm))
                continue
            if line in ("---", "***", "___"):
                story.append(Spacer(1, 2 * mm))
                story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#CBD5E1")))
                story.append(Spacer(1, 2 * mm))
                continue
            if line.startswith("```"):
                continue
            if line.startswith("#### "):
                story.append(Paragraph(format_inline_markdown(line[5:].strip()), h2_style))
            elif line.startswith("### "):
                story.append(Paragraph(format_inline_markdown(line[4:].strip()), h2_style))
            elif line.startswith("## "):
                story.append(Paragraph(format_inline_markdown(line[3:].strip()), h2_style))
            elif line.startswith("# "):
                story.append(Paragraph(format_inline_markdown(line[2:].strip()), h1_style))
            elif line.startswith("- ") or line.startswith("* "):
                story.append(Paragraph(f"• {format_inline_markdown(line[2:].strip())}", bullet_style))
            else:
                ordered = _ORDERED_RE.match(line)
                if ordered:
                    story.append(
                        Paragraph(
                            f"<b>{escape(ordered.group(1))}</b> {format_inline_markdown(ordered.group(2).strip())}",
                            bullet_style,
                        )
                    )
                else:
                    story.append(Paragraph(format_inline_markdown(line), body_style))

        doc = SimpleDocTemplate(
            str(out_path),
            pagesize=A4,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm,
        )
        doc.build(story)
        return str(out_path)
