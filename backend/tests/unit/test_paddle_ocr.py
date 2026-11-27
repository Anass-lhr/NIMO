"""Unit tests for PaddleOcrEngine custom post-processing, line clustering, and math normalization."""

from app.domain.value_objects.ocr import Confidence, LineKind
from app.infrastructure.ocr.paddle_ocr import PaddleOcrEngine


def test_paddle_ocr_spatial_clustering_and_sorting():
    engine = PaddleOcrEngine()

    # Simulated raw detections from PaddleOCR: [ [ [box, (text, score)], ... ] ]
    # Two words on line 1 (y around 100), one formula on line 2 (y around 250), one title at top (y around 30)
    raw_results = [
        [
            # Line 1: Word 2 (x=160..250, y=100..130)
            ([[160, 100], [250, 100], [250, 130], [160, 130]], ("graphes", 0.95)),
            # Line 2: Formula (x=50..300, y=250..280)
            ([[50, 250], [300, 250], [300, 280], [50, 280]], ("f(x) = x^2 + 1", 0.92)),
            # Line 0 (top): Title (x=50..350, y=20..60)
            ([[50, 20], [350, 20], [350, 60], [50, 60]], ("CHAPITRE 1", 0.98)),
            # Line 1: Word 1 (x=50..150, y=100..130)
            ([[50, 100], [150, 100], [150, 130], [50, 130]], ("Les", 0.91)),
        ]
    ]

    domain_lines = engine._process_detections(raw_results)

    assert len(domain_lines) == 3

    # 1. Line 0 should be the title at the top
    assert domain_lines[0].text == "CHAPITRE 1"
    assert domain_lines[0].kind == LineKind.TITLE
    assert domain_lines[0].confidence == Confidence.HIGH

    # 2. Line 1 should be "Les graphes" sorted left-to-right
    assert domain_lines[1].text == "Les graphes"
    assert domain_lines[1].kind == LineKind.TEXT

    # 3. Line 2 should be the formula
    assert "f(x) = x^{2} + 1" in domain_lines[2].text or "f(x) = x^2 + 1" in domain_lines[2].text
    assert domain_lines[2].kind == LineKind.FORMULA


def test_paddle_ocr_classification_rules():
    engine = PaddleOcrEngine()

    assert engine._classify_line("NIMO: resume", 20) == LineKind.TEXT
    assert engine._classify_line("- Premier point", 20) == LineKind.LIST_ITEM
    assert engine._classify_line("• Deuxieme element", 20) == LineKind.LIST_ITEM
    assert engine._classify_line("O(V + E)", 25) == LineKind.FORMULA
    assert engine._classify_line("x = y + 5", 25) == LineKind.FORMULA
    assert engine._classify_line("Chapitre 2 : Arbres", 30) == LineKind.TITLE
    assert engine._classify_line("Texte normal de cours", 20) == LineKind.TEXT


def test_paddle_ocr_math_formula_normalization():
    engine = PaddleOcrEngine()

    # 1. OCR misread tilde into caret: x~2 -> x^{2}
    norm1 = engine._normalize_math_formula("f(x) = x~2 + 1")
    assert "x^{2}" in norm1

    # 2. Omitted exponent on variables: x2 -> x^{2}, y2 -> y^{2}
    norm2 = engine._normalize_math_formula("x2 + y2 = r2")
    assert norm2 == "x^{2} + y^{2} = r^{2}"

    # 3. Greek letter & discriminant formula
    norm3 = engine._normalize_math_formula("Δ = b2 - 4ac")
    assert "\\Delta" in norm3
    assert "b^{2}" in norm3

    # 4. Square roots
    norm4 = engine._normalize_math_formula("sqrt(x + 1)")
    assert norm4 == "\\sqrt{x + 1}"

    # 5. Inequalities
    norm5 = engine._normalize_math_formula("x <= 10")
    assert "\\le" in norm5

    # 6. Subscripts
    norm6 = engine._normalize_math_formula("u _ n + 1")
    assert "u_{n}" in norm6


def test_paddle_ocr_filters_camera_osd_and_noise():
    engine = PaddleOcrEngine()

    # Should filter IP Webcam timestamp overlays
    assert engine._is_camera_osd_or_noise("2026-11-24 22:50:12", (100, 100, 200, 30), 1920, 1080) is True
    # Should filter IP addresses & ports
    assert engine._is_camera_osd_or_noise("192.168.0.180:8080", (100, 100, 200, 30), 1920, 1080) is True
    # Should filter FPS/battery metrics
    assert engine._is_camera_osd_or_noise("25.0 fps", (100, 100, 100, 20), 1920, 1080) is True
    # Should filter isolated punctuation/single digits
    assert engine._is_camera_osd_or_noise(".", (100, 100, 10, 10), 1920, 1080) is True
    assert engine._is_camera_osd_or_noise("7", (100, 100, 10, 10), 1920, 1080) is True

    # Should NOT filter genuine math or text
    assert engine._is_camera_osd_or_noise("f(x) = 2x + 1", (100, 100, 200, 30), 1920, 1080) is False
    assert engine._is_camera_osd_or_noise("2 + 3 = 5", (100, 100, 150, 30), 1920, 1080) is False
    assert engine._is_camera_osd_or_noise("Introduction au cours", (100, 100, 300, 30), 1920, 1080) is False


def test_paddle_ocr_empty_results():
    engine = PaddleOcrEngine()
    assert engine._process_detections([]) == []
    assert engine._process_detections([[]]) == []


def test_paddle_ocr_prose_with_numbers_not_classified_as_formula():
    engine = PaddleOcrEngine()

    assert (
        engine._classify_line(
            "1) Quelle est la taille en pouces pour 200 dpi = 2000x3000 ?",
            24,
        )
        == LineKind.LIST_ITEM
    )
    assert (
        engine._classify_line(
            "300 dpi | 7,87 x 300 = 2361 ; 25,4/100 = 0,254 mm",
            24,
        )
        == LineKind.TEXT
    )
    assert (
        engine._classify_line(
            "D'où le coût de mémoire total pour stocker les paramètres",
            24,
        )
        == LineKind.TEXT
    )


def test_paddle_ocr_two_column_separation_and_raw_text():
    engine = PaddleOcrEngine()

    raw_results = [
        [
            # Left column (x=50..450)
            ([[50, 50], [450, 50], [450, 80], [50, 80]], ("Partie 1 : Gauche", 0.95)),
            ([[50, 120], [450, 120], [450, 150], [50, 150]], ("Premiere ligne", 0.94)),
            ([[50, 190], [450, 190], [450, 220], [50, 220]], ("Deuxieme ligne", 0.93)),
            # Right column (x=1000..1500) at matching y coordinates
            ([[1000, 50], [1500, 50], [1500, 80], [1000, 80]], ("Partie 2 : Droite", 0.95)),
            ([[1000, 120], [1500, 120], [1500, 150], [1000, 150]], ("Troisieme ligne", 0.94)),
            ([[1000, 190], [1500, 190], [1500, 220], [1000, 220]], ("Quatrieme ligne", 0.92)),
        ]
    ]

    lines, raw_text = engine._process_detections_with_layout(
        raw_results, image_width=1600, image_height=400
    )

    assert len(lines) == 6
    assert [l.text for l in lines] == [
        "Partie 1 : Gauche",
        "Premiere ligne",
        "Deuxieme ligne",
        "Partie 2 : Droite",
        "Troisieme ligne",
        "Quatrieme ligne",
    ]
    assert "\n\nPartie 2 : Droite" in raw_text


def test_paddle_ocr_clean_ocr_text_preserves_french_and_strips_cjk():
    engine = PaddleOcrEngine(lang="fr")

    cleaned = engine._clean_ocr_text("TD-06（Partie 1）： μ = 7,87；Z → -0,22 人")
    assert "人" not in cleaned
    assert "(Partie 1):" in cleaned
    assert "μ = 7,87; Z → -0,22" in cleaned
    assert "TD-06" in cleaned
