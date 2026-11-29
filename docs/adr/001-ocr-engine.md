# ADR 001 — Selection of OCR Engine: PaddleOCR (PP-OCR) & Custom Spatial Processing

- **Status:** Accepted (Updated per Supervisor Guidance)
- **Date:** 2026-11-21
- **Deciders:** Supervisor, Dev A, Dev B

## Context and Problem Statement
Initially, multimodal vision LLMs were considered for direct text/formula transcription from board images. However, following feedback from the project supervisor, **the project must strictly employ dedicated Computer Vision OCR models** rather than delegating low-level image extraction to end-to-end cloud LLM prompts. 

The student team is required to perform the core processing ("traitement"):
1. Whiteboard image preprocessing (CLAHE luminance equalization, adaptive thresholding, noise filtering).
2. Text detection and recognition using an open-source deep learning OCR model.
3. Custom spatial post-processing: bounding box geometry extraction, horizontal line clustering, left-to-right word ordering, formula detection, and confidence scoring.

## Considered Options
1. **PaddleOCR (PP-OCRv4 / PP-OCRv5) [Selected]:**
   - High-accuracy deep learning OCR with dedicated models for text detection (DBNet++) and recognition (SVTR).
   - Runs locally on standard CPU with zero cloud dependency.
   - Outputs fine-grained bounding boxes with confidence scores per word/phrase, enabling custom spatial line reconstruction.
2. **Tesseract OCR:**
   - Traditional OCR engine, highly sensitive to noise and poor on unconstrained handwriting.
3. **Multimodal Vision LLM:**
   - Reserved strictly for higher-level semantic understanding in Phase 5 (course summarization, pedagogical Q&A, and LaTeX formula polishing) rather than raw pixel OCR.

## Decision Outcome
**Selected: Local PaddleOCR with Custom Computer Vision Post-Processing Pipeline.**
- Concrete adapter implemented in `backend/app/infrastructure/ocr/paddle_ocr.py`.
- Adheres to `domain/ports/ocr.py` (`OcrEngine` protocol).
- Configuration: `OCR_ENGINE=paddleocr` in `.env`.

## Consequences
- **Pedagogical Alignment:** Fulfills academic criteria by demonstrating computer vision preprocessing, deep learning inference, and spatial post-processing algorithms.
- **Independence:** Operates fully offline without external API rate limits or network latency.
