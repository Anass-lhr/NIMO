# NIMO — Intelligent Multimodal Classroom Assistant

> **Project:** Conception et développement d'un assistant pédagogique intelligent multimodal  
> **Course:** PFA 5IAD G2 — EMSI  
> **Architecture:** Modular Monolith (FastAPI + Clean Architecture + React)

---

## 1. Overview
NIMO is a multimodal classroom assistant that monitors a physical whiteboard through a camera, digitizes teacher notes in near-real-time without per-frame OCR waste, isolates written instructions (`NIMO: résume`, `NIMO: pdf`, `NIMO: explique ...`), and provides on-screen and spoken responses.

---

## 2. Quick Start

### Prerequisites
- Python 3.11+
- Node.js 20+ & npm
- A connected USB webcam or smartphone running an IP camera app (DroidCam, Iriun, or IP Webcam)

### Setup & Run

1. **Setup Python environment:**
   ```powershell
   cd nimo
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Setup Frontend:**
   ```powershell
   cd frontend
   npm install
   ```

3. **Configure Environment:**
   Copy `.env.example` to `.env` and fill your API keys and camera settings:
   ```powershell
   cp .env.example .env
   ```

4. **Run the Application:**
   ```powershell
   .\run.ps1
   ```

---

## 3. Project Structure
```
nimo/
├── docs/                 # Architecture Decision Records (ADRs), guides, reports
├── backend/
│   ├── app/
│   │   ├── domain/       # Pure business logic (entities, value objects, ports)
│   │   ├── application/  # Use cases, pipeline runner, command dispatcher
│   │   ├── infrastructure/ # OpenCV vision, OCR, LLM, TTS, PDF, database
│   │   └── presentation/ # FastAPI REST, WebSockets, MJPEG streaming
│   ├── tests/            # Unit, integration, e2e, and architecture rule tests
│   └── scripts/          # Diagnostic and benchmark tools (camera_probe, ocr_bakeoff)
├── frontend/             # React + Vite web dashboard (Teacher & Student views)
└── data/                 # SQLite database, generated PDFs, and audio clips
```

---

## 4. Architecture Rules
- Clean Architecture with Dependency Inversion: `presentation → application → domain ← infrastructure`.
- `domain/` contains **strictly standard library Python**; third-party packages like OpenCV, FastAPI, and SQLAlchemy are never imported outside `infrastructure/` and `presentation/`.
- Enforced automatically via `backend/tests/test_architecture.py`.
