# NIMO Startup Script for Windows PowerShell

$ErrorActionPreference = "Stop"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " NIMO - Assistant Pédagogique Intelligent Multimodal" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Check Python virtual environment
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "[*] Creating Python virtual environment..." -ForegroundColor Yellow
    python -m venv .venv
}

# 2. Check if .env exists
if (-not (Test-Path ".\.env")) {
    Write-Host "[*] Creating default .env from .env.example..." -ForegroundColor Yellow
    Copy-Item .env.example .env
}

# 3. Create required runtime data folders
New-Item -ItemType Directory -Path "data/pdf", "data/audio", "data/debug" -Force | Out-Null

Write-Host "[+] Starting NIMO FastAPI Backend on http://localhost:8000 ..." -ForegroundColor Green
Write-Host "[i] Press CTRL+C to stop the server." -ForegroundColor Gray

# Restrict reload watching to backend/app so it doesn't watch .venv, .git, or data/
& ".\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload --reload-dir backend/app --app-dir backend
