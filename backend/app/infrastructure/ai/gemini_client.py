"""Gemini text generation client implementing LlmTextClient port."""

import json
import logging
import time

import httpx
from app.domain.errors import LlmError

logger = logging.getLogger(__name__)


class GeminiTextClient:
    """Calls Gemini generateContent REST API for text agents, with fallback models."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.1-flash-lite",
        timeout_s: float = 35.0,
        max_retries: int = 2,
    ):
        self._api_key = api_key.strip().strip("\"'") if api_key else None
        self._model = model
        self._timeout_s = timeout_s
        self._max_retries = max_retries

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        if not self._api_key:
            logger.warning("No GEMINI_API_KEY configured; returning offline demo agent response.")
            return self._offline_fallback(system_prompt, user_prompt)

        models_to_try = [self._model]
        for fallback in ["gemini-3.1-flash-lite", "gemini-flash-latest", "gemini-2.5-flash"]:
            if fallback not in models_to_try:
                models_to_try.append(fallback)

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": 4096,
            },
        }

        last_err: Exception | None = None
        for current_model in models_to_try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{current_model}:generateContent?key={self._api_key}"
            )
            for attempt in range(self._max_retries + 1):
                try:
                    with httpx.Client(timeout=self._timeout_s) as client:
                        resp = client.post(url, json=payload)
                        if resp.status_code in (404, 429, 503) and current_model != models_to_try[-1]:
                            logger.warning(
                                "Gemini text model %s returned HTTP %d; trying fallback...",
                                current_model,
                                resp.status_code,
                            )
                            break
                        resp.raise_for_status()
                        data = resp.json()
                        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
                except (httpx.HTTPError, httpx.TimeoutException, KeyError, IndexError) as exc:
                    last_err = exc
                    logger.warning(
                        "Gemini text call %s attempt %d failed: %s",
                        current_model,
                        attempt + 1,
                        exc,
                    )
                    if attempt < self._max_retries:
                        time.sleep(1.0 * (attempt + 1))

        raise LlmError(f"Service IA indisponible: {last_err}")

    @staticmethod
    def _offline_fallback(system_prompt: str, user_prompt: str) -> str:
        lower = system_prompt.lower()
        if "styleagent" in lower:
            draft = user_prompt.split("=== BROUILLON DE LA FICHE ===")[-1].strip()
            return json.dumps(
                {
                    "feedback": "Niveau pédagogique clair et adapté à la promotion cible (mode hors-ligne).",
                    "revised_markdown": draft,
                }
            )
        if "qaagent" in lower:
            styled = user_prompt.split("=== FICHE À VALIDER ===")[-1].strip()
            return json.dumps(
                {
                    "qa_notes": "Cohérence vérifiée avec le tableau (mode hors-ligne).",
                    "final_markdown": styled,
                }
            )
        if "summaryagent" in lower:
            board = user_prompt.split("=== TRANSCRIPTION DU TABLEAU ===")[-1].split("=== ÉCHANGES")[0].strip()
            return (
                "# Fiche de Séance\n\n"
                "## 1. Contenu du Tableau\n"
                f"{board or 'Aucun texte détecté sur le tableau.'}\n\n"
                "## 2. Points Clés\n"
                "- Configurez GEMINI_API_KEY dans `.env` pour activer la synthèse complète."
            )
        return (
            "[Mode hors-ligne — GEMINI_API_KEY non configurée]\n"
            "Votre message a bien été enregistré pour la séance."
        )
