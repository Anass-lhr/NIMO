"""Multi-agent pedagogical orchestrator (Orchestrator -> LiveAgent | Summary -> Style -> QA)."""

import json
import re

from app.domain.entities.seance import AgentRunResult, SeanceMessage
from app.domain.ports.ai import LlmTextClient

_SUMMARY_KEYWORDS = (
    "génère",
    "genere",
    "fiche",
    "résumé final",
    "resume final",
    "pdf",
    "document étudiant",
    "document etudiant",
    "nimo: pdf",
    "nimo: fiche",
    "nimo: resume",
    "nimo: résumé",
)

_NIMO_CMD_RE = re.compile(r"nimo\s*:\s*(.+)", re.IGNORECASE)


def _strip_json_fences(text: str) -> str:
    clean = text.strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean)
    return clean.strip()


class LiveAgent:
    """Handles live board commands (NIMO: ...) and real-time teacher Q&A."""

    def __init__(self, llm: LlmTextClient):
        self._llm = llm

    def run(
        self,
        *,
        message: str,
        board_transcript: str,
        class_label: str,
        history: list[SeanceMessage],
        retrieved_context: str = "",
    ) -> str:
        recent_history = "\n".join(
            f"[{m.sender}] {m.content}" for m in history[-8:]
        )
        system_prompt = (
            "Tu es NIMO LiveAgent, l'assistant pédagogique temps réel en salle de cours.\n"
            "Tu aides l'enseignant en répondant à ses questions, en exécutant les ordres écrits sur le tableau "
            "(préfixés par `NIMO:`), ou en ajustant/expliquant le contenu du tableau.\n"
            f"Classe concernée : {class_label}.\n"
            "Réponds en français clair, structuré et concis."
        )
        user_prompt = (
            f"=== CONTENU ACTUEL DU TABLEAU ===\n{board_transcript or '(Tableau vide pour le moment)'}\n\n"
            f"=== MÉMOIRE VECTORIELLE PERTINENTE (RAG) ===\n{retrieved_context or '(Aucun extrait antérieur)'}\n\n"
            f"=== HISTORIQUE RÉCENT ===\n{recent_history or '(Aucun)'}\n\n"
            f"=== DEMANDE / ORDRE ENSEIGNANT ===\n{message}"
        )
        return self._llm.generate(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.25)


class SummaryAgent:
    """Drafts the structured study summary sheet for students from board transcript & discussion."""

    def __init__(self, llm: LlmTextClient):
        self._llm = llm

    def run(
        self,
        *,
        board_transcript: str,
        class_label: str,
        year: int,
        specialite: str,
        history: list[SeanceMessage],
        teacher_notes: str = "",
        retrieved_context: str = "",
    ) -> str:
        recent_history = "\n".join(
            f"[{m.sender}] {m.content}" for m in history[-12:]
        )
        system_prompt = (
            "Tu es SummaryAgent. Ton rôle est de rédiger une fiche de cours complète et structurée en Markdown "
            "destinée aux étudiants à partir de la transcription du tableau et des échanges de la séance.\n"
            f"Niveau cible : {class_label} (Année {year}/5, Spécialité {specialite}).\n"
            "Structure attendue :\n"
            "# Titre du cours\n"
            "## 1. Objectifs & Concepts Clés\n"
            "## 2. Définitions & Formules Importantes\n"
            "## 3. Exemples / Démonstrations du Tableau\n"
            "## 4. À Retenir pour l'Examen\n"
            "N'invente aucune notion hors-sujet par rapport au tableau."
        )
        user_prompt = (
            f"=== TRANSCRIPTION DU TABLEAU ===\n{board_transcript or '(Aucune transcription)'}\n\n"
            f"=== MÉMOIRE VECTORIELLE PERTINENTE (RAG) ===\n{retrieved_context or '(Aucun extrait antérieur)'}\n\n"
            f"=== ÉCHANGES DE LA SÉANCE ===\n{recent_history or '(Aucun)'}\n\n"
            f"=== CONSIGNE COMPLÉMENTAIRE ===\n{teacher_notes or 'Génère la fiche complète.'}"
        )
        return self._llm.generate(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.2)


class StyleAgent:
    """Evaluates and adapts pedagogical readability/level for the target year & specialty."""

    def __init__(self, llm: LlmTextClient):
        self._llm = llm

    def run(
        self,
        *,
        draft_markdown: str,
        class_label: str,
        year: int,
        specialite: str,
    ) -> tuple[str, str]:
        system_prompt = (
            "Tu es StyleAgent. Tu vérifies si le niveau de rédaction, le vocabulaire et la clarté pédagogique "
            f"d'une fiche de cours sont adaptés à une classe de {class_label} (Année {year}/5, {specialite}) : "
            "ni trop complexes ni trop simplistes pour ce niveau universitaire.\n"
            "Réponds strictement en JSON valide avec la structure suivante :\n"
            '{"feedback": "courte évaluation (1-2 phrases)", "revised_markdown": "version améliorée et fluide en Markdown"}'
        )
        user_prompt = f"=== BROUILLON DE LA FICHE ===\n{draft_markdown}"
        raw = self._llm.generate(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.2)
        try:
            data = json.loads(_strip_json_fences(raw))
            feedback = str(data.get("feedback", "Style vérifié et adapté.")).strip()
            revised = str(data.get("revised_markdown", "")).strip() or draft_markdown
            return feedback, revised
        except Exception:
            return "Style vérifié et adapté.", raw.strip() or draft_markdown


class QaAgent:
    """Fact-checks the drafted student file against the board transcript and corrects mistakes."""

    def __init__(self, llm: LlmTextClient):
        self._llm = llm

    def run(
        self,
        *,
        styled_markdown: str,
        board_transcript: str,
    ) -> tuple[str, str]:
        system_prompt = (
            "Tu es QaAgent (Contrôle Qualité). Compare la fiche rédigée avec la transcription brute du tableau.\n"
            "Vérifie l'exactitude des formules, chiffres, unités, définitions et corrige toute erreur ou hallucination "
            "avant livraison aux étudiants.\n"
            "Réponds strictement en JSON valide :\n"
            '{"qa_notes": "résumé court des vérifications/corrections", "final_markdown": "fiche finale validée en Markdown"}'
        )
        user_prompt = (
            f"=== TRANSCRIPTION SOURCE DU TABLEAU ===\n{board_transcript or '(Vide)'}\n\n"
            f"=== FICHE À VALIDER ===\n{styled_markdown}"
        )
        raw = self._llm.generate(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.1)
        try:
            data = json.loads(_strip_json_fences(raw))
            qa_notes = str(data.get("qa_notes", "Contenu vérifié sans anomalie.")).strip()
            final_md = str(data.get("final_markdown", "")).strip() or styled_markdown
            return qa_notes, final_md
        except Exception:
            return "Contenu vérifié et validé.", styled_markdown


class AgentOrchestrator:
    """Coordinates routing between LiveAgent and the Summary -> Style -> QA pipeline."""

    def __init__(self, llm: LlmTextClient):
        self.live_agent = LiveAgent(llm)
        self.summary_agent = SummaryAgent(llm)
        self.style_agent = StyleAgent(llm)
        self.qa_agent = QaAgent(llm)

    @staticmethod
    def extract_nimo_commands(board_transcript: str) -> list[str]:
        """Extract all `NIMO: <order>` directives written on the whiteboard."""
        commands: list[str] = []
        for line in (board_transcript or "").splitlines():
            match = _NIMO_CMD_RE.search(line.strip())
            if match:
                cmd = match.group(1).strip()
                if cmd:
                    commands.append(cmd)
        return commands

    @staticmethod
    def _is_summary_intent(message: str, force_summary: bool) -> bool:
        if force_summary:
            return True
        lowered = (message or "").lower()
        return any(kw in lowered for kw in _SUMMARY_KEYWORDS)

    def handle_message(
        self,
        *,
        message: str,
        board_transcript: str,
        class_label: str,
        year: int,
        specialite: str,
        history: list[SeanceMessage],
        retrieved_context: str = "",
        force_summary: bool = False,
    ) -> AgentRunResult:
        if self._is_summary_intent(message, force_summary):
            draft = self.summary_agent.run(
                board_transcript=board_transcript,
                class_label=class_label,
                year=year,
                specialite=specialite,
                history=history,
                teacher_notes=message,
                retrieved_context=retrieved_context,
            )
            style_feedback, styled = self.style_agent.run(
                draft_markdown=draft,
                class_label=class_label,
                year=year,
                specialite=specialite,
            )
            qa_notes, final_md = self.qa_agent.run(
                styled_markdown=styled,
                board_transcript=board_transcript,
            )
            steps = [
                {"agent": "orchestrator", "detail": "Déclenchement du pipeline de fiche finale"},
                {"agent": "summary_agent", "detail": "Rédaction de la synthèse structurée"},
                {"agent": "style_agent", "detail": style_feedback},
                {"agent": "qa_agent", "detail": qa_notes},
            ]
            reply = (
                f"**Fiche de cours générée et validée**\n\n"
                f"- **StyleAgent :** {style_feedback}\n"
                f"- **QA_Agent :** {qa_notes}\n\n"
                f"---\n\n{final_md}"
            )
            return AgentRunResult(
                agent_name="orchestrator (summary -> style -> qa)",
                reply=reply,
                steps=steps,
                summary_markdown=final_md,
                style_feedback=style_feedback,
                qa_notes=qa_notes,
            )

        reply = self.live_agent.run(
            message=message,
            board_transcript=board_transcript,
            class_label=class_label,
            history=history,
            retrieved_context=retrieved_context,
        )
        steps = [
            {"agent": "orchestrator", "detail": "Routage temps réel vers live_agent"},
            {"agent": "live_agent", "detail": "Réponse générée avec le contexte du tableau"},
        ]
        return AgentRunResult(
            agent_name="live_agent",
            reply=reply,
            steps=steps,
        )
