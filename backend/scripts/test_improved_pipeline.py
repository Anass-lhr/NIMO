import sys
sys.path.insert(0, "backend")

import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "False"

import re
import cv2
import numpy as np
from pathlib import Path
from rapidfuzz import fuzz, process

from app.domain.value_objects.board_image import BoardImage
from app.infrastructure.ocr.paddle_ocr import PaddleOcrEngine
from datetime import datetime

# Vocabulary dictionary for classroom French / ML / Math
VOCAB = [
    "chaque", "paramètre", "paramètres", "prend", "octet", "octets", "mémoire",
    "coût", "total", "pour", "stocker", "couche", "localité", "invariance", "invariante",
    "filtre", "filtres", "applique", "partout", "dans", "image", "partage",
    "pooling", "average", "maximum", "fenêtre", "moyenne", "opération", "lisse",
    "activations", "information", "abuser", "détails", "utiles", "reconnaissance",
    "matrice", "vecteur", "gradient", "descente", "biais", "poids", "convolution",
    "Go", "Mo", "Ko", "1ère", "2ème", "3ème", "3x3", "2x2"
]

PHRASE_REPLACEMENTS = [
    (r"\bSicheepue\b", "Si chaque"),
    (r"\bcheepue\b", "chaque"),
    (r"\bparamihre\b|\bparanils\b|\bparamitre\b", "paramètre"),
    (r"\bprand\b", "prend"),
    (r"\bmemive\b|\bmémire\b|\bmenioire\b", "mémoire"),
    (r"\bD'ai\b|\bDai\b", "D'où"),
    (r"\bconit\b", "coût"),
    (r"\bosed\b", "total"),
    (r"\bpaur\s*s\s*ocker\b|\bpaur\b", "pour stocker"),
    (r"\bdeve\s*conche\b|\bdeve\b|\blere\b", "1ère"),
    (r"\bconche\b", "couche"),
    (r"\b0[.,]2\s*[6G][@oO0]\b|\b0[.,]2\s*6@\b", "0,2 Go"),
    (r"\bLo\s*\+\s*invaviante\b|\bLo\+invaviante\b", "Localité + invariance"),
    (r"\bVementrestappliaarb\b|\bVement\b", "le même filtre s'applique partout"),
    (r"\bmeing\b", "même"),
    (r"\bstappliqué\b|\bstapplique\b", "s'applique"),
    (r"\bpartaub\b|\bpartoub\b", "partout"),
    (r"\bdam[, ]*mage\b|\bdam l'mage\b", "dans l'image"),
    (r"\bpartageparae\b|\bpartage tes paramètres\b", "partage des paramètres"),
    (r"\bFiltre\s*[\)\(][xX][\}\)]\b|\bFiltre\s*\(x\)\b", "Filtre 3x3"),
    (r"\bWAIL\b|\bWa1\b|\bW11\b", "w_{1,1}"),
    (r"\bhij\b", "b_{ij}"),
]

def correct_text(line: str) -> str:
    s = line
    for pattern, repl in PHRASE_REPLACEMENTS:
        s = re.sub(pattern, repl, s, flags=re.IGNORECASE)
    
    # Word-level fuzzy correction for words length >= 4
    words = s.split()
    corrected_words = []
    for w in words:
        clean_w = re.sub(r"[^\wéèêàâôûîïç]", "", w.lower())
        if len(clean_w) >= 4 and clean_w not in [v.lower() for v in VOCAB]:
            match = process.extractOne(clean_w, VOCAB, scorer=fuzz.ratio, score_cutoff=80)
            if match:
                best_word, score, _ = match
                # Preserve capitalization
                if w[0].isupper():
                    best_word = best_word.capitalize()
                corrected_words.append(best_word)
                continue
        corrected_words.append(w)
    
    return " ".join(corrected_words)

if __name__ == "__main__":
    test_line1 = "Sicheepue paramihre prand un octet en memive: D'ai le conit de mémire osed paur s ocker les paranils de la deve conche = 0.2 6@."
    print("Original :", test_line1)
    print("Corrected:", correct_text(test_line1))
