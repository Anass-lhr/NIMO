import sys
sys.path.insert(0, "backend")

import cv2
import numpy as np
from pathlib import Path
from paddleocr import PaddleOCR
import os

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "False"

def enhance_whiteboard(img_bgr: np.ndarray) -> np.ndarray:
    """Enhance marker ink contrast on classroom whiteboards."""
    # Convert to YCrCb or LAB
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Estimate background illumination using morphological close
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    bg = cv2.morphologyEx(l, cv2.MORPH_DILATE, kernel)
    bg = cv2.GaussianBlur(bg, (25, 25), 0)
    
    # Subtract background to normalize lighting across the board
    diff = cv2.subtract(bg, l)
    diff = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    # Invert back so text is dark on white background
    enhanced_l = cv2.bitwise_not(diff)
    
    # Mild unsharp mask to make faded marker edges crisp
    gaussian = cv2.GaussianBlur(enhanced_l, (0, 0), 2.0)
    unsharp = cv2.addWeighted(enhanced_l, 1.5, gaussian, -0.5, 0)
    
    enhanced = cv2.merge((unsharp, a, b))
    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    return enhanced_bgr

if __name__ == "__main__":
    img_path = Path("dataset/WhatsApp Image 2026-11-25 at 20.24.11.jpeg")
    img = cv2.imread(str(img_path))
    enhanced = enhance_whiteboard(img)
    cv2.imwrite("data/benchmark/sample0_enhanced.jpg", enhanced)
    print("Enhanced image saved to data/benchmark/sample0_enhanced.jpg")
    
    ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=True, lang="fr")
    preds = list(ocr.predict(enhanced))
    texts = preds[0].get("rec_texts", [])
    scores = preds[0].get("rec_scores", [])
    print(f"\nDetections on Enhanced Image ({len(texts)} items):")
    for t, s in zip(texts[:20], scores[:20]):
        print(f" - [{s:.2f}] {t}")
