import cv2
import numpy as np

def clean_whiteboard_lighting(img_bgr: np.ndarray) -> np.ndarray:
    """Correct non-uniform illumination on whiteboards without halos."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Large kernel to capture only smooth lighting variation
    bg = cv2.GaussianBlur(gray, (65, 65), 0)
    # Division normalization: ink / background * 255
    divided = np.clip((gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0, 0, 255).astype(np.uint8)
    
    # Mild contrast stretch
    p2, p98 = np.percentile(divided, (2, 98))
    stretched = np.clip((divided.astype(np.float32) - p2) / max(p98 - p2, 1.0) * 255.0, 0, 255).astype(np.uint8)
    
    # Convert back to 3-channel BGR for PaddleOCR
    return cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)

if __name__ == "__main__":
    img = cv2.imread("dataset/WhatsApp Image 2026-11-25 at 20.24.11.jpeg")
    cleaned = clean_whiteboard_lighting(img)
    cv2.imwrite("data/benchmark/sample0_clean_lighting.jpg", cleaned)
    print("Cleaned lighting saved to data/benchmark/sample0_clean_lighting.jpg")
