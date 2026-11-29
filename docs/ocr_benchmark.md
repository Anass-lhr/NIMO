# NIMO OCR Benchmark & Diagnostic Log

## Hardware & Runtime Target

- **CPU**: `Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz` (2 physical cores, 4 logical processors)
- **RAM**: 16 GB
- **Inference Device**: CPU-only (128 MB integrated GPU unusable for inference)
- **Target Latency**: `<= 15.0 s / image` end-to-end
- **Baseline Latency**: `70.89 s / image` overall (14-image average; `74.73 s / image` on timed runs `08..14`)

---

## 1. Evaluation Dataset (`data/eval/`)

A 14-image stratified dataset split into **DEV (8 images)** for iterative tuning/ablations and **HELD-OUT TEST (6 images)** reserved strictly for final validation (`never tune on test`). Plain-text ground-truth `.txt` files are stored next to every `.jpg` image in `data/eval/dev/` and `data/eval/test/`, indexed by [manifest.json](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/manifest.json).

### Normalization Used for CER & WER
Before computing `jiwer.cer` and `jiwer.wer`, both ground truth and OCR prediction pass through `normalize_eval_text` in [eval_step1.py](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/backend/scripts/eval_step1.py):
- Unicode `NFKC`, lowercase
- Equivalent symbols unified (`×` -> `x`, `−`/`–` -> `-`, `≈` -> `=`, `’` -> `'`, `→`/`⇒` -> `->`, `÷` -> `/`, `≤` -> `<=`, `≥` -> `>=`, `≠` -> `!=`)
- Decimal commas unified (`7,87` -> `7.87`)
- Punctuation stripped except French accented letters, digits, spaces, and `+ - = / < >`; whitespace collapsed.

### Dataset Inventory & Ground-Truth Verification Status

| ID | Split | Category | Resolution | Lighting / Angle | GT Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `01_notebook_dpi` | dev | Notebook handwriting (prose + DPI math) | 1920x1080 | Dim indoor, rotated 270° | `needs_user_review` |
| `02_wb_rnn_prose` | dev | Whiteboard pure French prose | 1200x1600 | Faint black marker, slight tilt | `agent_checked` |
| `03_wb_nlp_outline` | dev | Whiteboard NLP outline (green/black) | 1200x1600 | Top-left glare, angled | `needs_user_review` |
| `04_wb_td06_zscore` | dev | Whiteboard 2-col stats (fractions + prose) | 1599x899 | Ceiling glare, wide angle | `agent_checked` |
| `05_wb_cnn_memory` | dev | Whiteboard CNN prose + 3x3 diagram | 1600x1200 | Faint ink, straight | `needs_user_review` |
| `06_wb_pooling` | dev | Whiteboard pooling prose + 5x5/4x4/3x3 matrices | 1600x1200 | Faint blue ink, straight | `agent_checked` |
| `07_wb_pytorch_code` | dev | Whiteboard PyTorch code + annotations | 1600x1200 | Even, angled right | `agent_checked` |
| `08_wb_dpi_table` | dev | Whiteboard DPI exercises + table | 1200x1600 | Distant/dim, straight | `needs_user_review` |
| `09_wb_rotation_closeup` | test | Whiteboard close-up rotation matrix | 1200x1600 | Bright even, close-up | `agent_checked` |
| `10_wb_outliers_prose` | test | Whiteboard 2-col outlier justifications | 1599x899 | Ceiling glare, wide angle | `agent_checked` |
| `11_wb_truncated_mean` | test | Whiteboard close-up truncated mean | 1552x1600 | Even, close-up | `agent_checked` |
| `12_wb_cosine_table` | test | Whiteboard 2-col table + cosine + projector bg | 1600x1200 | Even, straight | `agent_checked` |
| `13_wb_3col_gamma` | test | Whiteboard 3-col prose + gamma + table | 1600x1200 | Even distant, straight | `needs_user_review` |
| `14_wb_tfidf_faint` | test | Whiteboard 2-col TF-IDF + projector bg | 1200x1600 | Faint blue ink + glare | `agent_checked` |

---

## 2. Step 1 Baseline Results (`PP-OCRv6` Current Unmodified Pipeline)

**Configuration**: `PaddleOcrEngine(lang="fr", confidence_threshold=0.50)` using `PP-LCNet_x1_0_doc_ori`, `PP-OCRv6_medium_det` (`text_det_limit_side_len=1280`, `box_thresh=0.5`, `unclip_ratio=1.6`), `PP-LCNet_x1_0_textline_ori`, `PP-OCRv6_medium_rec`, adaptive LAB CLAHE (`l_mean < 158` or `l_std < 28`), zero hardcoded dictionaries/regexes.

*(Note: Images `01`–`07` were evaluated before fixing PaddleX `_pipeline` timer unwrapping, so their individual stage breakdown is marked `—`; images `08`–`14` have exact per-stage timings. Total wall time `t_total` is exact for all 14 images.)*

| ID | Split | CER | WER | WordRec (fuzzy) | LineRec | Boxes (kept/raw) | Drop Low / Noise | `t_doc` | `t_det` | `t_tline` | `t_rec` | `t_total` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_notebook_dpi` | dev | 39.4% | 82.4% | 67.7% | 94.1% | 29 / 29 | 0 / 0 | — | — | — | — | 85.36s |
| `02_wb_rnn_prose` | dev | 38.1% | 85.2% | 50.6% | 100.0% | 13 / 15 | 2 / 0 | — | — | — | — | 60.46s |
| `03_wb_nlp_outline` | dev | 41.4% | 92.0% | 56.0% | 100.0% | 17 / 18 | 1 / 0 | — | — | — | — | 54.10s |
| `04_wb_td06_zscore` | dev | 56.8% | 85.4% | 56.5% | 100.0% | 28 / 29 | 0 / 1 | — | — | — | — | 77.37s |
| `05_wb_cnn_memory` | dev | 55.2% | 82.9% | 57.1% | 100.0% | 33 / 38 | 3 / 2 | — | — | — | — | 73.97s |
| `06_wb_pooling` | dev | 76.8% | 97.1% | 22.7% | 100.0% | 12 / 23 | 5 / 6 | — | — | — | — | 62.35s |
| `07_wb_pytorch_code` | dev | 68.8% | 85.0% | 53.3% | 100.0% | 8 / 12 | 3 / 1 | — | — | — | — | 55.79s |
| `08_wb_dpi_table` | dev | 45.1% | 88.9% | 28.0% | 100.0% | 21 / 21 | 0 / 0 | 0.18s | 43.13s | 1.75s | 18.52s | 64.05s |
| `09_wb_rotation_closeup` | test | 38.1% | 51.5% | 91.7% | 100.0% | 13 / 15 | 1 / 1 | 0.08s | 43.25s | 1.55s | 12.17s | 57.33s |
| `10_wb_outliers_prose` | test | 71.7% | 88.9% | 26.9% | 100.0% | 19 / 21 | 2 / 0 | 0.09s | 60.31s | 1.77s | 17.56s | 79.82s |
| `11_wb_truncated_mean` | test | 77.0% | 94.5% | 22.4% | 100.0% | 10 / 15 | 2 / 3 | 0.06s | 49.44s | 1.43s | 10.22s | 61.31s |
| `12_wb_cosine_table` | test | 73.2% | 91.0% | 69.0% | 100.0% | 42 / 61 | 8 / 11 | 0.09s | 41.05s | 4.89s | 40.04s | 86.27s |
| `13_wb_3col_gamma` | test | 68.0% | 88.9% | 65.0% | 100.0% | 70 / 78 | 3 / 5 | 0.07s | 42.06s | 6.15s | 50.22s | 98.63s |
| `14_wb_tfidf_faint` | test | 70.1% | 88.1% | 82.6% | 100.0% | 33 / 38 | 2 / 3 | 0.07s | 45.07s | 3.23s | 27.20s | 75.66s |

### Split & Stage Summary Averages

| Group | CER | WER | Unfiltered CER (no conf drop) | WordRec | Avg `t_total` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DEV Mean (8 imgs)** | **52.7%** | **87.4%** | 52.3% | 49.0% | **66.68s** |
| **TEST Mean (6 imgs)** | **66.4%** | **83.8%** | 64.6% | 59.6% | **76.50s** |
| **OVERALL Mean (14 imgs)** | **58.6%** | **85.8%** | 57.6% | 53.5% | **70.89s** |

**Exact Per-Stage CPU Runtime Breakdown (mean across timed images `08`–`14`, avg total `74.73s`)**:
- `t_preprocess`: **0.17s** (0.2%)
- `t_doc_ori` (`PP-LCNet_x1_0_doc_ori`): **0.09s** (0.1%)
- `t_detect` (`PP-OCRv6_medium_det`): **46.33s** (**62.0%**)
- `t_textline_ori` (`PP-LCNet_x1_0_textline_ori`): **2.97s** (4.0%)
- `t_recognize` (`PP-OCRv6_medium_rec`): **25.13s** (**33.6%**)
- `t_assembly`: **0.01s** (<0.1%)

---

## 3. Decoupled Detection vs. Recognition Diagnosis

To isolate **detection failures** from **recognition failures**, we ran `PP-OCRv6_medium_rec` + `textline_ori` directly on perspective-warped polygon crops (`pipe._crop_by_polys`) for 4 representative DEV images (`data/eval/results/step1_oracle_crops.json`), without confidence dropping or line-clustering errors:

| Image | Type | End-to-End CER / WER | Oracle Polygon-Crop CER / WER | Crops | `ms / crop` | Mean Crop Conf | Oracle WordMatch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_notebook_dpi` | Rotated notebook handwriting | 39.4% / 82.4% | **40.4% / 83.6%** | 29 | 845.5 ms | 0.86 | 64.5% |
| `02_wb_rnn_prose` | Pure French whiteboard prose | 38.1% / 85.2% | **34.8% / 85.2%** | 15 | 887.3 ms | 0.71 | 42.9% |
| `04_wb_td06_zscore` | 2-col angled glare whiteboard | 56.8% / 85.4% | **63.5% / 87.1%** | 29 | 672.4 ms | 0.84 | 65.2% |
| `06_wb_pooling` | Faint blue ink + matrices | 76.8% / 97.1% | **72.3% / 94.1%** | 23 | 708.0 ms | 0.74 | 22.7% |

### Root-Cause Diagnosis (Backed by Overlays & Oracle Crops)

1. **Recognition (`PP-OCRv6_medium_rec`) is the #1 Accuracy Bottleneck across BOTH prose and mixed boards**:
   - Visual inspection of the overlays proves that `PP-OCRv6_medium_det` already detects **nearly every text line** on `01`, `02`, `03`, `04`, `05`, `07`, `08`, `09`, `10`, `11`, `12`, `13`, and `14`.
   - Yet given clean upright perspective-warped line crops (`02_wb_rnn_prose`), `PP-OCRv6_medium_rec` still gets **34.8% CER / 85.2% WER** (`WordMatch = 42.9%`) because:
     - **Severe truncation on wide lines**: Long lines are cropped/compressed cleanly by the detector, yet `PP-OCRv6_medium_rec` drops the right half or produces 1–2 characters with confidence `< 0.50` or `0.00`:
       - `02` box `#5` (`isolé, le modèle (RNN) conserve une mémoire interne`) -> `sole, le modle (RNN) conserv`
       - `05` box `#1` (`Si chaque paramètre prend un octet en mémoire :`) -> `Schepaae pree`
       - `07` box `#7` (`nb_params = sum(p.numel() for p in Conv.parameters())`) -> `nb` (`score=0.49`, dropped!)
       - `11` box `#15` (`=> Le filtre à moyenne tronquée devient un filtre médianne`) -> `""` (`score=0.00`, dropped!)
       - `06` boxes `#21` & `#23` (faint blue French prose) -> `""` (`score=0.00`, dropped!)
     - **Weak cursive French handwriting decoding**: Even at high confidence (0.75–0.92), cursive French words come out mangled (`numérique` -> `namivique`, `résolution` -> `regolelian`, `traitement` -> `trantemont`, `définition` -> `de inition`).

2. **Three Secondary Accuracy & Filtering Bugs Observed Visually**:
   - **Single-digit OSD rule kills valid matrix/table entries**: `_is_camera_osd_or_noise` drops any 1-digit string (`len == 1 and isdigit()`), which discarded **6 boxes** in `06_wb_pooling` (`0.97–0.98` conf matrix cells!), **11 boxes** in `12_wb_cosine_table`, and **5 boxes** in `13_wb_3col_gamma`.
   - **No whiteboard/page ROI cropping**: In `12_wb_cosine_table` and `14_wb_tfidf_faint`, the detector also read the **background projector screen / Zoom chat** (`Mohamed Taha`, `Bouka`, `N-5IADY`) with 0.95–1.00 confidence, polluting the transcription and adding WER insertion errors.
   - **True detection misses** occur specifically on: (a) the crossed-out 5x5 matrix grid in `06_wb_pooling` (lines drawn directly through digits), (b) faint ink + ceiling glare regions (`10_wb_outliers_prose` box `#14`), and (c) multi-column/fraction vertical fragments merging/interleaving (`04`, `10`).

3. **CPU Latency Bottleneck (70.9s vs <= 15s target)**:
   - `PP-OCRv6_medium_det` takes **46.3s** (62% of total time) and `PP-OCRv6_medium_rec` takes **25.1s** (~`670–890 ms/crop` on i5-7200U). Switching to mobile detectors + ONNX Runtime / OpenVINO + tuned `cpu_threads` is mandatory to hit `<= 15s`.

---

## 4. Visual Debug Overlays (Step 1 Baseline)

Color legend in overlays: **Green** = kept `>= 0.80`, **Orange** = kept `0.50–0.79`, **Red** = dropped `< 0.50` / empty, **Purple** = dropped as `NOISE`.

- [01_notebook_dpi_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/01_notebook_dpi_overlay.jpg)
- [02_wb_rnn_prose_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/02_wb_rnn_prose_overlay.jpg)
- [03_wb_nlp_outline_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/03_wb_nlp_outline_overlay.jpg)
- [04_wb_td06_zscore_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/04_wb_td06_zscore_overlay.jpg)
- [05_wb_cnn_memory_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/05_wb_cnn_memory_overlay.jpg)
- [06_wb_pooling_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/06_wb_pooling_overlay.jpg)
- [07_wb_pytorch_code_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/07_wb_pytorch_code_overlay.jpg)
- [08_wb_dpi_table_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/08_wb_dpi_table_overlay.jpg)
- [09_wb_rotation_closeup_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/09_wb_rotation_closeup_overlay.jpg)
- [10_wb_outliers_prose_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/10_wb_outliers_prose_overlay.jpg)
- [11_wb_truncated_mean_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/11_wb_truncated_mean_overlay.jpg)
- [12_wb_cosine_table_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/12_wb_cosine_table_overlay.jpg)
- [13_wb_3col_gamma_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/13_wb_3col_gamma_overlay.jpg)
- [14_wb_tfidf_faint_overlay.jpg](file:///c:/Users/ES/Documents/5eme-projer/pfa/nimo/data/eval/overlays/step1_baseline/14_wb_tfidf_faint_overlay.jpg)

---

## 5. Planned Next Steps (Pending User Approval of Step 1)

1. **Step 2 (DEV Split Ablations — Detection & Image Quality + Runtime <= 15s)**:
   - Board/page ROI + perspective deskew (eliminate background projector screens like `12`, `14`)
   - Background division vs CLAHE vs adaptive thresholding ablations
   - Fast mobile detector (`PP-OCRv5_mobile_det` / `PP-OCRv4_mobile_det` / docTR DBNet mobile via ONNX Runtime / OpenVINO) + overlapping tiling test + fixing single-digit table cell filtering
2. **Step 3 (Handwriting Recognition Shootout on CPU)**:
   - Compare `PP-OCRv5 mobile latin`, `PP-OCRv6`, `TrOCR small/base handwritten`, `docTR`, `Surya OCR` (check license), and `Tesseract fra` on the exact same line crops, plus INT8/ONNX quantization if needed.
3. **Step 4 (Math/Table Routing, Conservative Generic French Cleanup, Reading Order)** and final validation on the held-out `test` split.
