# Car Part Retrieval - Group 7 (Applied ML, RUPP)

Hands-on code to run each technology of the existing pipeline on its own:
YOLOv8 -> CLIP + FAISS -> PaddleOCR -> BGE-M3 + FAISS.

## Project structure

```
car-part-retrieval/
├── README.md
├── requirements.txt
├── src/
│   ├── config.py            # paths + model names (edit here)
│   └── utils.py             # shared helpers (image listing, part-number regex)
├── scripts/
│   ├── 00_prepare_data.py   # download Ultralytics set, check Kaggle set
│   ├── 01_yolo_train.py     # YOLOv8: fine-tune on car parts
│   ├── 02_yolo_detect_crop.py   # YOLOv8: detect + crop
│   ├── 03_clip_faiss.py     # CLIP embeddings + FAISS search + Recall@1/5
│   ├── 04_paddleocr.py      # PaddleOCR + part-number candidates
│   └── 05_bge_m3_search.py  # BGE-M3 text search + exact part-number match
├── data/
│   ├── raw/                 # downloaded datasets (git-ignored)
│   │   └── kaggle_50_car_parts/   <- you put the Kaggle set here
│   ├── processed/crops/     # YOLO crops (created by step 02)
│   └── catalogue/catalogue_template.csv   # example catalogue (fictional rows)
├── outputs/                 # results: yolo/, clip_faiss/, ocr/, bge_m3/
└── notebooks/               # for your own experiments
```

## Setup (once)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Use Python 3.10-3.12. If installs conflict, create a separate environment for PaddleOCR.
Training YOLOv8 is slow on CPU: use Google Colab (free GPU) for step 01.

## Run order

| Step | Command | What you get |
|---|---|---|
| 0 | `python scripts/00_prepare_data.py` | Downloads Ultralytics set; checks Kaggle folder |
| 1a | `python scripts/01_yolo_train.py --epochs 20` | `outputs/yolo/carparts_seg/weights/best.pt` |
| 1b | `python scripts/02_yolo_detect_crop.py --limit 100` | crops + `outputs/yolo/detections.csv` |
| 2 | `python scripts/03_clip_faiss.py` | Recall@1/5, `examples.png`, saved FAISS index |
| 3 | `python scripts/04_paddleocr.py --limit 50` | `outputs/ocr/ocr_results.csv` |
| 4 | `python scripts/05_bge_m3_search.py --query "front brake pads"` | top matches + exact-match check |

Before step 0, download "50 Types of Car Parts" from Kaggle and unzip it into
`data/raw/kaggle_50_car_parts/` (train / valid / test folders inside).

Useful extras:
```bash
python scripts/03_clip_faiss.py --images-dir data/processed/crops --tag crops   # compare crops vs originals
python scripts/03_clip_faiss.py --query my_photo.jpg                            # search one image
python scripts/04_paddleocr.py --images-dir path/to/label_photos                # OCR your own photos
```

## Things to know (good material for your report)

- **Domain mismatch:** the YOLO set is *body* parts (bumper, door, light); the Kaggle set is
  *mechanical* parts (ignition coil, leaf spring). Expect many "fallback" (no detection) cases
  in step 02. Record the percentage.
- **Class-level, not part-number-level:** Recall in step 03 checks the part *type*. Your real
  goal (part numbers) needs your own catalogue and photos.
- **OCR needs resolution:** Kaggle images are 224x224, so OCR will mostly fail on them.
  Test on real label photos too.
- **Catalogue template rows are made up** (`EX-...` numbers). Replace them with real data.
- **Match models to the existing project:** if the lecturer's code uses a different CLIP
  variant, change `CLIP_MODEL` / `CLIP_PRETRAINED` in `src/config.py`.
- Models download on first run (CLIP ~350 MB, BGE-M3 ~2 GB, PaddleOCR a few hundred MB).
