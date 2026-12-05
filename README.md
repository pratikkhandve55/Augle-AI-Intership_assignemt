# Intelligent Data Pipeline: Robotic Arm Detection

An end-to-end assignment project covering browser-based collection, zero-shot box annotation, COCO validation, OpenCV preprocessing, a custom PyTorch detector, TensorBoard tracking, and a local RAG auditor with Python tools.

## Current results

| Dataset / training check | Result |
| --- | ---: |
| Collected source images | 150 |
| Images with at least one draft box | 52 |
| Empty images | 98 |
| Draft bounding-box annotations | 54 |
| COCO categories | 1: industrial robotic arm |
| Preprocessed samples | 450 (three variants per source image) |
| Latest logged epoch | 10 |
| Epoch 10 validation loss | 0.10946 |
| Epoch 10 validation mean IoU | 0.26106 |
| Evaluated checkpoint | epoch 2 (best logged validation loss) |
| Held-out records / source images | 90 augmented records / 30 source images |
| Box precision / recall at confidence 0.5, IoU 0.5 | 0.000 / 0.000 |
| Box precision / recall at confidence 0.25, IoU 0.5 | 0.025 / 0.061 |

The held-out detector scores are poor: at confidence 0.25 it produced 2 true positives, 79 false positives, and 31 false negatives across 33 target boxes; 48 of 57 empty validation records had a false positive. At confidence 0.5 it emitted no predictions. Earlier visual review also found false-positive labels, so these scores evaluate a noisy draft dataset rather than real-world performance. With one category, class imbalance across categories cannot be assessed. The 98 empty source images are not another class. `mean_iou` in the training log is a box metric on annotated samples; it is not segmentation accuracy.

## Visual outputs

Training and validation loss and mean IoU curves from the TensorBoard run. The validation curves are noisy and should be read alongside the held-out precision/recall results above.

![Training and validation loss and mean IoU across ten epochs](reports/training_curves.png)

Latest logged training example: ground-truth boxes are green and the model prediction is red. This is one example, not a summary of detector performance.

![Epoch 10 sample with ground truth in green and model prediction in red](reports/training_sample.png)

Zero-shot annotation review sheet. It contains both relevant detections and visible false positives, which need manual correction before the dataset can support meaningful accuracy claims.

![Grounding DINO annotation review sheet showing predicted boxes](reports/annotation_review_sample.jpg)

## Repository contents

```text
phase1/
├── scripts/                 # collection, annotation, preprocessing, training, evaluation, RAG
├── app.py                   # lightweight FastAPI dashboard and audit API
├── web/index.html           # live project dashboard
├── render.yaml              # Render Blueprint
├── requirements-render.txt  # lightweight cloud dependencies
├── data/images/             # 150 source images, stored with Git LFS
├── data/annotations/        # COCO annotations (150 image records, 54 draft boxes)
├── data/sources.jsonl       # source URLs, attribution, dimensions, and license metadata
├── data/rag_index/          # small local retrieval index; rebuildable
├── reports/                 # held-out detector evaluation report
├── ATTRIBUTION.md            # per-image creator, license, and source-page credits
├── README.md
├── requirements.txt
└── .gitignore
```

The 150 source images (about 771 MB total) are included through Git LFS. Generated augmented images, review sheets, checkpoints, TensorBoard logs, secrets, and the Python environment are excluded. Every image has its own creator and license entry in `ATTRIBUTION.md` and `data/sources.jsonl`; preserve these credits and check the linked terms before reusing the images.

## Setup

Use Python 3.11 or 3.12 for broad PyTorch and model-library compatibility.

```bash
brew install git-lfs
git lfs install
git lfs track "data/images/*"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m playwright install chromium
```

## Reproduce the pipeline

### 1. Collect and curate images

```bash
python scripts/collect_images.py --query "industrial robotic arm" --limit 150
python scripts/make_contact_sheets.py
```

Review every contact sheet in `data/review/`. Search results can contain unrelated objects. The collector resumes from its source manifest and backs off on Wikimedia rate limits. It needs a contact address or public URL for the Wikimedia User-Agent; provide it when prompted. Do not use `--reset` unless you intend to remove the existing collection. Regenerate human-readable credits after changing the manifest with `python scripts/export_attribution.py`.

### 2. Generate and review draft annotations

```bash
python scripts/annotate_coco.py --no-clip --include-empty --threshold 0.45
python scripts/validate_coco.py
python scripts/review_annotations.py
```

The annotation script uses Grounding DINO to propose bounding boxes. These are machine-generated drafts: inspect every box, remove false positives, add missed objects, and verify that empty images truly contain no target before treating the labels as ground truth. The COCO validator checks file structure, image references, dimensions, box geometry, and area consistency; it cannot verify semantic correctness.

### 3. Preprocess and train

```bash
python scripts/preprocess_coco.py
python scripts/validate_coco.py data/preprocessed/instances.json
python scripts/train_detector.py --epochs 40 --batch-size 4
```

The custom `ScratchGridDetector` uses five CNN stages, residual blocks, and a 1×1 single-class grid head. Training uses focal objectness loss, Smooth L1 box loss, AdamW, `ReduceLROnPlateau`, early stopping, and a source-grouped validation split. It predicts at most one box per image. TensorBoard logs losses, mean IoU, learning rate, and example predictions:

```bash
tensorboard --logdir runs/phase2/tensorboard
```

Open `http://localhost:6006` while TensorBoard is running.

### 4. Evaluate the held-out detector

```bash
python scripts/evaluate_detector.py
```

This loads the best checkpoint and evaluates the source-grouped validation split. It reports box precision, recall, F1 at configurable confidence and IoU thresholds, mean best IoU on annotated images, and false positives on empty images. The JSON result is written to `reports/detector_evaluation.json`.

Regenerate the README metric chart from TensorBoard logs with `python scripts/export_training_curves.py`.

This is a one-prediction-per-image evaluation, not COCO mAP. The small dataset and unverified draft labels make all scores preliminary. Do not report classification accuracy as the detector's accuracy; use the defined box metrics and disclose the label limitations.

### 5. Build and query the RAG auditor

Build its retrieval index from COCO records and TensorBoard metrics:

```bash
python scripts/rag_auditor.py build
```

The auditor defaults to local Ollama (`qwen3:1.7b`) and needs no API key. Start Ollama in one terminal; in this setup its CLI is bundled in the Mac app:

```bash
/Applications/Ollama.app/Contents/Resources/ollama serve
```

In another terminal, pull the model once if needed, then run two tool-call demonstrations:

```bash
/Applications/Ollama.app/Contents/Resources/ollama pull qwen3:1.7b
python scripts/rag_auditor.py query "How many images have annotations, and is the dataset class-balanced?"
python scripts/rag_auditor.py query "Find boxes smaller than 0.1% of their image and summarize the latest validation loss and mean IoU."
```

Each query shows the Python tool call, its exact result, and a verified summary. Trust the tool result and verified summary over the model's prose: small local LLMs may repeat calls or misstate metrics. The auditor includes a duplicate-call guard. A remote OpenAI-compatible model is optional; configure `OPENAI_API_KEY`, `OPENAI_MODEL`, and optionally `OPENAI_BASE_URL` without committing credentials.

## Live Render demo

The FastAPI demo serves a dashboard, saved visual outputs, and JSON endpoints for dataset statistics, detector evaluation, and deterministic Python audits. It uses the lightweight `requirements-render.txt`; it does not download model weights or require API keys.

1. Push the repository, including `render.yaml`, to GitHub.
2. In Render, choose **New → Blueprint**, connect `Augle-AI-Intership_assignemt`, and deploy the Blueprint.
3. After deployment succeeds, open the generated `onrender.com` URL. The dashboard is at `/`, API docs at `/docs`, and health check at `/api/health`.

The deployed audit endpoint runs deterministic Python calculations over the committed COCO and evaluation JSON. The local Qwen/Ollama LLM RAG workflow remains available through `scripts/rag_auditor.py`; it is not part of this lightweight cloud deployment. On Render's Free plan, an idle web service can sleep after 15 minutes, and its first request after sleeping may take about a minute to wake.

## Evaluation notes and limitations

- There are 150 image records but only 54 draft boxes across 52 images; most records have no annotation.
- The sole category has all 54 annotations. One category is insufficient to assess class imbalance.
- A low-box-area scan found zero boxes below 0.1% of their image area; this does not establish label quality.
- The logged epoch 10 values are validation loss `0.10946` and validation mean IoU `0.26106`. Training loss and validation metrics alone do not establish generalization.
- The current dataset and model are for demonstrating pipeline integration. Manually correct labels and collect a larger, independently reviewed dataset before making accuracy claims.
- The 150 source images are stored with Git LFS. `ATTRIBUTION.md` and `data/sources.jsonl` preserve per-image source, creator, and license metadata. Generated preprocessing, review, and training files are excluded.
