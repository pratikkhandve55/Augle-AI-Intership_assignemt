# Phase 1 — Image collection and annotations

This pipeline collects images with Playwright, generates object annotations, stores them in COCO JSON, validates the dataset, and applies geometry-safe OpenCV transforms.

## Checkpoint 1: install collection dependencies

Use a virtual environment, then install Playwright and its Chromium browser. The remaining ML dependencies can be installed when we reach annotation.

```bash
cd phase1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install playwright pillow
python -m playwright install chromium
```

## Checkpoint 2: collect images

```bash
python scripts/collect_images.py --query "industrial robotic arm" --limit 150 --reset
```

Images are saved under `data/images/`; `data/sources.jsonl` records each original image URL, source page, dimensions, license, and artist. The collector uses Wikimedia Commons search pagination, skips images below 1200 pixels on the long edge or 600 pixels on the short edge, deduplicates by file hash, skips URLs already in the manifest, and resumes toward the same total target on later runs. It asks for an email or public URL to include in the User-Agent on every API and image request; that contact is sent to Wikimedia but is not written into the dataset. It backs off after rate limits. `--reset` clears earlier downloads; use it only for the first fresh high-resolution run. Review source terms and image reuse rights before using the dataset outside the assignment.

## Checkpoint 3: visually curate the images

Search results can include unrelated objects. Generate contact sheets before annotation:

```bash
python scripts/make_contact_sheets.py
```

Review the sheets under `data/review/` and note which numbered images are not robotic arms. The script also backfills Commons file-page links in the manifest when the API omitted them. Keep only relevant images for the annotation step; if filtering leaves fewer than 150, refine the search terms and collect more.

## Checkpoint 4: generate draft boxes

CLIP first screens images against the target and common distractor classes; Grounding DINO then proposes zero-shot boxes. The first run may download both model weights. The script excludes images that fail CLIP screening or have no target detection; review its predictions because these are draft labels. CLIP is an image-text similarity screen, not a guarantee that the image is relevant.

```bash
python -m pip install torch torchvision transformers
python scripts/annotate_coco.py --threshold 0.45 --clip-threshold 0.45
```

The COCO file is written to `data/annotations/instances.json`. It uses one category (`industrial robotic arm`) and bounding boxes. The model's confidence threshold is adjustable with `--threshold`.

To keep every scraped image in COCO (including images with no proposed boxes), bypass the CLIP screen and use `--include-empty`:

```bash
python scripts/annotate_coco.py --no-clip --include-empty --threshold 0.45
```

Review all resulting boxes before training. Empty annotations mean confirmed background; remove any missed robotic-arm boxes from background images or add their boxes manually.

## Checkpoint 5: validate COCO

```bash
python scripts/validate_coco.py
```

Fix validation errors before using the data in later phases.

## Checkpoint 6: review labels visually

COCO validation checks structure and geometry, not whether a box encloses the intended object. Render the predicted boxes, with the weakest detections first:

```bash
python scripts/review_annotations.py
```

Review sheets are written under `data/review/annotations/`. Remove false-positive boxes and images before training. The current output has 148 detected images, so add at least two valid target images if your assignment requires 150 annotated images.

## Checkpoint 7: preprocessing

Review predicted boxes on sample images. Then implement resize/normalization and affine augmentation while applying the same geometry to boxes and masks.

## Phase 2: custom PyTorch training

The custom loader reads COCO image records and per-image bounding boxes. It trains on normalized arrays from `data/preprocessed/` and resizes them to 224×224 for a small from-scratch detector.

```bash
python -m pip install tensorboard
python scripts/train_detector.py --epochs 40 --batch-size 4
```

Open the metrics dashboard in another terminal:

```bash
tensorboard --logdir runs/phase2/tensorboard
```

### Architecture and training choices

`ScratchGridDetector` is a custom five-stage CNN. Each stage uses a 3×3 convolution; stride-2 stages reduce spatial size from 224×224 to a 7×7 grid. Channel widths increase from 32 to 256 so early layers learn edges and textures while later layers represent larger object parts. Each stage has a two-convolution residual block to preserve features and improve gradient flow. A 1×1 convolution predicts five values per grid cell: objectness plus center offsets and normalized width/height for one robotic-arm box. No pretrained backbone is used.

The custom loss combines focal binary cross-entropy for grid-cell objectness with Smooth L1 box regression on positive cells. AdamW trains the model; `ReduceLROnPlateau` lowers the learning rate when validation loss stalls, and early stopping saves the best validation checkpoint. The split groups all augmented copies by `source_image_id`, so one original photo cannot leak into both train and validation. TensorBoard records train/validation losses, mean IoU, learning rate, and a sample image with ground-truth and predicted boxes each epoch.

This is a small pipeline demonstration, not a reliable production detector: the current COCO file contains 150 images and 54 draft boxes across 52 images; earlier visual review found false positives, so labels need correction before any performance claim. Preprocessing creates 450 variants (three per original), but augmentation does not add independent scene diversity, so validation metrics will be noisy and the model can overfit.

## Phase 3: agentic RAG auditor

`scripts/rag_auditor.py` chunks the COCO summary, annotation records, and TensorBoard scalar metrics. It embeds the chunks with `sentence-transformers/all-MiniLM-L6-v2` using the already installed Transformers/PyTorch stack, then stores the vectors and source chunks locally. At query time, the LLM retrieves relevant evidence and can call Python functions for exact dataset statistics, class counts, small-box checks, and recent training metrics.

Build the local vector index:

```bash
python scripts/rag_auditor.py build
```

The auditor defaults to local Ollama at `http://localhost:11434/v1` with `qwen3:1.7b`, so no API key is needed. Ollama’s CLI is in the app bundle for this setup:

```bash
/Applications/Ollama.app/Contents/Resources/ollama serve
/Applications/Ollama.app/Contents/Resources/ollama pull qwen3:1.7b
```

If using a remote OpenAI-compatible provider instead, set `OPENAI_API_KEY`, `OPENAI_MODEL`, and optionally `OPENAI_BASE_URL` in your terminal. Never commit or share the key.

Run two tool-calling demo scenarios:

```bash
python scripts/rag_auditor.py query "How many images have annotations, and is the dataset class-balanced?"
python scripts/rag_auditor.py query "Find boxes smaller than 0.1% of their image and summarize the latest validation loss and mean IoU."
```

The first scenario calls the dataset statistics and class-count tools. The second calls the small-box and TensorBoard metric tools. The vector index is saved under `data/rag_index/` and can be rebuilt after the COCO file or training logs change.

Each query prints the Python tool call and its exact JSON result before the model's explanation. Use those tool results as the source of truth; the local language model can still phrase an explanation incorrectly. Empty images are unlabeled examples, not additional classes. The current file has one category, 54 annotations across 52 annotated images, and 98 empty images.
