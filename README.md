<div align="center">

<img src="site/public/icon.svg" width="76" alt="DeepTrace logo">

# DeepTrace

**Looks for faces made by StyleGAN in photos and videos, in your browser or on your own server.**

[![Live site](https://img.shields.io/badge/live_site-obstinix.github.io-161817?style=flat-square&logo=githubpages&logoColor=white)](https://obstinix.github.io/deeptrace/)
[![CI](https://img.shields.io/github/actions/workflow/status/obstinix/deeptrace/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/obstinix/deeptrace/actions/workflows/ci.yml)
[![Website](https://img.shields.io/github/actions/workflow/status/obstinix/deeptrace/pages.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=website)](https://github.com/obstinix/deeptrace/actions/workflows/pages.yml)
[![Release](https://img.shields.io/github/v/release/obstinix/deeptrace?style=flat-square&logo=github&logoColor=white)](https://github.com/obstinix/deeptrace/releases)
[![Python](https://img.shields.io/badge/Python-3.11_|_3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://docs.python.org/3/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/docs/stable/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136.0-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Astro](https://img.shields.io/badge/Astro-7.4.1-BC52EE?style=flat-square&logo=astro&logoColor=white)](https://docs.astro.build)
[![React](https://img.shields.io/badge/React-19.3.1-087EA4?style=flat-square&logo=react&logoColor=white)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-6.0.3-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/docs/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime_Web-1.31.1-005CED?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai/docs/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://obstinix.github.io/deeptrace/docs/self-hosting/)
[![Licence](https://img.shields.io/badge/code_licence-MIT-161817?style=flat-square)](LICENSE)
[![Stars](https://img.shields.io/github/stars/obstinix/deeptrace?style=flat-square&logo=github&logoColor=white)](https://github.com/obstinix/deeptrace/stargazers)

<a href="https://github.com/obstinix/deeptrace/releases/download/v0.1.0/deeptrace-demo-4k.mp4"><img src="docs/preview.gif" width="840" alt="The website examines a face made by StyleGAN, calls it likely fake, and a loupe shows the pixels and the heatmap"></a>

[Full video in 4K](https://github.com/obstinix/deeptrace/releases/download/v0.1.0/deeptrace-demo-4k.mp4) · [Try it](https://obstinix.github.io/deeptrace/) · [Docs](https://obstinix.github.io/deeptrace/docs/) · [API reference](https://obstinix.github.io/deeptrace/docs/api/)

</div>

## What it does

DeepTrace finds the faces in a picture, scores each one and shows which areas moved the score. The [website](https://obstinix.github.io/deeptrace/) does this on the visitor's own device, so the photo is never uploaded. The same engine runs as an HTTP API on your own server, with two larger models, video jobs, explanations and signed webhooks.

**It knows one kind of fake.** The models learned from faces made by StyleGAN [1]. On those they are right more than 99% of the time. On face swaps, inpainting and text-to-image pictures they do no better than guessing. A low score therefore means "no traces of StyleGAN", and never "this picture is real".

**It is for** people who study generated images, want to see how such a detector behaves and where it fails, or need a worked example of an honest evaluation.

**It is not for** evidence, moderation, accusations or any decision about a person. A result is an estimate and not proof.

## Results

Every number below is written by [`scripts/summarise_reports.py`](scripts/summarise_reports.py) from files in [`reports/`](reports). Brackets hold the 95% interval from 1,000 bootstrap samples. Balanced accuracy is the average of fakes caught and real photos left alone, so guessing gives 50%.

### Two tests

Each final model was scored once on each test, after every choice had been made on validation pictures.

**StyleGAN faces**, from the same collection as the training data but never seen before:

<!-- test:start -->
| Model | Balanced accuracy | AUC | Fakes caught | Real photos wrongly flagged |
| --- | --- | --- | --- | --- |
| EfficientNet-B0 | 99.58% (99.48 to 99.66) | 0.9997 | 99.63% (99.50 to 99.75) | 0.48% (0.35 to 0.63) |
| EfficientNet-B3 | 99.94% (99.91 to 99.98) | over 0.9999 | 99.92% (99.86 to 99.97) | 0.03% (0.00 to 0.07) |
| ViT-B/16 | 99.93% (99.89 to 99.97) | over 0.9999 | 99.89% (99.82 to 99.95) | 0.03% (0.00 to 0.07) |
<!-- test:end -->

**DeepFakeFace** [2], kinds of fakes that no model here was trained on:

<!-- unseen:start -->
| Model | Balanced accuracy | AUC | Fakes caught | Real photos wrongly flagged |
| --- | --- | --- | --- | --- |
| EfficientNet-B0 | 49.77% (49.64 to 49.90) | 0.4766 | 0.30% (0.17 to 0.44) | 0.77% (0.55 to 0.99) |
| EfficientNet-B3 | 49.92% (49.80 to 50.04) | 0.4640 | 0.35% (0.20 to 0.52) | 0.52% (0.35 to 0.71) |
| ViT-B/16 | 50.43% (50.23 to 50.61) | 0.4945 | 1.57% (1.24 to 1.88) | 0.70% (0.50 to 0.93) |
<!-- unseen:end -->

By kind of fake. For the real photos in the last row, lower is better:

<!-- kinds:start -->
| Called fake | Pictures | EfficientNet-B0 | EfficientNet-B3 | ViT-B/16 |
| --- | --- | --- | --- | --- |
| Face swap (InsightFace) | 2,000 | 0.40% | 0.70% | 2.60% |
| Inpainting (Stable Diffusion) | 2,000 | 0.05% | 0.10% | 1.70% |
| Text to image (Stable Diffusion) | 2,000 | 0.45% | 0.25% | 0.40% |
| Real photos (IMDB-WIKI) | 6,000 | 0.77% | 0.52% | 0.70% |
<!-- kinds:end -->

### A check with 24 new pictures

Twelve free portraits, six new StyleGAN faces and six faces from Stable Diffusion XL [15] were chosen before any model saw them, run through the live website and the API, and published whatever came out. They are in none of the datasets: each was compared with all 260,000 images by file, by visual fingerprint and by face. This is an illustration, not a benchmark. [See the pictures](https://obstinix.github.io/deeptrace/results/#check).

<!-- check24:start -->
| Called fake | 12 real photos | 6 StyleGAN faces | 6 Stable Diffusion XL faces |
| --- | --- | --- | --- |
| EfficientNet-B0 | 0 | 4 | 0 |
| EfficientNet-B3 | 0 | 4 | 0 |
| ViT-B/16 | 0 | 5 | 0 |
<!-- check24:end -->

<details>
<summary><b>Validation results</b></summary>

Every choice was made on these pictures, so they say less than the tests above.

<!-- validation:start -->
| Model | Balanced accuracy | AUC | Fakes caught | Real photos wrongly flagged |
| --- | --- | --- | --- | --- |
| EfficientNet-B0 | 99.59% (99.49 to 99.68) | 0.9997 | 99.53% (99.37 to 99.65) | 0.35% (0.24 to 0.48) |
| EfficientNet-B3 | 99.90% (99.85 to 99.95) | over 0.9999 | 99.86% (99.77 to 99.93) | 0.05% (0.01 to 0.09) |
| ViT-B/16 | 99.96% (99.93 to 99.99) | over 0.9999 | 99.93% (99.88 to 99.98) | 0.01% (0.00 to 0.03) |
<!-- validation:end -->

</details>

<details>
<summary><b>Damaged pictures</b></summary>

Balanced accuracy on StyleGAN validation pictures after each kind of damage.

<!-- damage:start -->
| Damage | EfficientNet-B0 | EfficientNet-B3 | ViT-B/16 |
| --- | --- | --- | --- |
| Untouched | 99.59% | 99.90% | 99.96% |
| JPEG, quality 90 | 99.51% | 99.88% | 99.95% |
| JPEG, quality 70 | 99.45% | 99.83% | 99.91% |
| JPEG, quality 50 | 99.25% | 99.64% | 99.86% |
| JPEG, quality 30 | 98.75% | 99.34% | 99.72% |
| Half size | 99.51% | 99.88% | 99.94% |
| Quarter size | 97.95% | 98.69% | 99.71% |
| Blur, sigma 1 | 99.53% | 99.89% | 99.94% |
| Blur, sigma 2 | 98.27% | 99.26% | 99.80% |
| Blur, sigma 3 | 93.61% | 95.94% | 99.11% |
| Noise, sigma 5 | 99.34% | 99.68% | 99.93% |
| Noise, sigma 15 | 97.96% | 97.84% | 99.66% |
| 40% darker | 99.28% | 99.91% | 99.94% |
| 40% brighter | 99.16% | 99.75% | 99.83% |
| Black and white | 98.90% | 99.65% | 99.42% |
| Edges hidden | 98.49% | 99.70% | 99.66% |
| Cropped to 85% | 99.26% | 99.74% | 99.85% |
| Cropped to 70% | 93.42% | 93.38% | 98.25% |
<!-- damage:end -->

</details>

### Known weaknesses

- **Other generators.** Nearly all of their pictures pass as free of StyleGAN traces. Even faces from a StyleGAN that somebody else trained are missed at times.
- **Fakes missed in validation** often had glasses, a turned head, a microphone, jewellery or a hat, or showed a child.
- **Real photos flagged in validation** had heavy make-up, strongly coloured light, retouched skin or a plain white background.
- **Strong blur and tight crops** hurt most, above all the two smaller models.
- **Fairness is unknown.** The data has no labels for age, gender or skin colour, so nobody has checked whether the models work equally well for everyone.
- **Videos** are scored frame by frame. That has not been tested on a collection of videos.

Before 2027 this project claimed up to 100% accuracy on Celeb-DF v2. That was wrong: most test pictures were drawings of circles and squares. Those numbers were withdrawn and the models were trained again from the start.

## Datasets

No dataset picture is in this repository or on the website.

<!-- data:start -->
| Set | Real | Fake |
| --- | --- | --- |
| 140k, training | 49,943 | 41,603 |
| 140k, validation | 9,990 | 9,106 |
| 140k, test | 10,000 | 10,000 |
| DeepFakeFace, test only | 6,000 | 6,000 |

From 140,000 pictures of the 140k set, 9,356 near copies were dropped: training pictures that resemble a test picture (4,574) or a validation picture (4,608), and validation pictures that resemble a test picture (904). Some count twice. In 2 pictures no face was found.

A classifier that never saw the face reached an AUC of 0.53 from file details, 0.60 from the borders and 0.68 from colours, where 0.5 is guessing. So there are weak hints besides the face, but nothing that explains the results.

From DeepFakeFace, pictures were read until there were enough with a face of at least 100 pixels. Skipped on the way: 5,621 real photos, 1,379 face swaps, 1,319 inpainted pictures, 689 text-to-image pictures without such a face, and 1,893 pictures with a face too close to the edge.
<!-- data:end -->

### Training, validation and first test: 140k Real and Fake Faces

| | |
|---|---|
| What it is | 70,000 real photos and 70,000 generated faces, at 256 × 256 pixels, already split into 100,000 for training, 20,000 for validation and 20,000 for testing |
| Real part | [Flickr-Faces-HQ (FFHQ)](https://github.com/NVlabs/ffhq-dataset), portraits from Flickr collected by NVIDIA [1]. Each photo has its own free licence; the set is under CC BY-NC-SA 4.0 |
| Fake part | 70,000 of [one million faces](https://www.kaggle.com/c/deepfake-detection-challenge/discussion/121173) that Bojan Tunguz generated with NVIDIA's StyleGAN [1] |
| Source | [Kaggle](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces), put together by xhlulu. This project used the same pictures as [Parquet files](https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces) |
| Why this one | Large, balanced, easy to get, and real and fake share size and framing, which removes many shortcuts |

### Second test: DeepFakeFace

| | |
|---|---|
| What it is | Real photos of well-known people and three kinds of fakes made from them [2]. 120,000 pictures in all |
| Real part | [IMDB-WIKI](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/) [3], for academic research only |
| Fake parts | Face swaps with the [InsightFace](https://github.com/deepinsight/insightface) toolbox; inpainting and text-to-image pictures with Stable Diffusion [4] |
| Source and terms | [Hugging Face](https://huggingface.co/datasets/OpenRL/DeepFakeFace), OpenRAIL; code under Apache 2.0 |
| How it was used | For one test at the very end. Nothing was trained or tuned on it |
| Why this one | Its fakes come from other families of generators, which shows whether a detector learned "fake" or only "StyleGAN" |

### How the data was checked

- **Near copies.** Many StyleGAN faces here are the same person with other fine noise. Training and validation pictures that resemble a test picture were dropped, by a 64-bit visual fingerprint and the similarity of a small thumbnail.
- **Giveaways.** Classifiers that never see the face were trained to look for shortcuts, with the result above. A model trained on shuffled labels learned nothing, as it should.
- **Limits of the data.** FFHQ inherits the biases of Flickr. Neither set says who is shown in the 140k pictures, so the same person could be on both sides of a split.

## Method

1. **Find the face.** BlazeFace [5] searches the whole picture and overlapping parts of it. Python uses MediaPipe; the browser runs the same network with ONNX Runtime.
2. **Line it up.** The picture is turned and scaled until the eyes sit at fixed places in a 320 × 320 crop. [`preprocess.json`](src/deepfake_recognition/preprocess.json) holds every setting, and Python and TypeScript both read it.
3. **Score it.** EfficientNet-B0 or B3 [6], or ViT-B/16 [7], all started from ImageNet weights.
4. **Calibrate.** One temperature per model [8], fitted on half of validation. The limits for "inconclusive" come from the other half, damaged the way online pictures are.

**Training.** AdamW [9], a slower rate for early layers, label smoothing of 0.05, an average of the weights over time and early stopping. Pictures were flipped, turned, recoloured, shrunk, blurred, compressed and covered with noise at random, so that a model cannot rely on one fragile trace [10].

**Explanations.** The website shows the exact share of every region in the score. The API adds Grad-CAM [11], attention rollout [12], LIME [13] and SHAP [14].

**The test rule.** Weights, temperatures, limits and the decision about an ensemble were fixed and committed first. Then each model was scored once on each test. No result was used to change anything.

<details>
<summary><b>Training record and experiments</b></summary>

One laptop with an NVIDIA GeForce RTX 5070 (8 GB). One thing was changed at a time. A change stayed only if validation improved beyond the 95% intervals and nothing got worse beyond them.

<!-- training:start -->
| Model | Parameters | Epochs | Best epoch | Batch | Learning rate, backbone and last layer | Time |
| --- | --- | --- | --- | --- | --- | --- |
| EfficientNet-B0 | 4.0 million | 15 | 12 | 64 | 5e-05, 0.0001 | 46 min |
| EfficientNet-B3 | 11.5 million | 10 | 7 | 32 | 5e-05, 0.0001 | 104 min |
| ViT-B/16 | 85.8 million | 10 | 9 | 32 | 2e-05, 0.0001 | 86 min |

- `b0-2-noise` against `b0-1-baseline`: clearly better on noise, sigma 15; clearly worse on nothing. Kept.
- `b0-3-framing` against `b0-2-noise`: clearly better on cropped to 85%, cropped to 70%; clearly worse on quarter size, blur, sigma 2. Not kept.
- Labels shuffled on purpose, to look for leaks: best validation AUC 0.470. Anything well above 0.5 would mean that the answer leaks.
- All models combined, against the best single one: +0.02 points of balanced accuracy on damaged validation pictures (-0.03 to +0.08). No clear gain, so not used.
<!-- training:end -->

</details>

### Reproduce it

You need an NVIDIA graphics card with 8 GB, about 25 GB of disk space and the two datasets. Start in the project folder with the packages from `requirements.txt` installed.

```bash
pip install -U huggingface_hub
hf download TheKernel01/140k-Real-and-Fake-Faces --repo-type dataset --include "data/*.parquet" --local-dir downloads/gan140k
hf download OpenRL/DeepFakeFace --repo-type dataset --include "*.zip" --local-dir downloads/deepfakeface

python scripts/prepare_gan140k.py --parquet-dir downloads/gan140k/data
python scripts/prepare_deepfakeface.py --zip-dir downloads/deepfakeface

python training/train.py --config training/configs/vit_b16.yaml
python training/train.py --config training/configs/vit_b16.yaml --publish --half
python training/calibrate.py --checkpoint checkpoints/vit_b16/best.pth --manifest data/manifests/gan140k.csv
python training/evaluate.py --checkpoint checkpoints/vit_b16/best.pth --manifest data/manifests/gan140k.csv --protocol standard
python training/evaluate.py --checkpoint checkpoints/vit_b16/best.pth --manifest data/manifests/deepfakeface.csv --protocol unseen
python scripts/summarise_reports.py
```

`--resume` continues a run that was interrupted. `training/stress_test.py` measures the damaged pictures, and `training/export_onnx.py --ship` puts a new EfficientNet-B0 on the website. Every script explains itself with `--help`.

## How it is built

<details open>
<summary><b>System overview</b></summary>

```mermaid
flowchart LR
  V[Visitor] --> W[Website<br/>GitHub Pages]
  W --> E[Engine in the browser]
  D[Your program] --> A[API<br/>your server]
  A --> M[(Models)]
  A --> Q[(Redis)]
  Q --> K[Worker]
  K --> M
  A --> H[Your webhook receiver]
```

</details>

<details>
<summary><b>Detection in the browser</b></summary>

```mermaid
flowchart LR
  P[Photo] --> F[BlazeFace<br/>find faces] --> C[Crop<br/>eyes lined up] --> N[EfficientNet-B0<br/>WebGPU or WebAssembly]
  N --> S[Calibrated score] --> O[Outcome]
  N --> R[Share of every region] --> L[Heatmap and loupe]
```

</details>

<details>
<summary><b>An API request</b></summary>

```mermaid
flowchart TD
  R[Request with X-API-Key] --> K{Key valid?}
  K -- no --> E1[401]
  K -- yes --> L{Within limits?}
  L -- no --> E2[429]
  L -- yes --> F{Face found?}
  F -- no --> E3[422 no_face]
  F -- yes --> S[Score, calibrate, explain] --> J[200 with JSON]
```

</details>

<details>
<summary><b>A video job</b></summary>

```mermaid
sequenceDiagram
  participant You
  participant API
  participant Redis
  participant Worker
  You->>API: POST /api/predict/video
  API->>Redis: job and queue entry
  API-->>You: job_id
  Worker->>Redis: take the job
  Worker->>Worker: frames, faces, scores
  Worker->>Redis: progress, then the result
  You->>API: GET /api/jobs/{job_id}
  API-->>You: status and result
```

</details>

<details>
<summary><b>A webhook delivery</b></summary>

```mermaid
sequenceDiagram
  participant Worker
  participant Redis
  participant API
  participant Receiver
  Worker->>Redis: job.completed
  API->>Redis: take the event
  API->>API: store, sign, check the address
  API->>Receiver: POST with signature
  alt answer 200 to 299
    Receiver-->>API: received
  else anything else
    API->>Receiver: again after 10 s, 1 min, 5 min, 30 min, 2 h
  end
```

</details>

<details>
<summary><b>Preparing the data</b></summary>

```mermaid
flowchart LR
  A[140,000 pictures] --> B[Find and crop faces] --> C[Fingerprint] --> D[Drop near copies<br/>across splits] --> E[Manifest]
  E --> T[Training]
  E --> V[Validation]
  E --> X[Test]
```

</details>

<details>
<summary><b>Training and evaluation</b></summary>

```mermaid
flowchart LR
  T[Train] --> V[Validate every epoch] --> B[Best checkpoint] --> C[Calibrate on validation] --> F[Commit every choice] --> X[Score both tests once] --> R[reports/]
  R --> S[Website and README]
```

</details>

<details>
<summary><b>The three models</b></summary>

```mermaid
flowchart TD
  C[Face crop] --> B0[EfficientNet-B0<br/>224 px, 4.0 M] --> L0[1 layer] --> S[real, fake]
  C --> B3[EfficientNet-B3<br/>300 px, 11.5 M] --> L3[2 layers] --> S
  C --> VT[ViT-B/16<br/>224 px, 85.8 M] --> LV[1 layer] --> S
```

</details>

<details>
<summary><b>Deployment</b></summary>

```mermaid
flowchart LR
  G[Push to main] --> CI[Python tests<br/>3.11 and 3.12]
  G --> W[Build the site] --> T[Chrome, Firefox and WebKit tests] --> P[GitHub Pages]
  G -. you .-> D[Docker Compose] --> S[api, worker, redis]
```

The Firefox and WebKit tests run beside the deployment and do not hold it back.

</details>

<details>
<summary><b>Database tables</b></summary>

```mermaid
erDiagram
  api_keys ||--o{ key_usage : counts
  api_keys ||--o{ webhooks : owns
  webhooks ||--o{ webhook_deliveries : sends
  webhook_deliveries ||--o{ webhook_attempts : tries
  api_keys {
    text id PK
    text name
    text key_hash
    text tier
  }
  webhooks {
    text id PK
    text key_id FK
    text url
    blob secret
  }
  webhook_deliveries {
    text id PK
    text webhook_id FK
    text event
    text status
  }
```

Keys are stored as bcrypt hashes, webhook secrets are encrypted. Jobs live in Redis and expire.

</details>

## Technology

Versions come from the requirements files and `site/package-lock.json`, and a test compares them.

<details>
<summary><b>Machine learning</b></summary>

| Package | Version | What it does here |
|---|---|---|
| torch | 2.11.0 | Training and inference |
| torchvision | 0.26.0 | Needed by timm |
| timm | 1.0.27 | The three networks and their ImageNet weights |
| mediapipe | 1.5.0 | Finds faces in Python |
| opencv-contrib-python | 4.11.0.86 | Frames from videos, warping, overlays |
| numpy | 1.26.4 | Arrays |
| pillow | 10.4.0 | Reading and writing pictures |
| scikit-learn | 1.9.0 | Metrics and the ensemble experiment |
| lime | 0.2.0.1 | LIME explanations |
| shap | 0.46.0 | SHAP explanations |
| matplotlib | 3.11.0 | Colours of the heatmaps |
| librosa | 0.11.0 | Reading sound, for your own audio checkpoint |
| onnx | 1.22.0 | Writing the browser's model |
| onnxruntime | 1.32.0 | Checking it |
| pyarrow | 19.0.1 | Reading the dataset |
| PyYAML | 6.0.2 | Training settings |

</details>

<details>
<summary><b>API</b></summary>

| Package | Version | What it does here |
|---|---|---|
| fastapi | 0.136.0 | The HTTP API and its description |
| uvicorn | 0.29.0 | The server process |
| pydantic | 2.13.3 | Checks requests and answers |
| python-multipart | 0.0.26 | Uploads |
| celery | 5.6.3 | Background jobs |
| redis | 8.0.1 | Queue, results, limits |
| aiosqlite | 0.22.1 | Keys and usage |
| bcrypt | 5.0.0 | Hashes keys |
| cryptography | 51.0.1 | Encrypts webhook secrets |
| slowapi | 0.1.9 | Limits per address |
| flower | 2.0.1 | Optional view of the worker |

</details>

<details>
<summary><b>Website</b></summary>

| Package | Version | What it does here |
|---|---|---|
| astro | 7.4.1 | Builds static pages |
| @astrojs/react | 7.1.0 | Interactive parts |
| @astrojs/mdx | 8.1.0 | Guides |
| @astrojs/sitemap | 3.7.8 | Sitemap |
| react | 19.3.1 | Interactive parts |
| react-dom | 19.3.1 | Interactive parts |
| typescript | 6.0.3 | Types |
| sharp | 0.35.6 | Small pictures for the contact sheet, at build time |
| onnxruntime-web | 1.31.1 | Runs both networks in the browser |
| @fontsource-variable/schibsted-grotesk | 6.0.2 | Text |
| @fontsource-variable/martian-mono | 6.0.3 | Code |

</details>

<details>
<summary><b>Testing and infrastructure</b></summary>

| Package | Version | What it does here |
|---|---|---|
| pytest | 7.4.4 | Python tests |
| pytest-cov | 4.1.0 | Coverage |
| httpx | 0.26.0 | Calls the API in tests |
| fakeredis | 2.42.1 | Redis for unit tests |
| ruff | 0.17.8 | Linting |
| mypy | 1.8.0 | Types |
| vitest | 5.1.2 | Compares TypeScript with Python |
| @playwright/test | 1.66.1 | Browser tests |
| @axe-core/playwright | 4.14.1 | Accessibility tests |
| @astrojs/check | 0.9.12 | Types in Astro files |

Docker Compose, Git LFS, GitHub Actions and GitHub Pages do the rest.

</details>

## Install and run

You need [Git LFS](https://git-lfs.com), which holds the model files, and Docker or Python 3.11 or 3.12. The Linux commands were run on Ubuntu 24.04 and the Windows ones on Windows 11. The macOS ones were checked but not run on a Mac.

### Docker

```bash
git lfs install
git clone https://github.com/obstinix/deeptrace.git
cd deeptrace
docker compose up --build -d
docker compose exec api python scripts/create_admin_key.py --name "my key"
```

This starts the API on port 8000, a worker and Redis.

### Linux

```bash
sudo apt install -y git-lfs python3-venv libgl1 libegl1 libgles2 redis-server
git lfs install
git clone https://github.com/obstinix/deeptrace.git
cd deeptrace
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-deploy.txt
export PYTHONPATH=src:.
python scripts/create_admin_key.py --name "my key"
uvicorn api.main:app --port 8000
```

### macOS

```bash
brew install git-lfs python@3.12 redis
git lfs install
git clone https://github.com/obstinix/deeptrace.git
cd deeptrace
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-deploy.txt
export PYTHONPATH=src:.
python scripts/create_admin_key.py --name "my key"
uvicorn api.main:app --port 8000
```

### Windows PowerShell

```powershell
git lfs install
git clone https://github.com/obstinix/deeptrace.git
cd deeptrace
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-deploy.txt
$env:PYTHONPATH = "src;."
python scripts/create_admin_key.py --name "my key"
uvicorn api.main:app --port 8000
```

### First request

The key is shown once. In a second terminal:

```bash
export DEEPTRACE_KEY=dt_your_key
curl -X POST http://localhost:8000/api/predict/image \
  -H "X-API-Key: $DEEPTRACE_KEY" \
  -F "file=@site/public/samples/stylegan.jpg;type=image/jpeg"
```

In PowerShell use `$env:DEEPTRACE_KEY = "dt_your_key"`, `curl.exe`, `$env:DEEPTRACE_KEY` and a backtick at the end of each line.

### Videos

Long videos need Redis and a worker. Start the worker next to the API, in the same folder and with the same `PYTHONPATH`:

```bash
celery -A celery_app worker --loglevel=info --concurrency=1 --queues=video,default
```

On Windows add `--pool=solo`, and run Redis in Docker: `docker run -d -p 6379:6379 redis:7-alpine`.

### Website

Needs Node.js 22.

```bash
cd site
npm ci
npm run dev
```

### Tests

```bash
pip install -r requirements-deploy.txt -r requirements-dev.txt onnx==1.22.0 onnxruntime==1.32.0
pytest
cd site
npm test
npm run build
npx playwright test --project=chromium
```

The browser tests use Google Chrome. The comparison with PyTorch needs its pictures first: `python tests/make_parity_fixtures.py --checkpoint checkpoints/efficientnet_b0/best.pth`.

## Use it

**On the website:** open [the site](https://obstinix.github.io/deeptrace/), guess which 12 of the 24 faces were made by a computer, then choose a photo or a sample further down and move the loupe. [Examine](https://obstinix.github.io/deeptrace/examine/) adds videos, a comparison of two pictures and notes as a PDF. [Break it](https://obstinix.github.io/deeptrace/break-it/) damages a photo until the answer flips.

**From a program:**

```python
import os

import requests

with open("photo.jpg", "rb") as file:
    answer = requests.post(
        "http://localhost:8000/api/predict/image",
        headers={"X-API-Key": os.environ["DEEPTRACE_KEY"]},
        files={"file": ("photo.jpg", file, "image/jpeg")},
        timeout=120,
    )
answer.raise_for_status()
for face in answer.json()["face_results"]:
    print(face["outcome"], face["p_fake"])
```

**With webhooks:** set `DEEPTRACE_WEBHOOK_KEY` on the server, register an address and check the signature of what arrives.

```bash
curl -X POST http://localhost:8000/api/webhooks \
  -H "X-API-Key: $DEEPTRACE_KEY" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/hooks/deeptrace", "events": ["job.completed"]}'
```

The docs have [every endpoint with recorded answers](https://obstinix.github.io/deeptrace/docs/api/), [receivers to copy](https://obstinix.github.io/deeptrace/docs/webhooks/#receivers-to-copy) and [how to run it safely](https://obstinix.github.io/deeptrace/docs/self-hosting/).

## Folders

```text
deeptrace
├── [api]           HTTP API: endpoints, keys, limits, webhooks
├── [worker]        video jobs, progress and events
├── [src]           the library: faces, crops, models, calibration, explanations
├── [training]      training, calibration, evaluation, export, settings
├── [scripts]       data preparation, reports, API recordings, first key
├── [checkpoints]   the three models with temperature and limits (Git LFS)
├── [reports]       every measurement, as JSON
├── [site]          the website: pages, guides, browser engine, browser tests
├── [tests]         Python tests and their drawn pictures
├── [docs]          the preview at the top of this page
└── [.github]       checks and the deployment
```

## Contributing

1. Install the project and both requirements files as shown above.
2. Make one change at a time and add a test for it.
3. Before you send it, run `ruff check src api training tests worker scripts celery_app.py`, `pytest`, and in `site` `npm test` and `npm run build`.
4. If you changed the API, run `python scripts/export_openapi.py`. If you changed a report, run `python scripts/summarise_reports.py`. Never type a number by hand.

Found a problem? [Open an issue](https://github.com/obstinix/deeptrace/issues) with the version, what you did and what happened. Leave out keys and pictures of people who did not agree. For a larger change, describe it in an issue first.

If the project helps you, a star makes it easier for others to find.

## References

1. T. Karras, S. Laine, T. Aila. [A Style-Based Generator Architecture for Generative Adversarial Networks](https://arxiv.org/abs/1812.04948). CVPR 2019.
2. H. Song, S. Huang, Y. Dong, W.-W. Tu. [Robustness and Generalizability of Deepfake Detection: A Study with Diffusion Models](https://arxiv.org/abs/2309.02218). 2023.
3. R. Rothe, R. Timofte, L. Van Gool. [DEX: Deep EXpectation of Apparent Age from a Single Image](https://doi.org/10.1109/ICCVW.2015.41). ICCV Workshops 2015.
4. R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752). CVPR 2022.
5. V. Bazarevsky, Y. Kartynnik, A. Vakunov, K. Raveendran, M. Grundmann. [BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs](https://arxiv.org/abs/1907.05047). 2019.
6. M. Tan, Q. V. Le. [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946). ICML 2019.
7. A. Dosovitskiy and others. [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929). 2020.
8. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599). ICML 2017.
9. I. Loshchilov, F. Hutter. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). ICLR 2019.
10. S.-Y. Wang, O. Wang, R. Zhang, A. Owens, A. A. Efros. [CNN-generated images are surprisingly easy to spot... for now](https://arxiv.org/abs/1912.11035). CVPR 2020.
11. R. R. Selvaraju and others. [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391). 2016.
12. S. Abnar, W. Zuidema. [Quantifying Attention Flow in Transformers](https://arxiv.org/abs/2005.00928). 2020.
13. M. T. Ribeiro, S. Singh, C. Guestrin. ["Why Should I Trust You?": Explaining the Predictions of Any Classifier](https://arxiv.org/abs/1602.04938). 2016.
14. S. Lundberg, S.-I. Lee. [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874). NIPS 2017.
15. D. Podell and others. [SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis](https://arxiv.org/abs/2307.01952). 2023. Used for six of the 24 new pictures.

Documentation: [PyTorch](https://pytorch.org/docs/stable/), [timm](https://huggingface.co/docs/timm), [MediaPipe Face Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector), [ONNX Runtime](https://onnxruntime.ai/docs/), [FastAPI](https://fastapi.tiangolo.com), [Celery](https://docs.celeryq.dev), [Redis](https://redis.io/docs/latest/), [Astro](https://docs.astro.build), [React](https://react.dev), [Playwright](https://playwright.dev).

## Licence and credits

The code is under the [MIT License](LICENSE). The models and the training pictures are not: they keep their own terms, below.

The training pictures are for non-commercial use, and the models follow those terms: research only. The BlazeFace model is Google's, under Apache 2.0. The fonts Schibsted Grotesk and Martian Mono are under the SIL Open Font License.

The twelve real portraits in the 24-picture check are free under CC0, from StockSnap. Their photographers are named [next to the pictures](https://obstinix.github.io/deeptrace/results/#check). The six StyleGAN faces in it come from a model that [OpenMMLab](https://github.com/open-mmlab/mmgeneration) trained. Landscapes and test charts on the site are drawn by a script in this repository.

Made by [obstinix](https://github.com/obstinix).
