# Training log

Written by `scripts/summarise_reports.py` from the files in `reports/`. Every model was trained on StyleGAN faces and real photos, and every choice was made on validation pictures. Results on the test sets are in the [README](README.md#results).

Earlier entries were withdrawn: they described runs whose reports are missing, and results that were measured on synthetic test data.

# Final models

## EfficientNet-B0

| | |
|---|---|
| Model | EfficientNet-B0, 4.0 million parameters |
| Computer | NVIDIA GeForce RTX 5070 Laptop GPU, PyTorch 2.11.0+cu128 |
| Settings | 15 of 15 epochs, batch 64 in 1 part(s), learning rate 2e-05 to 5e-05 for the backbone and 0.0001 for the last layer |
| Time | 46 minutes of training |
| Best epoch | 12, validation AUC 0.99976 |
| Validation | balanced accuracy 99.59% (99.49% to 99.68%), 99.53% of fakes caught, 0.35% of real photos wrongly flagged |

## EfficientNet-B3

| | |
|---|---|
| Model | EfficientNet-B3, 11.5 million parameters |
| Computer | NVIDIA GeForce RTX 5070 Laptop GPU, PyTorch 2.11.0+cu128 |
| Settings | 10 of 10 epochs, batch 32 in 2 part(s), learning rate 2e-05 to 5e-05 for the backbone and 0.0001 for the last layer |
| Time | 104 minutes of training |
| Best epoch | 7, validation AUC 0.99999 |
| Validation | balanced accuracy 99.90% (99.85% to 99.95%), 99.86% of fakes caught, 0.05% of real photos wrongly flagged |

## ViT-B/16

| | |
|---|---|
| Model | ViT-B/16, 85.8 million parameters |
| Computer | NVIDIA GeForce RTX 5070 Laptop GPU, PyTorch 2.11.0+cu128 |
| Settings | 10 of 10 epochs, batch 32 in 2 part(s), learning rate 2e-06 to 2e-05 for the backbone and 0.0001 for the last layer |
| Time | 86 minutes of training |
| Best epoch | 9, validation AUC 1.00000 |
| Validation | balanced accuracy 99.96% (99.93% to 99.99%), 99.93% of fakes caught, 0.01% of real photos wrongly flagged |

## Combining the models

The best combination (logistic regression over all models) differs from the best single model (ViT-B/16) by +0.02 points of balanced accuracy on damaged validation pictures, 95% interval -0.03 to +0.08. That is not a clear gain, so it is not used.

# Experiments

One change at a time. A change is kept only if something improves beyond the 95% intervals and nothing gets worse beyond them.

## `b0-1-baseline`

| | |
|---|---|
| Model | EfficientNet-B0, 4.0 million parameters |
| Computer | NVIDIA GeForce RTX 5070 Laptop GPU, PyTorch 2.11.0+cu128 |
| Settings | 15 of 15 epochs, batch 64 in 1 part(s), learning rate 2e-05 to 5e-05 for the backbone and 0.0001 for the last layer |
| Time | 75 minutes of training |
| Best epoch | 14, validation AUC 0.99986 |
| Validation | balanced accuracy 99.68% (99.59% to 99.75%), 99.60% of fakes caught, 0.25% of real photos wrongly flagged |

## `b0-2-noise`

Change against `b0-1-baseline`: noise augmentation: p 0.25 to 0.35, sigma up to 9 to 22. Clearly better: `noise_sigma_15`. Clearly worse: nothing. **Kept.**

| | |
|---|---|
| Model | EfficientNet-B0, 4.0 million parameters |
| Computer | NVIDIA GeForce RTX 5070 Laptop GPU, PyTorch 2.11.0+cu128 |
| Settings | 15 of 15 epochs, batch 64 in 1 part(s), learning rate 2e-05 to 5e-05 for the backbone and 0.0001 for the last layer |
| Time | 46 minutes of training |
| Best epoch | 12, validation AUC 0.99976 |
| Validation | balanced accuracy 99.59% (99.49% to 99.68%), 99.53% of fakes caught, 0.35% of real photos wrongly flagged |

## `b0-3-framing`

Change against `b0-2-noise`: framing augmentation: zoom up to 1.08 to 1.45. Clearly better: `crop_85pct`, `crop_70pct`. Clearly worse: `downscale_quarter`, `blur_sigma_2`. **Not kept.**

| | |
|---|---|
| Model | EfficientNet-B0, 4.0 million parameters |
| Computer | NVIDIA GeForce RTX 5070 Laptop GPU, PyTorch 2.11.0+cu128 |
| Settings | 15 of 15 epochs, batch 64 in 1 part(s), learning rate 2e-05 to 5e-05 for the backbone and 0.0001 for the last layer |
| Time | 43 minutes of training |
| Best epoch | 10, validation AUC 0.99983 |
| Validation | balanced accuracy 99.47% (99.36% to 99.57%), 99.42% of fakes caught, 0.48% of real photos wrongly flagged |

## `shuffled-labels`

A check for cheating: the labels were shuffled, so the model must not learn anything. An AUC near 0.5 or below is the right result.

| | |
|---|---|
| Model | EfficientNet-B0, 4.0 million parameters |
| Computer | NVIDIA GeForce RTX 5070 Laptop GPU, PyTorch 2.11.0+cu128 |
| Settings | 3 of 3 epochs, batch 64 in 1 part(s), learning rate 2e-05 to 5e-05 for the backbone and 0.0001 for the last layer |
| Time | 5 minutes of training |
| Best epoch | 2, validation AUC 0.47042 |
