# Chest X-ray Image Reconstruction

A reproducible deep learning experiment using PyTorch to reconstruct low-resolution chest X-rays from partially observed images. The project investigates whether a compact feedforward neural network can recover missing pixel intensities more effectively than simple imputation baselines.

The network is trained to reconstruct ChestMNIST images with approximately 40% of their pixels randomly removed. The repository includes the executed experimental notebook, training curves and quantitative and qualitative evaluation on the full held-out test set.

**Highlights:** 89.75% lower missing-pixel MSE than mean-fill imputation on 22,433 test images; mean SSIM of 0.861 for the raw network and 0.930 after preserving observed pixels.

> **Research and educational use only.** This model reconstructs pixel intensities at 28 × 28 resolution. It is not a diagnostic system and has not been clinically validated.

## Results

![Four held-out chest X-rays shown as original images, masked inputs, mean-fill reconstructions, raw network outputs and network outputs with known pixels preserved](figures/test_reconstructions.png)

*Figure 1. The first four test samples using fixed masks (not selected based on reconstruction quality). The raw network output recovers coarse image structure but is visibly smoothed. Copying observed intensities back into the reconstruction preserves measured information.*

### Quantitative evaluation

All methods use the same 22,433 held-out images and identical test masks. Scores are calculated on intensities normalised to [0, 1].

| Method | Whole-image MSE ↓ | Missing-pixel MSE ↓ | Missing-pixel MAE ↓ | PSNR (dB) ↑ | Mean SSIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-fill baseline | 0.120072 | 0.299798 | 0.493405 | 9.205576 | 0.207865 |
| Observed mean-fill baseline | 0.019513 | 0.048720 | 0.179841 | 17.096762 | 0.612186 |
| Raw network reconstruction | 0.004707 | **0.004992** | **0.051932** | 23.272465 | 0.860961 |
| Network + observed-pixel preservation | **0.001999** | **0.004992** | **0.051932** | **26.990935** | **0.929970** |

The network reduces missing-pixel MSE by **89.75%** relative to the mean-fill baseline, calculated as `(0.048720 - 0.004992) / 0.048720 × 100`. This is a relative reduction in reconstruction error, not a classification accuracy score.

The observed-pixel-preserving output copies the original observed intensities into the raw network output. It improves whole-image metrics without altering predictions at missing locations; consequently, missing-pixel MSE and MAE remain unchanged. Its SSIM of 0.930 should therefore be interpreted alongside the raw network's SSIM of 0.861.

Metrics:
- **MSE:** average squared pixel error over all pixels, or only missing pixels as indicated.
- **MAE:** average absolute error over missing pixels.
- **PSNR:** peak signal-to-noise ratio derived from aggregate whole-image MSE at a maximum intensity of 1; higher is better.
- **SSIM:** mean per-image structural similarity; higher is better.

### Training and convergence

![Training and validation mean squared error over 30 epochs, with best validation checkpoint marked at epoch 23](figures/training_curves.png)

*Figure 2. Training and validation loss during the recorded 30-epoch run on an NVIDIA Tesla T4 GPU.*

| Measurement | MSE |
| --- | ---: |
| Initial training loss (epoch 1) | 0.013140 |
| Final training loss (epoch 30) | 0.004541 |
| Best validation loss (epoch 23) | 0.004787 |
| Held-out test loss (raw network) | 0.004707 |

Training loss decreased by approximately 65.4% between epochs 1 and 30. Training and validation losses generally fall together, with validation fluctuations towards convergence and no large sustained generalisation gap in this run. The best checkpoint is selected using validation loss rather than the last epoch. The test split is used for final evaluation, not training or checkpoint selection.

## Dataset and methodology

[ChestMNIST](https://medmnist.com/) is a subset of MedMNIST v2 derived from NIH ChestX-ray14. This experiment uses greyscale 28 × 28 images and the supplied train, validation and test splits. Disease labels are not used.

| Split | Images |
| --- | ---: |
| Training | 78,468 |
| Validation | 11,219 |
| Test | 22,433 |
| Total | 112,120 |

### Corruption and reconstruction

1. Normalise image pixels by dividing by 255.
2. Generate a binary mask retaining approximately 60% of the pixels, with positions sampled without replacement.
3. Multiply the image by the mask to set missing intensities to zero.
4. Feed the masked image into the network and minimise whole-image MSE against the uncorrupted target.
5. Select the checkpoint with the lowest validation MSE, then evaluate it on the separate test set.

Training masks are randomly generated on access; validation and test masks are deterministic per image with separate seeds, ensuring comparable evaluation. The network receives the corrupted image, not the binary mask as a separate input channel.

The two baselines are zero fill (the masked input itself) and mean fill (each missing pixel is replaced by the mean intensity of the observed pixels in that image). The fourth evaluation method combines network predictions with unchanged observed pixels.

### Model architecture

A fully connected feedforward network flattens each input image, predicts 784 intensities and reshapes the output into a greyscale image.

```text
28 × 28 image → Flatten (784)
             → Linear 150 → Mish
             → Linear  50 → Mish
             → Linear  50 → Mish
             → Linear 150 → Mish
             → Linear 784 → Sigmoid
             → Reshape (1 × 28 × 28)
```

| Configuration | Value |
| --- | --- |
| Trainable parameters | 252,700 |
| Linear layer biases | Disabled |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.000001 |
| Loss function | Mean squared error |
| Batch size | 128 |
| Epochs | 30 |
| Main random seed | 42 |
| Recorded hardware | NVIDIA Tesla T4 (CUDA) |

## Getting started

The [executed notebook](medical_image_reconstruction.ipynb) is the main implementation. Its saved outputs can be inspected directly on GitHub or in Jupyter without retraining. No model weights or dataset archive are bundled.

### Option 1: Google Colab

1. Download the notebook from this repository and open it in [Google Colab](https://colab.research.google.com/).
2. Select a GPU runtime (Runtime → Change runtime type).
3. If a dependency is missing, install it in a new cell, e.g. `%pip install scikit-image`.
4. Keep `SMOKE_TEST = False` in the training configuration to reproduce the full experiment.
5. Run all cells in order.

The notebook automatically downloads the dataset from its official Zenodo record unless `chestmnist.npz` already exists in the working directory or in `data/`.

### Option 2: Local Jupyter environment

Download or clone your copy of this repository, then open a terminal in its root directory. Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell (run this instead)
# .venv\Scripts\Activate.ps1
```

For GPU acceleration, install mutually compatible PyTorch and torchvision builds using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) for your system before installing the remaining requirements. A CUDA GPU is optional; the notebook falls back to CPU.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

Open the notebook, select the environment's Python kernel and run all cells in order. The full experiment may take appreciably longer on CPU.

### Dataset, checkpoints and quick checks

- First-time execution requires internet access to install dependencies and download ChestMNIST. If automatic download fails, obtain [chestmnist.npz from Zenodo](https://zenodo.org/records/10519652) and place it in the repository root or `data/`. With dependencies and data already installed, subsequent runs can execute offline.
- Set `SMOKE_TEST = True` for a two-epoch pipeline check on small subsets (up to 1,024 train, 256 validation and 256 test images). These results are not comparable to the full experiment.
- Full runs save the best model and matching optimiser states separately to `checkpoints/full/`; smoke tests use `checkpoints/smoke/`. The notebook reloads them for evaluation.
- Seeds and deterministic cuDNN settings improve repeatability. Results may differ slightly by hardware and package versions. The original run did not record exact dependency versions; the requirements file specifies compatible minimum versions rather than a fully locked environment.

## Repository structure

```text
medical-image-reconstruction/
├── README.md
├── medical_image_reconstruction.ipynb  # Executed notebook with all saved outputs
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Local/generated files
└── figures/
    ├── test_reconstructions.png       # Original held-out comparison plot
    └── training_curves.png            # Original training/validation plot
```

## Limitations and future work

- **Resolution:** 28 × 28 images omit clinically important detail. Reconstructions may smooth, distort or invent anatomical features.
- **Synthetic corruption:** Randomly removed pixels are a controlled benchmark, not a simulation of all real-world imaging artefacts or missing regions.
- **Architecture:** A fully connected network does not explicitly exploit spatial locality. A convolutional autoencoder or U-Net would be a natural comparison in future work.
- **Input ambiguity:** Zero-valued observed pixels and missing pixels are not explicitly distinguished by the network input; an additional mask channel could address this.
- **Evaluation scope:** Results are from one dataset, one random seed configuration and one masking proportion. No external validation, uncertainty analysis or downstream diagnostic evaluation was performed.
- **Metric interpretation:** MSE, MAE, PSNR and SSIM quantify image similarity, not clinical accuracy. Preserving observed pixels improves overall scores without improving the predictions at the missing locations.

Future experiments could test different missing-pixel rates, contiguous masked regions, convolutional architectures and performance across multiple random seeds.

## Acknowledgements and data attribution

This project was adapted from an MSc Applied Computational Science and Engineering deep learning lab at Imperial College London. The feedforward architecture and training workflow build on the original implementation; the standalone experiment includes corrected masking, reproducible evaluation, baseline comparisons and results reporting.

The images used in the notebook and figures are derived from ChestMNIST (MedMNIST v2), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figures include modified/masked and reconstructed examples alongside originals. The dataset licence applies to the data, not necessarily to course-derived source code.

**Dataset reference:** Yang, J. et al. (2023). *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 10, 41. [MedMNIST project](https://medmnist.com/) · [Dataset archive](https://zenodo.org/records/10519652).

No software licence is asserted for course-derived materials. Confirm permission to publish or redistribute retained course material before making the repository public.
