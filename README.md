# Physics-Aware Zero-Shot CT Sinogram Denoising

## Abstract

Low-dose computed tomography (CT) imaging remains a persistent challenge, especially under heterogeneous acquisition conditions. Zero-shot learning, which enables models to learn directly from individual images without external supervision, represents a compelling approach to mitigate distribution mismatches arising from variations in scanner hardware, imaging protocols, and patient demographics. However, most existing zero-shot approaches employ down-sampling operations that reduce spatial resolution and cause domain shifts, which become particularly evident when applied to raw sinogram data. 

Here, we propose a **physics-aware zero-shot CT denoising framework** to exploit the conjugate symmetry property intrinsic to CT sinograms. Conjugate X-ray pencil beams traverse identical anatomical paths and ideally yield the same expected attenuation values but with independent noise realizations. By randomly mapping sinogram values between conjugate-ray pairs, we synthesize structurally consistent yet noise-diverse sinogram pairs, enabling self-supervised network training without external data. 

## Installation

Please install [PyTorch](https://pytorch.org/) before using the code.

## Usage

### 1. Our Method

Run the preprocessing script to generate the data, followed by the main denoising script:

```bash
# Step 1: Preprocess raw sinograms
python PZL_preprocessing.py <raw_sinogram_folder> <output_sinogram_folder_for_PZL>

# Step 2: Run the denoising network
python PZL.py <sinogram_folder_for_PZL> <output_results_folder>
```
### 2. Running Compared Methods
You can run the baseline methods using the following commands:

```bash
python N2F.py <raw_sinogram_folder> <output_results_folder>

python ZSN2N.py <raw_sinogram_folder> <output_results_folder>

python noise2noise_clean.py <raw_sinogram_folder> <reference_sinogram_folder> <output_results_folder>
```

### Reconstruction
The sinogram can be reconstructed by any reconstruction methods using the parameters in PZL_preprocessing.py.
