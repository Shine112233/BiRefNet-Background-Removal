# BiRefNet-Background-Removal
Automated batch background removal toolkit using BiRefNet model.
# BiRefNet Background Removal Toolkit

An automated Python script for batch image background removal using the **BiRefNet** (`ZhengPeng7/BiRefNet`) model via Hugging Face.

## Features
- **Batch Processing**: Automatically scans and processes supported images (`.jpg`, `.png`, `.webp`, etc.) in the script directory.
- **Smart Skip Mechanism**: Automatically skips images that have already been processed (`output_*.png`) to avoid duplicate computations.
- **CPU & GPU Support**: Fully optimized for CUDA with a built-in CPU fallback mechanism (`model.float()`).

---

## Installation & Setup

1. Clone or download this repository.
2. Install the required Python dependencies:

```bash
pip install torch torchvision pillow transformers
```

How to Run

Place your input images in the same directory as run_birefnet.py.

Run the script from your terminal or command prompt:
```bash
python run_birefnet.py
```
The transparent background outputs will be saved in the same directory with an output_ prefix (e.g., output_bird.png).
