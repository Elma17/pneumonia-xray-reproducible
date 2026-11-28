# Reproducible Pneumonia Classification on Chest X-rays

A small, **fully reproducible** deep-learning baseline for detecting pneumonia in pediatric chest X-rays
([PneumoniaMNIST](https://medmnist.com/), MedMNIST v2).

The goal is not a state-of-the-art number. The goal is a result that is **trustworthy**:
anyone can re-run one command and get the *same* numbers, reported honestly over several seeds with
clinically meaningful metrics.

## Why reproducibility?

Medical-imaging AI papers often report a single run from a single random seed. That number can be lucky,
and re-running the same code can give a different model. This project controls every source of randomness and
**checks itself**:

| Source of randomness | How it is controlled (`src/reproducibility.py`) |
|---|---|
| weight init, augmentation, dropout | `random`, `numpy`, `torch` seeded |
| data shuffle order and worker processes | seeded `torch.Generator` + `worker_init_fn` |
| non-deterministic GPU kernels | `cudnn.deterministic`, `use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG` |
| software versions | Python / PyTorch / CUDA / GPU saved with every result |

`python train.py --verify` re-trains seed 0 from scratch and compares a **SHA-256 fingerprint of the final weights**.
The run fails if the two are not bit-identical.

## Evaluation protocol (fixed before seeing test results)

- Official MedMNIST train / val / test split (4,708 / 524 / 624 images), not re-shuffled.
- Class-weighted cross-entropy, because the training set is ~74% pneumonia.
- **Model selection on validation AUC only.** The test set is evaluated **once per seed**.
- Metrics: accuracy, AUC, **sensitivity** (sick patients caught), **specificity** (healthy patients cleared), F1.
- 3 seeds, reported as mean ± standard deviation.

## Results

ResNet-18 trained from scratch, 128×128 px, 20 epochs, seeds 0/1/2, Kaggle T4 GPU.

> _Results to be added after the Kaggle run (see `results/resnet18_128px/summary.md`)._

## Repository layout

```
train.py                    # entry point: train + evaluate over seeds, optional --verify
src/reproducibility.py      # seeding, deterministic kernels, environment fingerprint
src/data.py                 # PneumoniaMNIST loading and (anatomy-preserving) augmentation
src/model.py                # SmallCNN (CPU-friendly) and ResNet-18 (1-channel input)
src/metrics.py              # sensitivity / specificity / AUC, ROC + confusion-matrix plots
kaggle/run_on_kaggle.ipynb  # runs the full experiment on a Kaggle GPU and shows the figures
results/                    # summary.md, summary.json, per-seed JSON and plots
```

## How to run

```bash
pip install -r requirements.txt

# full experiment (GPU recommended, ~15-20 min on a T4)
python train.py --model resnet18 --size 128 --epochs 20 --seeds 0 1 2 --verify

# quick CPU smoke test (~30 s)
python train.py --model smallcnn --size 28 --epochs 2 --subset 400 --seeds 0 --verify
```

Or open `kaggle/run_on_kaggle.ipynb` on Kaggle (GPU T4, Internet on) and run all cells.

## Limitations

- PneumoniaMNIST images are downsampled (max 224 px), much lower resolution than clinical radiographs.
- Single-source pediatric data (one hospital), so there is no evidence of generalization to adults or other scanners.
- Bit-level reproducibility holds for the *same* hardware and software versions. Across GPUs or versions, expect
  small differences, which is why the environment is recorded.

## References

- Yang, J. et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 2023.
- Kermany, D. et al. *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell, 2018.
- PyTorch documentation: [Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html).
