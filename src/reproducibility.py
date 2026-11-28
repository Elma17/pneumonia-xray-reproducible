"""Everything needed to make a training run repeatable.

A deep-learning run has several hidden sources of randomness:
  1. Python's `random`, NumPy and PyTorch random number generators
     (weight initialisation, augmentation, dropout).
  2. The DataLoader shuffle order and its worker processes.
  3. Non-deterministic GPU kernels (cuDNN picks the fastest algorithm,
     and some of those use atomic adds whose order changes run to run).

`seed_everything` pins all three. `environment_info` records the software
versions, because the same seed can give different numbers on a
different PyTorch/CUDA version, so a result is only reproducible together
with its environment.
"""

import os
import platform
import random
import sys

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> torch.Generator:
    """Seed all RNGs and (optionally) force deterministic GPU kernels.

    Returns a torch.Generator to pass to the DataLoader so that the
    shuffle order is also fixed by the seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA on all devices
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        # Required by cuBLAS for deterministic matrix multiplies on CUDA >= 10.2
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False  # benchmark mode picks kernels by timing -> varies
        torch.use_deterministic_algorithms(True)

    g = torch.Generator()
    g.manual_seed(seed)
    return g


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker its own deterministic seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def environment_info() -> dict:
    """Software/hardware fingerprint saved next to every result."""
    import medmnist
    import sklearn

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "medmnist": medmnist.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["gpu"] = torch.cuda.get_device_name(0)
    return info
