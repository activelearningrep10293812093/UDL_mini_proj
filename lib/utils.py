import torch
import torch.nn as nn
import numpy as np
import random

def _get_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device

def set_all_seeds(seed: int = 0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)