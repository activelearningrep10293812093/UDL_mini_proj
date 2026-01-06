from collections import Counter

import torch.nn as nn
import torch
import torch.nn.functional as F

from .data import append_loader, append_pseudo_loader
from .models import AnalyticCNN, BNN, SiameseNN
from .utils import _get_device

# Analytic CNNs
def predictive_variance_VI(model: AnalyticCNN, x: torch.Tensor, sigma=0.1):
    C = model.C
    S = torch.exp(model.log_S)

    with torch.inference_mode():
        phi_X = model.phi(x) # (B,H)
        if phi_X.dim() == 1:
            phi_X = phi_X.unsqueeze(0)  # ensures (1,H)

        diag_SS = (S ** 2).sum(dim=1) # (H,C) -> (H,) \sum_c S^2_{hc}
        quad = (diag_SS * (phi_X ** 2)).sum(dim=-1) # \sum_h phi(x)_h^2 \sum_c S^2_{hc}
        return C * sigma ** 2 + quad

def predictive_variance_gamma(model: AnalyticCNN, x: torch.Tensor, sigma=0.1):
    C = model.C

    if model.Gamma is None:
        raise ValueError('Gamma must be defined!')

    with torch.inference_mode():
        phi_X = model.phi(x)
        if phi_X.dim() == 1:
            phi_X = phi_X.unsqueeze(0) # ensures (1,H)

        # Solve Gamma A = phi(X)^T meaning A = Gamma^{-1}phi(X)^T shape (H,B)
        A = torch.linalg.solve(model.Gamma, phi_X.T)
        # Vector quad_i = phi(x_i)^T Gamma^{-1} phi(x_i)
        quad = (phi_X * A.T).sum(dim=1)
        return C * (sigma**2  + quad)

# BNNs
def BALD(model: BNN, x):
    logits = model(x)  # (T, B, C)
    if logits.dim() != 3:
        logits = logits.unsqueeze(0) #(B,C) -> (1,B,C)

    p = torch.softmax(logits, dim=-1)
    p_bar = torch.mean(p, dim=0)  # (B,C)

    H_p_bar = -torch.sum(p_bar * torch.log(p_bar), dim=-1)  # (B,)
    H_t = torch.sum(-p * torch.log(p), dim=-1)  # (T, B)
    E_H_t = torch.mean(H_t, dim=0)  # (B,)

    return H_p_bar - E_H_t
    # -\sum_{c} (\frac 1 T \sum_t \hat p^t_c) \log(\frac 1 T \sum_t \hat p^t_c) + 1/T \sum_{t,c} \hat p^t_c \log(\hat p^t_c)

def variation_ratio(model: BNN, x):
    logits = model(x)  # (T, B, C)
    if logits.dim() != 3:
        logits = logits.unsqueeze(0)  # (B,C) -> (1,B,C)

    p = torch.softmax(logits, dim=-1)
    p_bar = torch.mean(p, dim=0)  # (B, C)
    return 1.0 - torch.max(p_bar, dim=-1)[0]  # (B,)

def entropy(model: BNN, x):
    logits = model(x)  # (T, B, C)
    if logits.dim() != 3:
        logits = logits.unsqueeze(0)  # (B,C) -> (1,B,C)

    p = torch.softmax(logits, dim=-1)
    p_bar = torch.mean(p, dim=0)  # (B, C)

    return -torch.sum(p_bar * torch.log(p_bar), dim=-1)

def mean_std(model: BNN, x):
    logits = model(x)  # (T, B, C)
    if logits.dim() != 3:
        logits = logits.unsqueeze(0)  # (B,C) -> (1,B,C)

    p = torch.softmax(logits, dim=-1)

    return torch.sqrt(torch.mean(p**2, dim=0) - torch.mean(p, dim=0)**2 + 1e-4).mean(dim=-1)
    # (T,B,C) -> (B,C) -> (B,)

def random_acquisition(_model: BNN, x):
    B = x.shape[0]
    return torch.rand(B, device=x.device)

def acquire_topk_scores(model: nn.Module, working_loader, pool_loader, acquisition_function, k=10):
    model.eval()
    device = _get_device(model)

    scores = []
    with torch.inference_mode():
        for x, _ in pool_loader:
            x = x.to(device, non_blocking=True)
            score = acquisition_function(model, x)
            scores.append(score)

    scores = torch.cat(scores, dim=0)

    idx_tensor = torch.as_tensor(
        working_loader.dataset.indices,
        device=scores.device
    )
    scores[idx_tensor] = float("-inf")

    _, top_10_indices = torch.topk(scores, k)
    top_10_indices: list = top_10_indices.cpu().tolist()  # TRUE INDICES IN train_dataset

    return append_loader(working_loader, pool_loader, top_10_indices)

# SiameseNNs
def _precompute_embeddings(model: SiameseNN, working_loader):
    model.eval()
    device = _get_device(model)

    work_embds = []
    work_labels = []
    with torch.inference_mode():
        for x, y in working_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            z = model.embed(x)
            work_embds.append(z)
            work_labels.append(y)

    work_embds = torch.cat(work_embds, dim=0)
    work_labels = torch.cat(work_labels, dim=0)

    return work_embds, work_labels

def _compute_pseudo_mask_and_labels(model: SiameseNN, x_pool, z_work, work_labels, dist_threshold: float, conf_threshold: float):
    z_pool = model.embed(x_pool)  # (Bp, D)
    logits_pool = model.forward(x_pool)  # (Bp, C)
    probs_pool = F.softmax(logits_pool, dim=-1)
    conf_pool, pred_labels_pool = probs_pool.max(dim=-1)  # (Bp,), (Bp,)

    dist_matrix = torch.cdist(z_pool, z_work)  # (Bp, N_work)
    min_dist, nn_idx = dist_matrix.min(dim=1)
    nn_labels = work_labels[nn_idx]  # (Bp,)

    close = (min_dist < dist_threshold)
    same_class = (pred_labels_pool == nn_labels)
    confident = (conf_pool >= conf_threshold)

    mask = close & same_class & confident  # (Bp,)
    return mask, nn_labels

def _accumulate_pseudo_from_batch(mask, batch_pool_indices, nn_labels, used_indices, new_indices, new_labels, class_counts: Counter, max_per_class: int = 10):
    if not mask.any():
        return

    selected_positions = mask.nonzero(as_tuple=False).view(-1).tolist()
    for pos in selected_positions:
        pool_idx = batch_pool_indices[pos]
        label = int(nn_labels[pos].item())

        if class_counts[label] >= max_per_class:
            continue

        if pool_idx not in used_indices:
            new_indices.append(pool_idx)
            new_labels.append(label)
            used_indices.add(pool_idx)
            class_counts[label] += 1

def acquire_pseudo_labels(model: SiameseNN, pool_loader, working_loader, pseudo_loader, dist_threshold = 0.5, conf_threshold = 0.9):
    device = _get_device(model)

    z_work, work_labels = _precompute_embeddings(model, working_loader)

    used_indices = set(working_loader.dataset.indices) | set(pseudo_loader.dataset.indices)

    new_indices = []
    new_labels = []
    class_counts = Counter()
    max_per_class = 10

    model.eval()
    offset = 0
    with torch.inference_mode():
        for batch_idx, (x_pool, _) in enumerate(pool_loader): # !! NOT allowed to use label !!
            x_pool = x_pool.to(device, non_blocking=True) # (Bp, D)
            Bp = x_pool.size(0)

            batch_pool_indices = list(range(offset, offset+Bp))

            mask, nn_labels = _compute_pseudo_mask_and_labels(model, x_pool,z_work, work_labels, dist_threshold, conf_threshold)

            _accumulate_pseudo_from_batch(mask, batch_pool_indices, nn_labels, used_indices, new_indices, new_labels, class_counts, max_per_class)

            offset += Bp

    if len(new_indices) > 0:
        new_pseudo_loader = append_pseudo_loader(
            pseudo_loader,
            pool_loader,
            new_indices,
            new_labels,
            batch_size=pseudo_loader.batch_size,
            num_workers=pseudo_loader.num_workers
        )
    else:
        new_pseudo_loader = pseudo_loader
    return new_pseudo_loader, len(new_indices)