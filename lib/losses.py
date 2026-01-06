import torch
import torch.nn.functional as F

def elbo_loss(N, M, S, phi_x, y):
    B, H = phi_x.shape
    H_M, C = M.shape
    assert H == H_M
    assert S.shape == M.shape

    Y = F.one_hot(y, num_classes=C).float()
    pred = phi_x @ M

    sq_err = (Y - pred).pow(2).sum(dim=1)   # (B,C) -> (B,)
    data_term = sq_err.mean()

    sigma2 = S**2
    diag_SS = sigma2.sum(dim=1)             # (H,)

    quad = (phi_x**2) @ diag_SS             # (B,)
    quad_term = quad.mean()

    kl_elem = sigma2 + M**2 - 1 - torch.log(sigma2 + 1e-8)
    kl_full = kl_elem.sum()                 # global KL

    kl_scaled = kl_full / N

    return data_term + quad_term + kl_scaled

def contrastive_loss(z1, z2, label, margin=1.0):
    sqdist = (z1 - z2).pow(2).sum(dim=-1) #(B,)
    dist = (sqdist + 1e-12).sqrt()

    pos = label * sqdist

    neg = (1.0 - label) * F.relu(margin - dist)**2

    loss = 0.5 * (pos + neg).mean()
    return loss