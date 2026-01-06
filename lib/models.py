import torch
import torch.nn as nn
import torch.nn.functional as F

class AnalyticCNN(nn.Module):
    def __init__(self, num_classes=10, s: float = 1.0, sigma: float = 1.0):
        super().__init__()
        self.H = 128
        self.C = num_classes
        self.s = s
        self.sigma = sigma

        # For analytic inference
        self.Gamma = None
        self.M = nn.Parameter(torch.zeros(128, num_classes))
        self.log_S = nn.Parameter(torch.zeros(128, num_classes))
        self.reset_parameters()

        self.phi = nn.Sequential(
            nn.Conv2d(1, 32, 4),  # 28x28 -> 25x25
            nn.ReLU(),
            nn.Conv2d(32, 32, 4),  # 25x25 -> 22x22
            nn.ReLU(),
            nn.MaxPool2d(2),  # 22x22 -> 11x11

            nn.Flatten(),
            nn.Linear(32 * 11 * 11, 128),
            nn.ReLU(),
        )

        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.phi(x)
        logits = self.fc2(x)
        return logits

    @torch.inference_mode()
    def build_gamma(self, loader, device=None):
        if device is None:
            device = next(self.parameters()).device

        Gamma = torch.zeros((self.H, self.H), dtype=torch.float32, device=device)
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            phi = self.phi(x)  # (B,H)
            Gamma += phi.T @ phi  # (H,B) * (B,H) = (H,H)
        self.Gamma = 1 / self.s ** 2 * torch.eye(self.H, device=device) + 1 / self.sigma ** 2 * Gamma

    def reset_parameters(self):
        torch.nn.init.xavier_normal_(self.M)
        torch.nn.init.constant_(self.log_S, 1.0)

class BNN(nn.Module):
    def __init__(self, num_classes=10, uses_mc: bool = True, T=20):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Conv2d(1, 32, 4),
            nn.ReLU(),
            nn.Conv2d(32, 32, 4),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            nn.Flatten(),
            nn.Linear(32*11*11, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

        self.uses_mc = uses_mc
        self.T = T

    def set_uses_mc(self, flag: bool = True):
        self.uses_mc = flag

    def _enable_dropout(self):
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    def train(self, mode: bool = True):
        super().train(mode)

        if not mode and self.uses_mc:
            self._enable_dropout()

        return self

    def _forward_once(self, x):
        return self.embedding(x)

    def _forward_mc(self, x):
        return torch.stack([self._forward_once(x) for _ in range(self.T)], dim=0)

    def forward(self, x):
        if self.training:
            return self._forward_once(x)

        if self.uses_mc:
            return self._forward_mc(x)
        else:
            return self._forward_once(x)

class SiameseNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Conv2d(1, 32, 4),  # 28x28 -> 25x25
            nn.ReLU(),
            nn.Conv2d(32, 32, 4),  # 25x25 -> 22x22
            nn.ReLU(),
            nn.MaxPool2d(2),  # 22x22 -> 11x11
            nn.Dropout(p=0.25),
            nn.Flatten(),
            nn.Linear(32 * 11 * 11, 128),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(128, 128),
        )

        self.fc = nn.Linear(128, 10)

    def embed(self, x):
        z = self.embedding(x)
        z = F.normalize(z, dim=-1)
        return z

    def forward(self, x):
        return self.fc(self.embed(x))

    def predict(self, x1, x2):
        z1, z2 = self.embed(x1), self.embed(x2) # (B, embed_dim), #(B, embed_dim)
        dist = torch.norm(z1-z2, dim=-1) # (B,)
        return (dist < 1).float() # (B,)