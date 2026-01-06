import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.functional import F

from .utils import _get_device
from .models import AnalyticCNN, SiameseNN
from .losses import elbo_loss, contrastive_loss
import math

def evaluate_siamese(model: SiameseNN, siamese_val_loader: DataLoader):
    model.eval()
    device = _get_device(model)

    total_loss = 0
    total_samples = 0

    with torch.inference_mode():
        for x1, x2, y1, y2 in siamese_val_loader:
            x1, y1, x2, y2 = x1.to(device, non_blocking=True), y1.to(device, non_blocking=True), x2.to(device, non_blocking=True), y2.to(device, non_blocking=True)
            pair_labels = (y1 == y2).float()

            z1 = model.embed(x1)
            pred1 = model.fc(z1)
            z2 = model.embed(x2)
            pred2 = model.fc(z2)
            loss = contrastive_loss(z1, z2, pair_labels)
            loss += 0.5 * (F.cross_entropy(pred1, y1) + F.cross_entropy(pred2, y2))

            batch_size = x1.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples

def evaluate_elbo(model: AnalyticCNN, val_loader: DataLoader):
    model.eval()
    device = _get_device(model)

    total_loss = 0
    total_samples = 0

    N = len(val_loader.dataset)

    with torch.inference_mode():
        for x, y in val_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            phi_x = model.phi(x)
            loss = elbo_loss(N, model.M, torch.exp(model.log_S), phi_x, y)

            batch_size = x.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        return total_loss / total_samples

def evaluate_regression(model: AnalyticCNN, val_loader: DataLoader):
    model.eval()
    device = _get_device(model)

    total_loss = 0
    total_samples = 0

    with torch.inference_mode():
        for x, y in val_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            y = F.one_hot(y.squeeze(-1), num_classes=10).float()
            output = model(x)
            batch_size = x.size(0)
            total_loss += F.mse_loss(output, y).item() * batch_size
            total_samples += batch_size

        return total_loss / total_samples

def evaluate(model, val_loader: DataLoader):
    model.eval()
    device = _get_device(model)

    total_loss = 0
    total_samples = 0
    with torch.inference_mode():
        for x,y in val_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            output = model(x) #(B,C) or (T,B,C)
            batch_size = y.size(0) # (B,C)

            if output.dim() == 3:
                # MC case output: (T,B,C) logits
                probs = torch.softmax(output, dim=-1) #(T,B,C)
                probs = probs.mean(dim=0) #(B,C) probabilities
                log_probs = probs.clamp_min(1e-12).log()
                loss = F.nll_loss(log_probs, y, reduction="sum")
            else:
                # Normal case output: (B, C) logits
                loss = F.cross_entropy(output, y, reduction="sum")

        total_loss += loss.item()
        total_samples += batch_size

        return total_loss / total_samples

def test_siamese_accuracy(model: SiameseNN, test_siamese_loader: DataLoader):
    model.eval()
    device = _get_device(model)

    correct = 0
    total_samples = 0
    with torch.inference_mode():
        for x1, x2, y1, y2 in test_siamese_loader:
            x1, x2, y1, y2 = x1.to(device, non_blocking=True), x2.to(device, non_blocking=True), y1.to(device, non_blocking=True), y2.to(device, non_blocking=True)
            pair_label = (y1 == y2).float()

            z1, z2 = model.embed(x1), model.embed(x2)
            dist = torch.norm(z1-z2, dim=-1)
            preds = (dist < 1).float()

            correct += (preds == pair_label).sum().item()
            total_samples += pair_label.size(0)

    correct = float(correct)
    accuracy = 100.0 * correct / total_samples
    return accuracy

def test_accuracy(model: nn.Module, test_loader: DataLoader):
    model.eval()
    device = _get_device(model)

    correct = 0
    total_samples = 0
    with torch.inference_mode():
        for data, target in test_loader:
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)

            output = model(data)
            if output.dim() == 3:
                output = torch.softmax(output, dim=-1)
                output = output.mean(dim=0) #(B,C)

            predicted = output.argmax(dim=-1, keepdim=True) # C dimension (B,C) or (T,B,C)
            correct += predicted.eq(target.view_as(predicted)).sum()
            total_samples += data.size(0)

    correct = float(correct)
    accuracy = 100.0 * correct / total_samples
    return accuracy

def RMSE(model: nn.Module, test_loader: DataLoader):
    model.eval()
    device = _get_device(model)

    total_loss = 0
    total_samples = 0
    with torch.inference_mode():
        for data, target in test_loader:
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            target = F.one_hot(target.squeeze(-1), num_classes=10).float()
            output = model(data)
            loss = F.mse_loss(output, target)
            total_loss += loss.item() * data.size(0)
            total_samples += data.size(0)

    return math.sqrt(total_loss / total_samples)