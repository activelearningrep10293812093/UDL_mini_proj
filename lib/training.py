import torch
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from copy import deepcopy
from tqdm.auto import tqdm

from .eval import evaluate, evaluate_regression, evaluate_elbo, evaluate_siamese
from .utils import _get_device
from .models import AnalyticCNN, SiameseNN
from .losses import elbo_loss, contrastive_loss

def _eval_val_for_early_stopping(model, val_loader, best_val_loss, best_state, bad_epochs, eval_fn, delta=1e-4):
    val_loss = eval_fn(model, val_loader)
    if val_loss < best_val_loss - delta:
        best_val_loss = val_loss
        best_state = deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1

    return best_val_loss, best_state, bad_epochs

def _train_epoch(model, train_loader: DataLoader, optimizer: Optimizer,  epoch: int, disable_logs: bool):
    model.train()
    device = _get_device(model)

    bar = tqdm(train_loader, desc=f"Epoch {epoch}", dynamic_ncols=True, disable=disable_logs)

    running_loss = 0.0
    n = 0

    for x,y in bar:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        output = model(x)
        loss = F.cross_entropy(output, y)
        loss.backward()
        optimizer.step()

        batch_size = x.size(0)
        running_loss += loss.item() * batch_size
        n += batch_size

        if bar.n % 20 == 0:
            bar.set_postfix(loss=f"{running_loss / n:.4f}")

def train(model, train_loader: DataLoader, val_loader: DataLoader, optimizer: Optimizer, max_epochs=50, train_epoch_fn = _train_epoch, eval_fn = evaluate, patience=5, disable_logs=False): # with early stopping
    best_val_loss = float("inf")
    best_state = None
    patience = patience
    bad_epochs = 0

    for epoch in range(1, max_epochs + 1):
        train_epoch_fn(model, train_loader, optimizer, epoch, disable_logs)

        best_val_loss, best_state, bad_epochs = _eval_val_for_early_stopping(model, val_loader, best_val_loss, best_state, bad_epochs, eval_fn)

        if bad_epochs >= patience:
            if patience > 5: # Siamese
                print(f"Took {epoch} total epochs to train SNN, stopped early")
            break

        if epoch == max_epochs and patience > 5:  # Siamese
            print(f"Took {epoch} total epochs to train SNN, stopped early")

    model.load_state_dict(best_state)
    return best_val_loss

def _train_epoch_regression(model, train_loader: DataLoader, optimizer: Optimizer, epoch: int, disable_logs: bool):
    model.train()
    device = _get_device(model)

    bar = tqdm(train_loader, desc=f"Epoch {epoch}", dynamic_ncols=True, disable=disable_logs)

    running_loss = 0.0
    n = 0

    for x, y in bar:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        y = F.one_hot(y.squeeze(-1), num_classes=10).float()
        optimizer.zero_grad(set_to_none=True)
        output = model(x)
        loss = F.mse_loss(output, y)
        loss.backward()
        optimizer.step()

        batch_size = x.size(0)
        running_loss += loss.item() * batch_size
        n += batch_size

        if bar.n % 20 == 0:
            bar.set_postfix(loss=f"{running_loss / n:.4f}")

def train_regression(model, train_loader: DataLoader, val_loader: DataLoader, optimizer: Optimizer, max_epochs=50, disable_logs=False):
    best_val_loss = train(model, train_loader, val_loader, optimizer, max_epochs, _train_epoch_regression, evaluate_regression, disable_logs=disable_logs)
    return best_val_loss

def _train_epoch_VI(model: AnalyticCNN, train_loader: DataLoader, optimizer: Optimizer, epoch: int, disable_logs = False):
    model.train()
    device = _get_device(model)

    running_loss = 0.0
    n = 0

    bar = tqdm(train_loader, desc=f"Epoch {epoch}", dynamic_ncols=True, disable=disable_logs)

    N = len(train_loader.dataset)

    for x, y in bar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        phi_x = model.phi(x)
        loss = elbo_loss(N, model.M, torch.exp(model.log_S), phi_x, y)

        loss.backward()
        optimizer.step()

        batch_size = x.size(0)
        running_loss += loss.item() * batch_size
        n += batch_size

        if bar.n % 20 == 0:
            bar.set_postfix(loss=f"{running_loss / n:.4f}")

def train_with_VI(model: AnalyticCNN, train_loader: DataLoader, val_loader: DataLoader, optimizer: Optimizer, max_epochs=50, disable_logs=False):
    train_regression(model, train_loader, val_loader, optimizer, max_epochs, disable_logs=disable_logs) # trains model.phi
    phi = model.phi
    for p in phi.parameters():
        p.requires_grad_(False) # Freeze phi parameters permanently (ignored by model.train)
    model.fc2.requires_grad_(False) # Also freeze W
    M_logS_optim = torch.optim.AdamW([model.M, model.log_S], lr=1e-1, weight_decay=1e-4) # I found 1e-1 works good
    best_val_loss = train(model, train_loader, val_loader, M_logS_optim, max_epochs, _train_epoch_VI, evaluate_elbo, disable_logs=disable_logs)
    print(f"Best M,S loss: {best_val_loss:.4f}")

    for p in model.parameters():
        p.requires_grad_(True)
    return best_val_loss

def _siamese_train_epoch(model: SiameseNN, train_loader: DataLoader, optimizer: Optimizer, epoch: int, disable_logs: bool):
    model.train()
    device = _get_device(model)

    bar = tqdm(train_loader, desc=f"Epoch {epoch}", dynamic_ncols=True, disable=disable_logs)

    running_loss = 0.0
    n = 0

    for x1, x2, y1, y2 in bar:
        x1,x2,y1, y2 = x1.to(device, non_blocking=True), x2.to(device, non_blocking=True), y1.to(device, non_blocking=True), y2.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        z1 = model.embed(x1)
        z2 = model.embed(x2)

        pred1 = model.fc(z1)
        pred2 = model.fc(z2)

        pair_labels = (y1 == y2).float()

        loss = contrastive_loss(z1, z2, pair_labels)
        loss += 0.5 * (F.cross_entropy(pred1, y1) + F.cross_entropy(pred2, y2))
        loss.backward()
        optimizer.step()

        batch_size = y1.size(0)
        running_loss += loss.item() * batch_size
        n += batch_size

        if bar.n % 20 == 0:
            bar.set_postfix(loss=f"{running_loss / n:.4f}")

def siamese_train(model, train_loader: DataLoader, val_loader: DataLoader, optimizer: Optimizer, max_epochs=100, disable_logs=False):
    return train(model, train_loader, val_loader, optimizer, max_epochs=max_epochs, train_epoch_fn=_siamese_train_epoch, eval_fn=evaluate_siamese, patience=10, disable_logs=disable_logs)