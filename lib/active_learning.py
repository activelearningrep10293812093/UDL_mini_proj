import numpy as np
import torch
from torch.optim.optimizer import Optimizer
from torch.utils.data import DataLoader, ConcatDataset

from .eval import test_accuracy, test_siamese_accuracy
from .training import siamese_train, train
from .acquisition import acquire_topk_scores, acquire_pseudo_labels
from .plot import _init_active_learning_plot, _update_active_learning_plot, _finalize_plot, plot
from .data import siamese_loader, PseudoLabelDataset
from tqdm.auto import tqdm
from typing import Callable, Iterable, Tuple, List, Optional

def run_active_learning_loop(
        model_fn: Callable,
        working_loader,
        pool_loader,
        val_loader,
        test_loader,
        train_fn: Callable,
        acquisition_fn: Callable,
        accuracy_fn: Callable,
        device: torch.device,
        n_rounds: int = 100,
        dynamic_plotting: bool = False,
        disable_logs=True
):
    if dynamic_plotting:
        fig, ax, line = _init_active_learning_plot()

    accuracies, sizes = [], []

    for _ in tqdm(range(n_rounds)):
        model = model_fn().to(device, non_blocking=True)

        optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        train_fn(model, working_loader, val_loader, optim, disable_logs=disable_logs)

        acc = float(accuracy_fn(model, test_loader))
        accuracies.append(acc)
        sizes.append(len(working_loader.dataset))
        print(f"{accuracies[-1]}%")

        if dynamic_plotting:
            _update_active_learning_plot(fig, ax, line, sizes, accuracies)

        working_loader = acquire_topk_scores(model, working_loader, pool_loader, acquisition_fn)

    # final train
    model = model_fn().to(device, non_blocking=True)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_fn(model, working_loader, val_loader, optim, disable_logs=True)
    accuracies.append(accuracy_fn(model, test_loader))
    sizes.append(len(working_loader.dataset))


    if dynamic_plotting:
        _finalize_plot()
    else:
        plot(sizes, accuracies)

    return sizes, accuracies

def siamese_run_active_learning_loop(
        bnn_fn,
        snn,
        working_loader,
        pool_loader,
        val_loader,
        test_loader,
        acquisition_fn: Callable,
        dist_threshold: float,
        conf_threshold: float,
        device,
        n_rounds: int = 100,
        dynamic_plotting: bool = False
):
    if dynamic_plotting:
        fig, ax, line = _init_active_learning_plot()

    snn_optim = torch.optim.AdamW(snn.parameters(), lr=1e-3, weight_decay=1e-4)

    accuracies, sizes = [], []
    siamese_accuracies = []
    pseudo_loader = DataLoader(
        PseudoLabelDataset(pool_loader.dataset, [], []),
        pin_memory=True,
        batch_size=64
    )
    siamese_val_loader = siamese_loader(val_loader)
    joint_loader = working_loader
    num_new_this_round = 0

    for round_idx in tqdm(range(1, n_rounds+1)):
        bnn = bnn_fn().to(device, non_blocking=True)
        bnn_optim = torch.optim.AdamW(bnn.parameters(), lr=1e-3, weight_decay=1e-4)
        train(bnn, joint_loader, val_loader, bnn_optim, disable_logs=True)

        # !! NOT ALLOWED TO USE THIS FOR TRAINING PIPELINE !!
        accuracies.append(test_accuracy(bnn, test_loader))
        sizes.append(len(working_loader.dataset))

        if dynamic_plotting:
            _update_active_learning_plot(fig, ax, line, sizes, accuracies)

        working_loader = acquire_topk_scores(bnn, working_loader, pool_loader, acquisition_fn)

        ## Siamese Training + Pseudo Labeling
        if round_idx % 10 == 0:
            siamese_train_loader = siamese_loader(joint_loader)
            siamese_train(snn, siamese_train_loader, siamese_val_loader, snn_optim, disable_logs=True)

            avg_acc = np.mean([test_siamese_accuracy(snn, siamese_val_loader) for _ in range(10)])
            print(f"Average of 10 Siamese validation accuracies: {avg_acc}")
            siamese_accuracies.append(test_accuracy(snn, test_loader))
            print(f"Siamese test accuracy: {siamese_accuracies[-1]}%")
            if avg_acc > 0.90:
                pseudo_loader, num_new_this_round = acquire_pseudo_labels(snn, pool_loader, working_loader, pseudo_loader, dist_threshold, conf_threshold)
            print(f"acquired {num_new_this_round} pseudo labels")

        joint_loader = DataLoader(
            ConcatDataset([pseudo_loader.dataset, working_loader.dataset]),
            pin_memory=True,
            batch_size=64,
            shuffle=True
        )

    ## Final trains
    bnn = bnn_fn().to(device, non_blocking=True)
    bnn_optim = torch.optim.AdamW(bnn.parameters(), lr=1e-3, weight_decay=1e-4)
    train(bnn, joint_loader, val_loader, bnn_optim, disable_logs=True)
    accuracies.append(test_accuracy(bnn, test_loader))
    sizes.append(len(working_loader.dataset))
    print(f"Max bnn accuracy: {max(accuracies)}")

    siamese_train_loader = siamese_loader(joint_loader)
    siamese_train(snn, siamese_train_loader, siamese_val_loader, snn_optim, disable_logs=True)
    siamese_accuracies.append(test_accuracy(snn, test_loader))
    print(f"Siamese test accuracy: {siamese_accuracies[-1]}%")

    ## Plotting
    if dynamic_plotting:
        _finalize_plot()
    else:
        plot(sizes, accuracies)

    print(f"final joint loader length: {len(joint_loader.dataset)}")
    print(f"number of pseudo points acquired: {len(joint_loader.dataset) - len(working_loader.dataset)}")

    return sizes, accuracies, siamese_accuracies