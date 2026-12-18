"""
Feed-forward neural network (MLP) for both tasks, written with PyTorch.

    MLP(...)        the network: Linear -> activation -> Dropout, repeated, then output layer
    train_model()   trains with Adam + cross-entropy, early stopping on validation loss
    predict()       class predictions (argmax of the output scores)
    predict_proba() softmax probabilities (used for averaging several seeds)
"""

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MLP(nn.Module):
    """hidden=(256, 64) means: input -> 256 -> 64 -> output.
    hidden=() means no hidden layer = plain linear (softmax regression) model."""

    def __init__(self, n_in, n_out, hidden=(256, 64), dropout=0.3, activation="relu",
                 input_dropout=0.0, batchnorm=False):
        super().__init__()
        layers, d = [], n_in
        if input_dropout > 0:  # randomly hide some input features while training
            layers.append(nn.Dropout(input_dropout))
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers += [ACTIVATIONS[activation](), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))  # one score per class
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_model(X_train, y_train, X_val, y_val, n_classes,
                hidden=(256, 64), dropout=0.3, activation="relu",
                lr=1e-3, weight_decay=1e-4, batch_size=128, optimizer="adam",
                input_dropout=0.0, batchnorm=False, label_smoothing=0.0,
                scheduler="none", epochs=100, patience=10, seed=SEED, verbose=False):
    """Train an MLP. Returns (model, history).

    Early stopping: stop when validation loss has not improved for `patience`
    epochs and keep the weights from the best epoch. Set patience=None to
    train for exactly `epochs` (used for the final model, which has no val set).
    scheduler="cosine" slowly lowers the learning rate to ~0 over `epochs`.
    """
    set_seed(seed)
    model = MLP(X_train.shape[1], n_classes, hidden, dropout, activation,
                input_dropout, batchnorm).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_loss_fn = nn.CrossEntropyLoss()  # plain loss for early stopping
    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(optimizer)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)         if scheduler == "cosine" else None

    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
                        batch_size=batch_size, shuffle=True, generator=g)
    has_val = X_val is not None
    if has_val:
        Xv = torch.tensor(X_val).to(DEVICE)
        yv = torch.tensor(y_val).to(DEVICE)

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, best_epoch, bad = float("inf"), None, epochs, 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        # ---- training pass ----
        model.train()  # dropout ON
        total_loss, correct, n = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)             # 1. forward pass: predict
            loss = loss_fn(out, yb)     # 2. how wrong are we?
            opt.zero_grad()
            loss.backward()             # 3. backpropagation: compute gradients
            opt.step()                  # 4. update the weights
            total_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)
        if sched is not None:
            sched.step()
        hist["train_loss"].append(total_loss / n)
        hist["train_acc"].append(correct / n)

        # ---- validation pass ----
        if has_val:
            model.eval()  # dropout OFF
            with torch.no_grad():
                vout = model(Xv)
                vloss = eval_loss_fn(vout, yv).item()
                vacc = (vout.argmax(1) == yv).float().mean().item()
            hist["val_loss"].append(vloss)
            hist["val_acc"].append(vacc)

            if vloss < best_loss:
                best_loss, best_epoch, bad = vloss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if verbose and (epoch == 1 or epoch % 5 == 0):
                print(f"  epoch {epoch:3d}  train acc {correct/n:.3f}  "
                      f"val acc {vacc:.3f}  val loss {vloss:.3f}")
            if patience is not None and bad >= patience:
                break

    if has_val and best_state is not None:
        model.load_state_dict(best_state)
    hist["best_epoch"] = best_epoch
    hist["train_seconds"] = time.time() - start
    return model, hist


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X).to(DEVICE)), dim=1).cpu().numpy()


def predict(model, X):
    return predict_proba(model, X).argmax(1)

def adjust_priors(probs, train_prior=None, iters=100):
    """Label-shift correction (Saerens et al., 2002, EM algorithm).

    The model learned on balanced training classes, but the test set may have a
    different class mix (e.g. more Negative tweets). Using only the test
    probabilities (no labels), EM estimates the test class mix and re-weights
    each prediction by (test prior / train prior).
    Returns (adjusted_probs, estimated_test_prior).
    """
    k = probs.shape[1]
    if train_prior is None:
        train_prior = np.full(k, 1.0 / k)
    q = train_prior.copy()
    for _ in range(iters):
        w = probs * (q / train_prior)
        w /= w.sum(1, keepdims=True)
        q = w.mean(0)
    return w, q
