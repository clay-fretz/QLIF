"""Builds QLIF_full_experiment.ipynb from src/neurons.py and src/models.py.

Re-run after changing either file: python src/make_notebook.py QLIF_full_experiment.ipynb
"""
import json, os, sys
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "")
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}

cells = [
md("""
# QLIF project: all networks on MNIST, Fashion-MNIST and KMNIST

Recreates **Table I** of *"A Quantum Leaky Integrate-and-Fire Spiking Neuron and Network"* (Brand & Petruccione, arXiv:2407.16398) and adds our improved quantum networks.

This one notebook replaces the authors' six notebooks (github.com/deanbrand/QSNN: `alpha_{mnist,fmnist,kmnist}.ipynb`, `alpha_cnn_{mnist,fmnist,kmnist}.ipynb`) and their `alpha.py` neuron. Those six differ only in the dataset; here the dataset is a loop.

| Model | What it is | Steps | Epochs | Batch | lr | Loss |
|---|---|---|---|---|---|---|
| SNN | 784 → 1000 LIF → 10 LIF (snnTorch tutorial 5) | 25 | 3 | 128 | 5e-4 | membrane |
| QSNN | 784 → 1000 QLIF → 10 QLIF (authors' code) | 25 | 3 | 200 | 5e-3 | membrane |
| **QSNN+** | QSNN with our fixes | 25 | 3 | 200 | 5e-4 | spike count |
| SCNN | 12C5-MP2-64C5-MP2-1024FC10, LIF (snnTorch tutorial 6) | 50 | 2 | 128 | 1e-2 | spike rate |
| QSCNN | same layout with QLIF (authors' code) | 50 | 2 | 200 | 5e-4 | membrane |
| **QSCNN+** | QSCNN with our fixes | 50 | 2 | 200 | 5e-4 | spike count |

**Our fixes in the "+" models.** We found two problems in the authors' QLIF, and the "+" models fix both:
1. **Leak.** The paper's leak (Eq. 8–9) runs backwards: zero delay empties the neuron. The "+" models use true T1 decay, α·e^(−τ/T1), which matches a PennyLane circuit simulation.
2. **Gradient.** The authors' backward pass sends no gradient to hidden layers, so only the output layer learns. The "+" models use an arctan surrogate gradient, so every layer learns.

The "+" models are also trained on output spike counts, because the prediction is also made from spike counts.

**Before running on Kaggle**
1. In the right-hand panel, set *Accelerator → GPU (T4 or P100)* and *Internet → On*.
2. Run once with `QUICK_TEST = True` to check everything works.
3. Then set `QUICK_TEST = False` and *Run All*. The full run is 6 models × 3 datasets × 3 seeds.

Results are written to `/kaggle/working/runs.csv`. Download them from the *Output* tab.
"""),
code("!pip install -q snntorch"),
md("## 1. Code from our repo\n`neurons.py` (LIF and QLIF neurons) and `models.py` (the six networks), copied from `src/` so the notebook runs on its own."),
code("%%writefile neurons.py\n" + open(P + "src/neurons.py").read()),
code("%%writefile models.py\n" + open(P + "src/models.py").read()),
md("## 2. Settings"),
code('''
import time, csv, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from snntorch import functional as SF
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from models import MODELS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

QUICK_TEST = False   # True: 1,000 training images, 1 epoch, seed 0 only (checks everything runs)
SEEDS = [0, 1, 2]
DATASETS = ["MNIST", "FashionMNIST", "KMNIST"]
RUN_MODELS = ["SNN", "QSNN", "QSNN+", "SCNN", "QSCNN", "QSCNN+"]

# Quantum: authors' notebooks. Classical: snnTorch tutorials 5 and 6. "+": our improved QLIF.
SETTINGS = {
    "SNN":    dict(epochs=3, lr=5e-4, batch=128, loss="membrane"),
    "QSNN":   dict(epochs=3, lr=5e-3, batch=200, loss="membrane"),
    "QSNN+":  dict(epochs=3, lr=5e-4, batch=200, loss="count"),
    "SCNN":   dict(epochs=2, lr=1e-2, batch=128, loss="rate"),
    "QSCNN":  dict(epochs=2, lr=5e-4, batch=200, loss="membrane"),
    "QSCNN+": dict(epochs=2, lr=5e-4, batch=200, loss="count"),
}

# Table I of the paper (test accuracy %) and the authors' own saved notebook outputs.
PAPER = {
    "SNN":   {"MNIST": 95.84, "FashionMNIST": 81.73, "KMNIST": 90.02},
    "QSNN":  {"MNIST": 88.25, "FashionMNIST": 75.25, "KMNIST": 60.36},
    "SCNN":  {"MNIST": 97.75, "FashionMNIST": 65.81, "KMNIST": 82.06},
    "QSCNN": {"MNIST": 90.62, "FashionMNIST": 70.19, "KMNIST": 66.02},
}
AUTHORS_NOTEBOOK = {"QSNN": {"MNIST": 84.73, "FashionMNIST": 74.09, "KMNIST": 58.32},
                    "QSCNN": {"MNIST": 81.84}}  # their CNN FMNIST/KMNIST notebooks hold copies of the MNIST output

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
RESULTS = f"{OUT}/runs_quick.csv" if QUICK_TEST else f"{OUT}/runs.csv"
os.makedirs(f"{OUT}/details", exist_ok=True)   # loss curves and confusion matrices, one file per run
if QUICK_TEST:
    SEEDS = [0]
'''),
md("## 3. Data\nSame transform as the authors (`ToTensor`, then `Normalize((0,), (1,))`, which leaves values unchanged). The same image is fed to the network at every time step."),
code('''
tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0,), (1,))])


def load(name):
    cls = getattr(datasets, name)
    train = cls("data", train=True, download=True, transform=tf)
    test = cls("data", train=False, download=True, transform=tf)
    if QUICK_TEST:
        train = Subset(train, range(1000))
    return train, test


for name in DATASETS:   # download everything up front
    tr, te = load(name)
    print(f"{name}: {len(tr)} train, {len(te)} test")
'''),
md("## 4. Training and testing"),
code('''
rate_loss = SF.ce_rate_loss()


def loss_fn(kind, spk_rec, mem_rec, y):
    if kind == "membrane":   # authors' loss: cross-entropy on the output membrane, summed over steps
        return sum(F.cross_entropy(m, y) for m in mem_rec)
    if kind == "count":      # cross-entropy on total output spikes
        return F.cross_entropy(spk_rec.sum(0), y)
    return rate_loss(spk_rec, y)   # "rate": snnTorch tutorial 6


@torch.no_grad()
def predict(net, test_set):
    net.eval()
    preds, targets = [], []
    for x, y in DataLoader(test_set, batch_size=500):
        spk, _ = net(x.to(device))
        preds.append(spk.sum(0).argmax(1).cpu())   # most spikes wins
        targets.append(y)
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


def run(dataset, name, seed, train_set, test_set):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = SETTINGS[name]
    epochs = 1 if QUICK_TEST else cfg["epochs"]
    net = MODELS[name]().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
    loader = DataLoader(train_set, batch_size=cfg["batch"], shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=2, pin_memory=True)
    train_time, losses = 0.0, []
    for epoch in range(epochs):
        net.train()
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            spk, mem = net(x)
            loss = loss_fn(cfg["loss"], spk, mem, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if device.type == "cuda": torch.cuda.synchronize()
        train_time += time.time() - t0
        pred, true = predict(net, test_set)
        acc = 100 * (pred == true).mean()
        print(f"  {dataset} {name} seed {seed} epoch {epoch + 1}/{epochs}: test acc {acc:.2f}%, train time {train_time:.0f}s")
    p, r, f1, _ = precision_recall_fscore_support(true, pred, average="weighted", zero_division=0)
    tag = f"{dataset}_{name}_s{seed}"
    np.save(f"{OUT}/details/{tag}_loss.npy", np.array(losses))
    np.save(f"{OUT}/details/{tag}_cm.npy", confusion_matrix(true, pred, labels=range(10)))
    return dict(dataset=dataset, model=name, seed=seed, epochs=epochs, test_acc=round(acc, 2),
                precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4), train_time_s=round(train_time, 1))
'''),
md("## 5. Run everything\nEach finished run is added to the CSV straight away. If the session stops, running this cell again skips the runs that are already saved. To run a subset, change `DATASETS`, `RUN_MODELS` or `SEEDS` in the Settings cell."),
code('''
done = set()
if os.path.exists(RESULTS):
    done = {(r["dataset"], r["model"], int(r["seed"])) for r in csv.DictReader(open(RESULTS))}

for dataset in DATASETS:
    train_set, test_set = load(dataset)
    for seed in SEEDS:
        for name in RUN_MODELS:
            if (dataset, name, seed) in done:
                print(f"skip {dataset} {name} seed {seed}")
                continue
            row = run(dataset, name, seed, train_set, test_set)
            new = not os.path.exists(RESULTS)
            with open(RESULTS, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=row.keys())
                if new: w.writeheader()
                w.writerow(row)
'''),
md("## 6. Results vs the paper (Table I)\nMean ± standard deviation over seeds."),
code('''
df = pd.read_csv(RESULTS)
g = df.groupby(["model", "dataset"])["test_acc"].agg(["mean", "std"])
table = pd.DataFrame(index=[m for m in RUN_MODELS if m in df.model.unique()])
for d in DATASETS:
    table[f"{d} ours"] = [f"{g.loc[(m, d), 'mean']:.2f} ± {np.nan_to_num(g.loc[(m, d), 'std']):.2f}"
                          if (m, d) in g.index else "" for m in table.index]
    table[f"{d} paper"] = [PAPER.get(m.rstrip("+"), {}).get(d, "") if not m.endswith("+") else "" for m in table.index]
t = df.groupby("model")["train_time_s"].mean()
table["train time / dataset"] = [f"{int(t[m] // 60)}m{int(t[m] % 60):02d}s" for m in table.index]
table["paper time"] = [{"SNN": "2m26s", "QSNN": "2m14s", "SCNN": "5m49s", "QSCNN": "5m40s"}.get(m, "") for m in table.index]
table
'''),
code('''
# Bar chart: our mean accuracy per model and dataset, paper values as black ticks
fig, axes = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 4), sharey=True)
for ax, d in zip(np.atleast_1d(axes), DATASETS):
    models = [m for m in table.index if (m, d) in g.index]
    ax.bar(models, [g.loc[(m, d), "mean"] for m in models],
           yerr=[np.nan_to_num(g.loc[(m, d), "std"]) for m in models], capsize=3,
           color=["tab:red" if m.startswith("S") else "tab:blue" if not m.endswith("+") else "tab:green" for m in models])
    for i, m in enumerate(models):
        if m in PAPER:
            ax.plot([i - 0.4, i + 0.4], [PAPER[m][d]] * 2, "k-", lw=2)
    ax.set_title(d)
    ax.tick_params(axis="x", rotation=45)
np.atleast_1d(axes)[0].set_ylabel("test accuracy (%)  —  black line = paper")
plt.tight_layout()
plt.savefig(f"{OUT}/accuracy.png", dpi=150)
plt.show()
'''),
md("## 7. Details: loss curves and confusion matrices (seed 0)\nThe same plots the authors' notebooks make, for every model."),
code('''
for d in DATASETS:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for m in RUN_MODELS:
        f = f"{OUT}/details/{d}_{m}_s0_loss.npy"
        if os.path.exists(f):
            l = np.load(f)
            ax.plot(l / l[0], label=m)   # normalised: losses have different scales
    ax.set_title(f"{d}: training loss (divided by first value)")
    ax.set_xlabel("iteration")
    ax.legend()
    plt.show()
'''),
code('''
for d in DATASETS:
    found = [m for m in RUN_MODELS if os.path.exists(f"{OUT}/details/{d}_{m}_s0_cm.npy")]
    if not found:
        continue
    fig, axes = plt.subplots(1, len(found), figsize=(3.2 * len(found), 3.2))
    for ax, m in zip(np.atleast_1d(axes), found):
        cm = np.load(f"{OUT}/details/{d}_{m}_s0_cm.npy")
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{m}: {100 * np.trace(cm) / cm.sum():.1f}%")
        ax.set_xlabel("predicted")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
    np.atleast_1d(axes)[0].set_ylabel("true")
    fig.suptitle(f"{d}: confusion matrices (seed 0)")
    plt.tight_layout()
    plt.show()
'''),
code('''
# Precision, recall and F1 (weighted), mean over seeds, as in the authors' "Metrics" section
df.groupby(["dataset", "model"])[["test_acc", "precision", "recall", "f1"]].mean().round(4)
'''),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1])
