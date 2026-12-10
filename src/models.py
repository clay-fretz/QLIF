"""The networks for Experiment 2 (the paper's Table I) and Experiment 3 (our changes).

QSNN and QSCNN follow the authors' code (github.com/deanbrand/QSNN,
alpha_mnist.ipynb and alpha_cnn_mnist.ipynb) layer for layer. The authors' repo
has no classical models, so SNN and SCNN follow the standard snnTorch MNIST
tutorials (5 and 6), which have the same layer sizes as the paper describes.

Every QLIF layer gets two weight layers: a "q" layer that sets the rotation angle
and the spike bit, and a "t" layer that sets the delay:
    theta = |q(x)| * pi,   tau = |t(x)| * 200,   spike bit = q(x) > 0

All models use direct encoding: the same image is fed in at every time step.
forward(x) returns (output spikes, output membrane), each shaped [steps, batch, 10].
"""
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import surrogate
from neurons import QLIF

FC_STEPS = 25    # time steps, fully connected models (authors' code)
CONV_STEPS = 50  # time steps, convolutional models (authors' code)


def qlif_inputs(q, t, x):
    """Rotation angle, delay and spike bit for one QLIF layer, as in the authors' code."""
    z = q(x)
    return z.abs() * torch.pi, t(x).abs() * 200, z > 0


class QSNN(nn.Module):
    """784 -> 1000 QLIF -> 10 QLIF."""

    def __init__(self, num_steps=FC_STEPS, leak="paper", grad="authors", learn_threshold=False):
        super().__init__()
        self.num_steps = num_steps
        self.fcq1, self.fct1 = nn.Linear(784, 1000), nn.Linear(784, 1000)
        self.fcq2, self.fct2 = nn.Linear(1000, 10), nn.Linear(1000, 10)
        # learn_threshold: one trained threshold per neuron
        self.lif1 = QLIF(leak=leak, grad=grad, learn_threshold=learn_threshold, shape=(1000,))
        self.lif2 = QLIF(leak=leak, grad=grad, learn_threshold=learn_threshold, shape=(10,))

    def forward(self, x):
        x = x.flatten(1)
        mem1 = torch.zeros(x.size(0), 1000, device=x.device)
        mem2 = torch.zeros(x.size(0), 10, device=x.device)
        spk_rec, mem_rec = [], []
        for _ in range(self.num_steps):
            spk1, mem1 = self.lif1(*qlif_inputs(self.fcq1, self.fct1, x), mem1)
            spk2, mem2 = self.lif2(*qlif_inputs(self.fcq2, self.fct2, spk1), mem2)
            spk_rec.append(spk2)
            mem_rec.append(mem2)
        return torch.stack(spk_rec), torch.stack(mem_rec)


class QSCNN(nn.Module):
    """Conv(1->12, 5) QLIF, pool 2 -> Conv(12->64, 5) QLIF, pool 2 -> Linear(1024 -> 10) QLIF.

    The paper's text mentions only the first convolution; the authors' code has two.
    """

    def __init__(self, num_steps=CONV_STEPS, leak="paper", grad="authors", learn_threshold=False):
        super().__init__()
        self.num_steps = num_steps
        self.convq1, self.convt1 = nn.Conv2d(1, 12, 5), nn.Conv2d(1, 12, 5)
        self.convq2, self.convt2 = nn.Conv2d(12, 64, 5), nn.Conv2d(12, 64, 5)
        self.fcq, self.fct = nn.Linear(64 * 4 * 4, 10), nn.Linear(64 * 4 * 4, 10)
        # learn_threshold: one trained threshold per channel (conv layers) or per neuron (output)
        lt = dict(leak=leak, grad=grad, learn_threshold=learn_threshold)
        self.lif1 = QLIF(**lt, shape=(12, 1, 1))
        self.lif2 = QLIF(**lt, shape=(64, 1, 1))
        self.lif3 = QLIF(**lt, shape=(10,))

    def forward(self, x):
        B = x.size(0)
        mem1 = torch.zeros(B, 12, 24, 24, device=x.device)
        mem2 = torch.zeros(B, 64, 8, 8, device=x.device)
        mem3 = torch.zeros(B, 10, device=x.device)
        spk_rec, mem_rec = [], []
        for _ in range(self.num_steps):
            spk1, mem1 = self.lif1(*qlif_inputs(self.convq1, self.convt1, x), mem1)
            spk1 = F.max_pool2d(spk1, 2)                                  # [B, 12, 12, 12]
            spk2, mem2 = self.lif2(*qlif_inputs(self.convq2, self.convt2, spk1), mem2)
            spk2 = F.max_pool2d(spk2, 2).flatten(1)                       # [B, 1024]
            spk3, mem3 = self.lif3(*qlif_inputs(self.fcq, self.fct, spk2), mem3)
            spk_rec.append(spk3)
            mem_rec.append(mem3)
        return torch.stack(spk_rec), torch.stack(mem_rec)


class SNN(nn.Module):
    """Classical baseline for QSNN: 784 -> 1000 LIF -> 10 LIF.

    Follows snnTorch tutorial 5 (the standard fully connected SNN on MNIST):
    beta = 0.95, threshold 1, reset by subtraction, arctan surrogate (snnTorch defaults).
    Trained like the authors' QSNN: cross-entropy on the membrane, summed over steps.
    """

    def __init__(self, num_steps=FC_STEPS, beta=0.95):
        super().__init__()
        self.num_steps = num_steps
        self.fc1, self.fc2 = nn.Linear(784, 1000), nn.Linear(1000, 10)
        self.lif1, self.lif2 = snn.Leaky(beta=beta), snn.Leaky(beta=beta)

    def forward(self, x):
        x = x.flatten(1)
        mem1, mem2 = self.lif1.init_leaky(), self.lif2.init_leaky()
        spk_rec, mem_rec = [], []
        for _ in range(self.num_steps):
            spk1, mem1 = self.lif1(self.fc1(x), mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            spk_rec.append(spk2)
            mem_rec.append(mem2)
        return torch.stack(spk_rec), torch.stack(mem_rec)


class SCNN(nn.Module):
    """Classical baseline for QSCNN.

    Follows snnTorch tutorial 6 (the standard convolutional SNN on MNIST), which has
    the same 12C5-MP2-64C5-MP2-1024FC10 layout: pooling comes before each LIF,
    beta = 0.5, fast-sigmoid surrogate (slope 25). It is trained on spike counts
    (ce_rate_loss), as in the tutorial; a membrane loss lets the outputs learn
    without ever spiking, so the spike-count prediction fails.
    """

    def __init__(self, num_steps=CONV_STEPS, beta=0.5):
        super().__init__()
        self.num_steps = num_steps
        grad = surrogate.fast_sigmoid(slope=25)
        self.conv1, self.conv2 = nn.Conv2d(1, 12, 5), nn.Conv2d(12, 64, 5)
        self.fc = nn.Linear(64 * 4 * 4, 10)
        self.lif1, self.lif2, self.lif3 = (snn.Leaky(beta=beta, spike_grad=grad) for _ in range(3))

    def forward(self, x):
        mem1, mem2, mem3 = self.lif1.init_leaky(), self.lif2.init_leaky(), self.lif3.init_leaky()
        spk_rec, mem_rec = [], []
        for _ in range(self.num_steps):
            spk1, mem1 = self.lif1(F.max_pool2d(self.conv1(x), 2), mem1)
            spk2, mem2 = self.lif2(F.max_pool2d(self.conv2(spk1), 2), mem2)
            spk3, mem3 = self.lif3(self.fc(spk2.flatten(1)), mem3)
            spk_rec.append(spk3)
            mem_rec.append(mem3)
        return torch.stack(spk_rec), torch.stack(mem_rec)


# "+" models are our improved quantum networks (not in the paper):
#   leak="physical"  : true T1 decay instead of the paper's Eq. 8-9 (see check_circuit.py)
#   grad="surrogate" : gradients reach every layer, not just the output layer (Finding 1)
# They are trained on output spike counts instead of the membrane (set in the notebook).
# "+T" models are the "+" models with a learnable threshold (Experiment 3); everything
# else is identical, so "+T" vs "+" isolates the effect of the threshold.
MODELS = {
    "SNN": SNN, "QSNN": QSNN, "SCNN": SCNN, "QSCNN": QSCNN,
    "QSNN+": partial(QSNN, leak="physical", grad="surrogate"),
    "QSCNN+": partial(QSCNN, leak="physical", grad="surrogate"),
    "QSNN+T": partial(QSNN, leak="physical", grad="surrogate", learn_threshold=True),
    "QSCNN+T": partial(QSCNN, leak="physical", grad="surrogate", learn_threshold=True),
}


if __name__ == "__main__":
    # Self-check: output shapes, and the loss (authors' version) gives gradients.
    x, y = torch.rand(4, 1, 28, 28), torch.randint(0, 10, (4,))
    for name, cls in MODELS.items():
        torch.manual_seed(0)
        net = cls()
        spk, mem = net(x)
        assert spk.shape == mem.shape == (net.num_steps, 4, 10), (name, spk.shape)
        loss = sum(F.cross_entropy(m, y) for m in mem)  # cross-entropy on membrane, summed over steps
        loss.backward()
        n_params = sum(p.numel() for p in net.parameters())
        trained = sum(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
        print(f"{name:7s} params={n_params:>9,}  output {tuple(spk.shape)}  "
              f"tensors with nonzero grad: {trained}/{len(list(net.parameters()))}")
    print("models.py: all models build and run.")
