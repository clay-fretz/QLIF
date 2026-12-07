"""Experiment 1 (Fig. 4): single QLIF vs LIF neuron driven by the same random input spikes.
Run: .venv/bin/python src/single_QLIF_behavior.py  (also saves results/fig4_behavior.png)

QLIF uses leak="physical" (true T1 decay, alpha * exp(-tau/T1)) and a nonzero tau.
The paper's Eq. 8-9 leak with tau=0 empties the neuron on every idle step; see check_circuit.py.
"""
from pathlib import Path
import torch
import torch.nn as nn
from neurons import QLIF, make_lif
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(0)
np.random.seed(0)  # same input spikes every run

LEAK = "physical"
TAU = 6.0  # our choice; paper does not state the delay used for Fig. 4

# make the input spike array
size = (60,)
proba_0 = 0.6                 # resulting array will have 60% of zeros
inSpikes = np.random.choice([0, 1], size=size, p=[proba_0, 1-proba_0])
print(inSpikes)

# 1. Basic behaviour: repeated spikes push alpha over threshold, then it resets.
q = QLIF(threshold=0.75, leak=LEAK)
mem = torch.zeros(1)
spikes = []
QLIFmem = []
for xi in range(60):
    s, mem = q(torch.tensor([0.8]), torch.tensor([TAU]), torch.tensor([inSpikes[xi]]), mem)
    QLIFmem.append(mem.item())
    spikes.append(int(s.item()))
assert 1 in spikes, f"QLIF never fired: {spikes}"
first = spikes.index(1)
assert spikes[first + 1] == 0, "QLIF did not reset after firing"

lif = make_lif(beta=0.9, threshold=0.75)
m = lif.init_leaky()
lif_spk = []
LIFmem = []
for xi in range(60):
    s, m = lif(torch.tensor([inSpikes[xi]*.25]), m)
    LIFmem.append(m.item())
    lif_spk.append(int(s.item()))
assert 1 in lif_spk

# plot the membrane potentialsand spikes for LIF and QLIF
fig, (inSpikesPlt, behavior, outSpikesPlt) = plt.subplots(3, gridspec_kw={'height_ratios': [1, 3, 1]})
fig.suptitle('Behavior of QLIF vs LIF Neurons')

t = np.arange(0,60,1)
th = np.linspace(0.75,0.75, num=60)
behavior.plot(t, LIFmem, "red", label="LIF")
behavior.plot(t, QLIFmem, "blue", label="QLIF")
behavior.plot(t,th, "cyan", ls=':')
behavior.set_ylabel('membrane potential')
behavior.legend(['LIF', 'QLIF'])

inSpikesPlt.stem(t, inSpikes, "red")
inSpikesPlt.set_ylabel('Input Spikes')

outSpikesPlt.stem(t, lif_spk, "red")
outSpikesPlt.stem(t, spikes, "blue")
outSpikesPlt.set_xlabel('Time Step')
outSpikesPlt.set_ylabel('Output Spikes')
out = Path(__file__).resolve().parent.parent / "results"
out.mkdir(exist_ok=True)
plt.savefig(out / "fig4_behavior.png", dpi=150)
plt.show()
