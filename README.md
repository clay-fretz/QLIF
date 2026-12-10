# QLIF: Quantum Leaky Integrate-and-Fire Neurons

A course project in neuromorphic computing. We recreate the main results of the paper
*"A Quantum Leaky Integrate-and-Fire Spiking Neuron and Network"* by Brand and Petruccione
([arXiv:2407.16398](https://arxiv.org/abs/2407.16398), code: [deanbrand/QSNN](https://github.com/deanbrand/QSNN)).
We then fix two problems we found in it, which gives our improved models **QSNN+** and **QSCNN+**.
Finally, as our own experiment, we let every neuron learn its own firing threshold (**QSNN+T** and **QSCNN+T**).

**Headline result:**
- Our recreation matches the paper's accuracy table to within about 1 point in most cases.
- Our fixed quantum networks are **7 to 26 points more accurate** than the paper's quantum networks.
- They are as accurate as normal (classical) networks, and on two of the three datasets the convolutional one beats its classical partner.
- A learned threshold does not add accuracy (±0.3 points): the network can already control firing through its learned rotation angles.

---

## Contents

1. [The idea in plain words](#1-the-idea-in-plain-words)
2. [Key terms](#2-key-terms)
3. [How one quantum neuron works](#3-how-one-quantum-neuron-works)
4. [The networks: classical vs quantum](#4-the-networks-classical-vs-quantum)
5. [What we found wrong in the paper](#5-what-we-found-wrong-in-the-paper)
6. [Our improvement: QSNN+ and QSCNN+](#6-our-improvement-qsnn-and-qscnn)
7. [Results](#7-results)
8. [Files in this repo](#8-files-in-this-repo)
9. [How to run](#9-how-to-run)
10. [Our experiment: learned threshold](#10-our-experiment-learned-threshold)
11. [Conclusion](#11-conclusion)

---

## 1. The idea in plain words

**Neurons in the brain.** A brain cell collects small electrical "kicks" from other cells.
When the charge it has built up passes a limit, it **fires**: it sends a short pulse (a *spike*) to the next cells.
Then it starts again from zero. If no kicks arrive, the charge slowly **leaks** away.

**Spiking neural networks (SNNs).** These are computer models built from such neurons.
Each neuron only passes on spikes (1 or 0) over a number of time steps, like the brain does.
This can be very energy-efficient on special "neuromorphic" chips.

**The quantum twist.** A *qubit* is the basic unit of a quantum computer.
Like a dimmer switch, it can sit anywhere between "off" (state 0) and "on" (state 1).
The paper's idea is to use **one qubit as one neuron**:
- how far the qubit is turned towards "on" plays the role of the neuron's charge;
- an incoming spike turns the qubit a bit further towards "on";
- qubits naturally relax back towards "off" over time, which gives the leak for free;
- when the qubit is turned far enough, the neuron fires and the qubit is reset to "off".

This quantum neuron is called **QLIF** (Quantum Leaky Integrate-and-Fire).
Networks of QLIF neurons are called **QSNN** (fully connected) and **QSCNN** (convolutional, for images).

**What we did.**
1. Showed that a single QLIF neuron behaves like a classical one (the paper's Fig. 4).
2. Trained classical and quantum spiking networks on three image datasets and compared their accuracy (the paper's Table I).
3. Found two problems in the paper's QLIF, fixed them, and measured how much better the networks get.
4. Let each neuron learn its own firing threshold, and measured whether that helps.

---

## 2. Key terms

| Term | Meaning |
|---|---|
| **Spike** | A 1 or 0 pulse a neuron sends at each time step. |
| **Membrane potential** | The neuron's built-up "charge". It fires when this passes the **threshold**. |
| **LIF** | Leaky Integrate-and-Fire: the standard classical spiking neuron. It *integrates* (adds up) inputs, *leaks* charge over time, and *fires* at the threshold. |
| **QLIF** | The quantum version of LIF. One qubit is one neuron. |
| **Qubit** | A quantum bit. Its state can be anywhere between \|0⟩ ("off") and \|1⟩ ("on"). |
| **α (alpha)** | The probability of finding the qubit "on" when you measure it. A number from 0 to 1. In QLIF it **is** the membrane potential. |
| **RX(θ) rotation** | A quantum gate that turns the qubit towards "on" by an angle θ. After turning from \|0⟩, α = sin²(θ/2). |
| **T1 relaxation** | A qubit left alone slowly decays back to \|0⟩. After waiting τ, α becomes α·e^(−τ/T1). This is QLIF's leak. |
| **SNN / QSNN** | Fully connected spiking network, built from LIF / QLIF neurons. |
| **SCNN / QSCNN** | Convolutional spiking network (better at images), built from LIF / QLIF neurons. |
| **Gradient** | The signal used in training to tell each weight how to change. If a layer gets no gradient, it never learns. |
| **Surrogate gradient** | A smooth stand-in for the spike's gradient. Firing is an on/off jump with no usable slope, so training needs this stand-in. |
| **MNIST / Fashion-MNIST / KMNIST** | Three datasets of 28×28 grey images with 10 classes each: handwritten digits, clothing items, and handwritten Japanese characters. KMNIST is the hardest. |

---

## 3. How one quantum neuron works

### One time step

At every time step the neuron does one of two things, depending on whether an input spike arrives:

```mermaid
flowchart TD
    A["Start of step:<br/>qubit holds α from last step"] --> B{"Did the neuron<br/>fire last step?"}
    B -- yes --> R["Reset: qubit back to |0⟩, α = 0"]
    B -- no --> C{"Input spike<br/>this step?"}
    R --> C
    C -- yes --> D["Rotate qubit by θ<br/>α goes UP"]
    C -- no --> E["Wait for time τ<br/>qubit relaxes, α goes DOWN (leak)"]
    D --> F{"α above threshold 0.75?"}
    E --> F
    F -- yes --> G["Send a spike (1)"]
    F -- no --> H["No spike (0)"]
```

### The quantum circuit for one step

Measuring a qubit destroys its state, so the circuit is rebuilt each step.
First a "memory" rotation **RX(φ)** restores last step's α, where φ = 2·arcsin(√α).
Then one of the two operations is applied:

```
 input spike:     |0⟩ ──[ RX(φ) memory ]──[ RX(θ) input ]────────────── measure → new α  (goes up)

 no input spike:  |0⟩ ──[ RX(φ) memory ]──[ wait τ: T1 decay ]───────── measure → new α  (goes down)
```

- **θ** (rotation angle) is how strong the input is: it is learned by the network.
- **τ** (wait time) is how much charge leaks: it is also learned by the network.

### Classical LIF vs quantum QLIF

| | Classical LIF | Quantum QLIF |
|---|---|---|
| Neuron's charge | a number U, any size | α, the qubit's "on" probability (0 to 1) |
| Input adds charge by | adding the weighted input, W·X | rotating the qubit by θ |
| Leak | multiply by β each step (e.g. 0.95) | natural qubit decay, α·e^(−τ/T1) |
| What training learns | one weight per connection, W | two weights per connection: one for θ, one for τ |
| Fires when | U > threshold (1.0) | α > threshold (0.75) |
| Reset | charge set back to 0 | qubit set back to \|0⟩ |

The picture below is our recreation of the paper's Fig. 4. It feeds the same random input spikes (top) to one LIF neuron (red) and one QLIF neuron (blue).
Both build up with each input, leak between inputs, and fire when they cross the dotted threshold line.

![LIF vs QLIF behaviour](docs/fig4_behavior.png)

---

## 4. The networks: classical vs quantum

All four networks read a 28×28 image.
The same image is fed in at every time step, and the network "votes" with spikes.
**The predicted class is the output neuron that fired most.**

### Fully connected: SNN vs QSNN

```mermaid
flowchart LR
    subgraph SNN["SNN (classical)"]
        direction LR
        I1["Image<br/>784 pixels"] --> W1["Weights W"] --> L1["1000 LIF<br/>neurons"] --> W2["Weights W"] --> O1["10 LIF<br/>neurons"]
    end
    subgraph QSNN["QSNN (quantum)"]
        direction LR
        I2["Image<br/>784 pixels"] --> Q1["Weights for θ<br/>+ weights for τ"] --> N1["1000 QLIF<br/>qubits"] --> Q2["Weights for θ<br/>+ weights for τ"] --> O2["10 QLIF<br/>qubits"]
    end
```

The layout is identical. The only difference is that each quantum layer has **two** sets of weights.
One gives each qubit its rotation angle θ, and one gives its wait time τ.
- θ = |q(x)| · π
- τ = |t(x)| · 200
- The neuron gets an "input spike" when q(x) > 0.

### Convolutional: SCNN vs QSCNN

```mermaid
flowchart LR
    I["Image<br/>28×28"] --> C1["Conv 5×5<br/>12 filters"] --> N1["Neurons<br/>LIF or QLIF"] --> P1["Max-pool 2×2"] --> C2["Conv 5×5<br/>64 filters"] --> N2["Neurons<br/>LIF or QLIF"] --> P2["Max-pool 2×2"] --> F["Fully connected<br/>1024 → 10"] --> N3["10 output neurons<br/>LIF or QLIF"]
```

- In **QSCNN**, each convolution is also doubled: one set of filters for θ and one for τ.
- The paper's text mentions only the first convolution, but the authors' code (and the "1024" in the paper) needs both.

### Training settings

| Model | Time steps | Epochs | Batch | Learning rate | Trained on | Source |
|---|---|---|---|---|---|---|
| SNN | 25 | 3 | 128 | 5e-4 | membrane | snnTorch tutorial 5 |
| QSNN | 25 | 3 | 200 | 5e-3 | membrane | authors' code |
| **QSNN+** | 25 | 3 | 200 | 5e-4 | spike count | ours |
| SCNN | 50 | 2 | 128 | 1e-2 | spike rate | snnTorch tutorial 6 |
| QSCNN | 50 | 2 | 200 | 5e-4 | membrane | authors' code |
| **QSCNN+** | 50 | 2 | 200 | 5e-4 | spike count | ours |

All models use the Adam optimiser and cross-entropy loss.
The authors' repo has no classical models, so SNN and SCNN follow the standard snnTorch MNIST tutorials, which have the same layer sizes.

---

## 5. What we found wrong in the paper

### Finding 1: the leak runs backwards

The paper's leak formula (Eq. 8–9) gives the opposite of real qubit decay:

| Wait time τ | What a real qubit does | What the paper's formula does |
|---|---|---|
| 0 (no waiting) | keeps its α | **empties to 0** |
| very long | decays to 0 | **keeps its α** |

We checked this with a real quantum-circuit simulation (PennyLane, `src/check_circuit.py`):
- the correct decay, α·e^(−τ/T1), matches the simulation to 0.000000000000007;
- the paper's formula is off by up to 0.70.

The picture below shows the same neuron as in Section 3, but with the paper's formula.
The quantum neuron (blue) drops to 0 after every gap and can hardly build up:

![QLIF with the paper's leak](docs/fig4_BEFORE_paper_leak.png)

### Finding 2: only the last layer learns

In the authors' training code, the gradient is never passed from a layer back to the layer before it.
So in QSNN only the output layer learns. The 1,000 hidden neurons, and all convolution filters in QSCNN, keep their random starting values.
We confirmed this in `src/test_neurons.py`: the hidden layer's gradient is exactly 0.

---

## 6. Our improvement: QSNN+ and QSCNN+

QSNN+ and QSCNN+ have **exactly the same layers and size** as QSNN and QSCNN.
They differ in three things:

| | QSNN / QSCNN (paper) | QSNN+ / QSCNN+ (ours) | Why it matters |
|---|---|---|---|
| **Leak** | paper's formula (backwards) | real qubit decay, α·e^(−τ/T1) | the neuron behaves like a real qubit and a real LIF neuron |
| **Gradient** | stops at the output layer | arctan surrogate gradient through every layer and every time step | all layers learn, not just the last one |
| **Training target** | the output qubits' α values | the output spike counts | the network is trained on the same thing it is judged on (most spikes wins) |

```mermaid
flowchart LR
    subgraph Paper["QSNN (paper): only the last layer learns"]
        direction LR
        A1["Input"] --> A2["Hidden QLIF<br/>❌ frozen"] --> A3["Output QLIF<br/>✅ learns"] --> A4["Loss"]
        A4 -. "gradient stops here" .-> A3
    end
    subgraph Ours["QSNN+ (ours): every layer learns"]
        direction LR
        B1["Input"] --> B2["Hidden QLIF<br/>✅ learns"] --> B3["Output QLIF<br/>✅ learns"] --> B4["Loss"]
        B4 -. "gradient" .-> B3 -. "gradient" .-> B2
    end
```

Nothing about the quantum part becomes "less quantum".
The fixed leak is actually **closer** to what a real quantum computer does.

---

## 7. Results

### Experiment 1: one neuron, LIF vs QLIF (paper Fig. 4)

Done: see the picture in [Section 3](#3-how-one-quantum-neuron-works).
With the correct leak, the QLIF neuron behaves like the LIF neuron, as the paper claims.

### Experiment 2: network accuracy (paper Table I)

Test accuracy in %, as mean ± spread over 3 runs with different random seeds, on a Kaggle Tesla T4 GPU.
Full data: [`docs/runs.csv`](docs/runs.csv). Full notebook with all outputs: [`QLIF_full_experiment.ipynb`](QLIF_full_experiment.ipynb).

| Model | MNIST (ours) | MNIST (paper) | Fashion (ours) | Fashion (paper) | KMNIST (ours) | KMNIST (paper) | Train time (ours) | Train time (paper) |
|---|---|---|---|---|---|---|---|---|
| SNN | 96.87 ± 0.60 | 95.84 | 83.97 ± 1.19 | 81.73 | 89.61 ± 0.69 | 90.02 | 0m58s | 2m26s |
| QSNN | 87.28 ± 1.04 | 88.25 | 75.85 ± 0.57 | 75.25 | 59.84 ± 1.40 | 60.36 | 1m16s | 2m14s |
| **QSNN+** | **96.79 ± 0.15** | – | **81.97 ± 1.78** | – | **85.92 ± 0.43** | – | 1m20s | – |
| SCNN | 98.16 ± 0.15 | 97.75 | 75.27 ± 0.16 | 65.81 | 80.78 ± 0.66 | 82.06 | 2m15s | 5m49s |
| QSCNN | 90.43 ± 0.89 | 90.62 | 70.52 ± 0.90 | 70.19 | 62.94 ± 1.38 | 66.02 | 5m40s | 5m40s |
| **QSCNN+** | **97.20 ± 0.21** | – | **84.06 ± 0.61** | – | **85.77 ± 1.30** | – | 5m22s | – |

![Accuracy per model and dataset; black lines are the paper's values](docs/accuracy.png)

*Red: classical. Blue: quantum (paper). Green: quantum (ours). Black line: the paper's value.*

### What the results say

1. **The recreation worked.**
   - Our QSNN and QSCNN land within about 1 point of the paper in 5 of 6 cases.
   - QSCNN on KMNIST is 3 points under the paper.
   - The classical models are also close to the paper, except SCNN on Fashion-MNIST, which beats it by 9 points.
2. **Our fixes make the quantum networks much better.**

   | | MNIST | Fashion-MNIST | KMNIST |
   |---|---|---|---|
   | QSNN → QSNN+ | +9.5 | +6.1 | **+26.1** |
   | QSCNN → QSCNN+ | +6.8 | +13.6 | **+22.9** |

   The worst run of each "+" model beats the best run of the original on every dataset, so this is not luck.
   Precision, recall and F1 go up by the same amounts.
3. **Quantum now matches classical.**
   - In the paper, quantum networks are mostly well behind classical ones, by up to 30 points (QSNN 60.4% vs SNN 90.0% on KMNIST).
   - With our fixes, QSNN+ ties SNN on MNIST.
   - QSCNN+ beats SCNN on Fashion-MNIST and KMNIST.
   - So most of the paper's gap came from the two problems, not from the quantum neuron itself.
4. **The fixes cost nothing.** QSNN+ and QSCNN+ train in about the same time as the originals.

Below are the confusion matrices on KMNIST, the hardest dataset (a darker diagonal is better):

![KMNIST confusion matrices](docs/cm_KMNIST.png)

**Caveats.**
- QSNN+ changes three things at once: leak, gradient and training target. A short test on MNIST showed each one helps, but these results do not separate them.
- Training times are not directly comparable to the paper's, because the hardware is different.

---

## 8. Files in this repo

| File | What it does |
|---|---|
| `src/neurons.py` | The LIF neuron and the QLIF neuron. QLIF has three switches: `leak="paper"` or `"physical"`, `grad="authors"` or `"surrogate"`, and `learn_threshold=True` for a trained threshold. |
| `src/models.py` | The eight networks: SNN, QSNN, QSNN+, QSNN+T, SCNN, QSCNN, QSCNN+, QSCNN+T. Run it to check they all build. |
| `src/check_circuit.py` | Compares the QLIF formula with a real quantum-circuit simulation (PennyLane). This is where Finding 1 is shown. |
| `src/test_neurons.py` | Checks that neurons fire and reset, and shows Finding 2 (zero gradient in hidden layers). |
| `src/single_QLIF_behavior.py` | Experiment 1: plots LIF vs QLIF on the same input (the Fig. 4 picture). |
| `src/make_notebook.py` | Builds the Kaggle notebook from `neurons.py` and `models.py`. Re-run it after changing either file. |
| `QLIF_full_experiment.ipynb` | Experiment 2: trains the six main models on all three datasets and makes the results table and plots. Includes the outputs of our full run. |
| `QLIF_learned_threshold.ipynb` | Experiment 3: the same notebook with the two learned-threshold models added (QSNN+T, QSCNN+T). Reuses the 54 runs from Experiment 2 and trains only the "+T" models. Includes the outputs of our full run. |
| `docs/` | Result pictures, `runs.csv` (Experiment 2) and `runs_learned.csv` (Experiments 2 and 3), one row per model, dataset and seed. |

---

## 9. How to run

**On your computer (checks and Experiment 1):**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd src
python test_neurons.py          # neuron checks + Finding 2
python check_circuit.py         # quantum circuit check + Finding 1
python single_QLIF_behavior.py  # Experiment 1 plot
python models.py                # all eight networks build
```

**On Kaggle (Experiment 2, needs a GPU, about 3 hours):**
1. Upload `QLIF_full_experiment.ipynb` to Kaggle (*Create → New Notebook → File → Import Notebook*).
2. In the right-hand panel, set *Accelerator* to **GPU T4** and turn *Internet* **On**.
3. First run with `QUICK_TEST = True`, a few minutes, to check everything works.
4. Then set `QUICK_TEST = False` and *Run All*.
5. Download `runs.csv` from the *Output* tab.

For Experiment 3, do the same with `QLIF_learned_threshold.ipynb`.

---

## 10. Our experiment: learned threshold

**The idea.** In the paper, every QLIF neuron fires when α passes the same fixed value, 0.75.
We let **each neuron learn its own threshold** during training. A neuron that rarely reaches 0.75 can learn to fire more easily, and one that fires too often can become stricter.

| | QSNN+ / QSCNN+ | QSNN+T / QSCNN+T |
|---|---|---|
| Fires when | α > 0.75 (same for all) | α > θᵢ, its own learned threshold |
| Number of thresholds | 1 | one per neuron (fully connected layers), one per channel (convolution layers) |

**How it is built** (`learn_threshold=True` in `src/neurons.py`):
- The threshold is a trained number that starts at 0.75, so training starts from exactly QSNN+ / QSCNN+.
- It passes through a sigmoid, so it always stays between 0 and 1. α is a probability and never exceeds 1, so a threshold above 1 would mean the neuron could never fire.
- It learns by backpropagation through the same arctan surrogate gradient as the rest of the network.
- It uses its own learning rate, 1e-2, because at the network's 5e-4 it barely moves.
- Everything else (layers, settings, seeds) is identical to QSNN+ / QSCNN+, so any difference comes from the threshold alone.

**Results** (test accuracy %, mean over 3 seeds; full data in [`docs/runs_learned.csv`](docs/runs_learned.csv)):

| Model | MNIST | Fashion-MNIST | KMNIST |
|---|---|---|---|
| QSNN+ | 96.79 | 81.97 | 85.92 |
| **QSNN+T** | 96.65 | 82.02 | 85.87 |
| QSCNN+ | 97.20 | 84.06 | 85.77 |
| **QSCNN+T** | 97.17 | 84.37 | 85.44 |

- **No accuracy gain.** Every difference is within ±0.33 points, smaller than the spread between seeds.
- **The thresholds did learn.** In QSNN+T the 10 output neurons lowered their thresholds to about 0.6–0.7, so they fire more easily. The 1,000 hidden neurons spread out between about 0.4 and 0.9. In QSCNN+T the thresholds moved only slightly, to about 0.75–0.77.
- **Why no gain:** the network already controls how easily each neuron fires through its learned rotation angle θ. A bigger rotation does the same job as a lower threshold, so the extra parameter is redundant.

Learned thresholds (seed 0, dashed line = starting value 0.75):

![Learned thresholds in QSNN+T](docs/thresholds_QSNN.png)
![Learned thresholds in QSCNN+T](docs/thresholds_QSCNN.png)

---

## 11. Conclusion

1. **Experiment 1:** a single QLIF neuron behaves like a classical LIF neuron, once the leak is corrected.
2. **Experiment 2:** we reproduced the paper's accuracy table. We found two problems: the backwards leak, and hidden layers that never learn. Fixing them (QSNN+ / QSCNN+) adds 7–26 points and brings the quantum networks level with classical ones.
3. **Experiment 3:** a learned threshold per neuron does not improve accuracy further. The threshold is not what limits QLIF networks.

---

*Reference: D. Brand and F. Petruccione, "A Quantum Leaky Integrate-and-Fire Spiking Neuron and Network", arXiv:2407.16398 (2024).*
