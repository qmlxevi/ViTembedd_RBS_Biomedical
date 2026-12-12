<p align="center"><img src="figures/logosQTML2024.jpg" width="760" alt="QTML 2024"></p>

# ViT embeddings and quantum pyramidal circuits for biomedical images

[![tests](https://github.com/qmlxevi/ViTembedd_RBS_Biomedical/actions/workflows/tests.yml/badge.svg)](https://github.com/qmlxevi/ViTembedd_RBS_Biomedical/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![Article](https://img.shields.io/badge/IJCARS-10.1007%2Fs11548--026--03696--y-orange.svg)](https://doi.org/10.1007/s11548-026-03696-y)

Code of the article

> X. F. Aragones and M. A. González Ballester. **Vision transformer embeddings and quantum pyramidal
> circuits for biomedical image analysis.** *International Journal of Computer Assisted Radiology and
> Surgery*, 2026. [doi:10.1007/s11548-026-03696-y](https://doi.org/10.1007/s11548-026-03696-y)

A small Vision Transformer (ViT) turns each CT slice of a lung nodule into a short vector of
features. A quantum circuit made of RBS gates, arranged as a pyramid, then classifies the nodule as
benign or malignant. The circuit is simulated exactly, so everything runs on an ordinary computer;
the same circuit can also be exported to PennyLane.

**Latest version.** This repository contains the most recent version of the code, updated since the
article was published.

**Contents:** [How it works](#how-it-works) · [Quick start](#quick-start) ·
[Configurations](#configurations) · [Your own data](#use-it-on-your-own-data) ·
[Repository](#repository-layout) · [Citation](#citation) · [License](#license)

---

## How it works

```mermaid
flowchart TB
    subgraph S1["Steps 1–3 · from the CT cube to a short feature vector"]
        direction LR
        A["CT nodule<br/>32×32×32 cube"] --> B["3 central slices<br/>axial · sagittal · coronal"] --> C["ViT per plane<br/>16-d embedding"] --> D["PCA to k features<br/>scaled to length 1"]
    end
    subgraph S2["Steps 4–6 · quantum head and fusion"]
        direction LR
        E["Load into k qubits<br/>unary encoding"] --> F["RBS pyramid<br/>k → h outputs"] --> G["Linear layer<br/>2 classes"] --> H["Fusion of the 3 planes<br/>benign / malignant"]
    end
    S1 --> S2
```

### Step 1 · Three views of each nodule

Each nodule is a 32×32×32 CT cube `V`. The model looks at the central slice of each plane:
axial `V[16, :, :]`, sagittal `V[:, 16, :]` and coronal `V[:, :, 16]`. Every slice is min–max scaled
and normalised to [−1, 1].

<p align="center"><img src="docs/images/plane_cuts.png" width="560" alt="The three central cuts of a benign and a malignant nodule"></p>

### Step 2 · A small Vision Transformer per plane

The 32×32 slice is cut into 16 patches of 8×8 pixels. Each patch becomes a token, and a learnable
`[CLS]` token is added. After the transformer blocks, the `[CLS]` token is the embedding
**z** ∈ ℝ¹⁶ of the slice.

| model | layers | attention heads | MLP width | parameters |
|---|---|---|---|---|
| ViT1 | 4 | 1 | 32 | 10,290 |
| ViT2 | 8 | 4 | 28 | 18,130 |

<p align="center"><img src="figuresPaper/XeviArticleFinalPetitImatgeP1.png" width="720" alt="ViT: patches, embedding and transformer encoder"></p>

### Step 3 · Compress and normalise

The embeddings are standardised and reduced with PCA to k ∈ {2, 4, 8, 16} features (fitted on the
training nodules only). The vector is then scaled to unit length, so that it can be stored in a
quantum state:

```math
\hat{\mathbf x} = \frac{\mathbf x}{\lVert \mathbf x \rVert}
```

### Step 4 · Load the vector into the circuit

The k numbers go into k qubits with **unary encoding**: x̂ⱼ becomes the amplitude of the state in
which only qubit j is 1. An X gate and a chain of k − 1 RBS gates prepare this state.

```math
\lvert \hat{\mathbf x} \rangle = \sum_{j=0}^{k-1} \hat x_j \, \lvert 0 \cdots 0\, 1_j\, 0 \cdots 0 \rangle
```

### Step 5 · The RBS pyramid

An RBS gate acts on two neighbouring qubits. It rotates the amplitudes of |01⟩ and |10⟩ by an angle θ
and leaves |00⟩ and |11⟩ unchanged:

```math
\mathrm{RBS}(\theta) =
\begin{pmatrix}
1 & 0 & 0 & 0\\
0 & \cos\theta & \sin\theta & 0\\
0 & -\sin\theta & \cos\theta & 0\\
0 & 0 & 0 & 1
\end{pmatrix}
```

A pyramid of RBS gates applies an **orthogonal** k×k matrix U(θ) to the loaded vector. Reading the
last h qubits gives h outputs, **y** = P U(θ) x̂. The circuit has (2k − 1 − h)·h / 2 trainable
angles.

<p align="center"><img src="docs/images/pennylane_circuit.png" width="520" alt="Loader and 4 → 2 pyramid"></p>
<p align="center"><em>k = 4, h = 2: the loader (left of the barrier) and the pyramid; the last two qubits are read.</em></p>

### Step 6 · Classify and combine the planes

A linear layer maps the h outputs to two classes. The whole head has very few parameters, from
7 for (k, h) = (2, 2) to 154 for (16, 16). Each plane gets its own ViT and head. The three predictions
are then fused (mean, AUC-weighted mean, vote or product). Early fusion of the images and fusion of
the embeddings are also available.

<p align="center"><img src="figuresPaper/XeviArticleTerceraPetit.png" width="720" alt="Embeddings, PCA, RBS circuit and classifier"></p>

The circuit can be simulated in three ways, which agree to machine precision (`qopc verify`):

| simulator | what it stores | used for |
|---|---|---|
| `unary` | the k amplitudes (a k×k orthogonal matrix) | training (fast) |
| `statevector` | all 2ᵏ amplitudes, in PyTorch | checking the circuit gate by gate |
| `pennylane` | a PennyLane QNode | drawing, shot noise, other devices |

More detail, with worked numerical examples: [docs/METHOD.md](docs/METHOD.md).

---

## Quick start

```mermaid
flowchart LR
    A["1 · Clone"] --> B["2 · Install"] --> C["3 · Test<br/>(no data)"] --> D["4 · Get the data"] --> E["5 · Check<br/>the inputs"] --> F["6 · Run"]
```

**1. Get the code**

```bash
git clone https://github.com/qmlxevi/ViTembedd_RBS_Biomedical.git
cd ViTembedd_RBS_Biomedical
```

**2. Install** (Python 3.10 or newer; a virtual environment is recommended)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[quantum]"          # PyTorch, scikit-learn, PennyLane, ...
```

**3. Check that everything works** (under a minute, on synthetic data; nothing to download)

```bash
qopc run --config configs/synthetic_smoke.yaml
```

**4. Get the data.** Download the folder `cubes_selected/` (681 cubes, one `.npy` file per nodule) from
[Google Drive](https://drive.google.com/drive/folders/1hKr88xRUFkZA641HPnG72sk3kWF0KvDS?usp=sharing)
and place it next to the metadata table:

```
data/
├── infoNodul681.xlsx       (already in the repository)
└── cubes_selected/
    ├── <idop>.npy          32 × 32 × 32, 8-bit
    └── ...
```

**5. Check what the model will see**

```bash
qopc inspect-data --config configs/paper_vit1.yaml
```

It prints the number of nodules, patients and classes. It also saves `data_inspection/model_inputs.png`,
with the images exactly as the ViT receives them, and `data_inspection/plane_cuts.png`.

**6. Run the article's pipeline**

```bash
qopc run --config configs/paper_vit1.yaml       # ViT1: about 25 min on a 2-core CPU
qopc run --config configs/paper_vit2.yaml       # ViT2
```

Each run writes a folder `runs/<name>_<date>/`:

| file | contents |
|---|---|
| `report/summary.md` | AUC (with 95% CI), accuracy and balanced accuracy for every plane, head and fusion rule; `summary.csv` adds F1, Brier score, SDs and timings |
| `report/comparisons.csv` | paired comparison of every head with the ViT on the same test nodules |
| `report/figures/`, `report/tables/` | figures, and LaTeX tables ready for a manuscript |
| `metrics.csv`, `predictions.csv.gz` | every metric and every predicted probability |
| `splits.csv`, `config_resolved.yaml` | the exact partitions and settings, for reproducibility |

Any setting can be changed from the command line, for example
`--set splits.n_repeats=3 vit.preset=vit2`, or `--data-root /path/to/data`.

---

## Configurations

| file | what it runs |
|---|---|
| [`paper_vit1.yaml`](configs/paper_vit1.yaml) | the article's pipeline with ViT1: 10 patient-grouped partitions (481 / 100 / 100), ten (k, h) heads, late fusion |
| [`paper_vit2.yaml`](configs/paper_vit2.yaml) | the same with ViT2 |
| [`paper_early_fusion.yaml`](configs/paper_early_fusion.yaml) | early fusion: two or three slices side by side, one ViT per composite image |
| [`paper_qsvm.yaml`](configs/paper_qsvm.yaml) | quantum-kernel SVMs (ZZ feature map, unary RBS kernel) and an RBF SVM on 10 PCA or DCT features |
| [`crossval.yaml`](configs/crossval.yaml) | 5 × 5 patient-grouped cross-validation with paired statistics and all fusion strategies |
| [`template_your_dataset.yaml`](configs/template_your_dataset.yaml) | starting point for your own images or volumes |
| [`medmnist_2d.yaml`](configs/medmnist_2d.yaml), [`medmnist_nodule3d.yaml`](configs/medmnist_nodule3d.yaml) | MedMNIST benchmarks (2-D and 3-D) |
| [`synthetic_smoke.yaml`](configs/synthetic_smoke.yaml) | quick end-to-end test, no data needed |

Every key is explained in [docs/CONFIG.md](docs/CONFIG.md).

---

## Use it on your own data

The method works for any **binary** classification of 2-D images or 3-D volumes. You do not need to
write code: describe the data in a table and a configuration file.

```mermaid
flowchart LR
    A["1 · Files + labels.csv<br/>file · label · patient"] --> B["2 · Copy the template<br/>configs/my_dataset.yaml"] --> C["3 · qopc inspect-data<br/>look at the inputs"] --> D["4 · qopc run<br/>runs/…/report"]
```

**1.** Put the files in a folder and list them in a table, one row per sample:

```
data/my_dataset/
├── labels.csv
└── images/
    ├── case001.png
    └── ...
```

```csv
file,label,patient
case001.png,benign,P001
case002.png,malignant,P001
case003.png,benign,P002
```

The `patient` column keeps all samples of a patient on the same side of every split. Use it whenever
a patient has more than one sample.

**2.** Copy [`configs/template_your_dataset.yaml`](configs/template_your_dataset.yaml) and set the
paths, the label of the positive class and the image size:

```yaml
data:
  type: folder
  root: data/my_dataset
  table: labels.csv
  files_dir: images
  group_col: patient
  positive_labels: [malignant]   # class 1; every other label is class 0
  resize_to: 32                  # every image (or volume) is resampled to 32 x 32 (x 32)
```

**3–4.** Check the inputs, then run:

```bash
qopc inspect-data --config configs/my_dataset.yaml
qopc run          --config configs/my_dataset.yaml
```

2-D images use a single view. For 3-D volumes, the three central planes are used and fused, as for
the lung nodules. A MedMNIST `.npz` file can be used directly (`type: medmnist`), and multi-class
datasets become binary tasks with `positive_labels`. See [docs/DATASETS.md](docs/DATASETS.md) for all
the options and advice for new datasets.

The quantum head can also be used on its own in PyTorch:

```python
import torch
from qopc.models import QOPCHead

head = QOPCHead(k=8, h=4)        # unit-length scaling, loader, 8 -> 4 pyramid, Linear(4 -> 2)
logits = head(torch.randn(5, 8)) # shape (5, 2); 22 angles + 10 weights
```

---

## Repository layout

```
src/qopc/        the Python package
  data/            loading datasets, planes, preprocessing, patient-grouped splits
  models/          ViT, quantum and classical heads, quantum-kernel SVM
  quantum/         RBS gate, loader, pyramid; unary, statevector and PennyLane simulators
  training/        training loops, PCA features
  evaluation/      metrics, fusion rules, statistics, reports
  pipeline/        configuration, experiment runner, simulator verification
configs/         ready-to-run experiment configurations
docs/            METHOD.md, DATASETS.md, CONFIG.md and images
tests/           unit and end-to-end tests (pytest)
data/            metadata of the 681 nodules (cubes: see Quick start, step 4)
figuresPaper/    figures of the article
fullRawData/     summary results reported in the article
```

Run the tests with `pip install -e ".[quantum,test]"` and then `pytest`.

---

## Citation

If you use this code, please cite the article:

```bibtex
@article{aragones2026vit,
  title   = {Vision transformer embeddings and quantum pyramidal circuits for biomedical image analysis},
  author  = {Aragones, Xavi F. and Gonz{\'a}lez Ballester, Miguel A.},
  journal = {International Journal of Computer Assisted Radiology and Surgery},
  year    = {2026},
  doi     = {10.1007/s11548-026-03696-y}
}
```

The orthogonal pyramidal circuits follow Kerenidis, Landman and Prakash, *Classical and quantum
algorithms for orthogonal neural networks*
([arXiv:2106.07198](https://arxiv.org/abs/2106.07198)), and Landman et al., *Quantum methods for
neural networks and application to medical image classification*, Quantum 6, 881 (2022).

## License

The code is released under the [MIT License](LICENSE). The nodule data are derived from the
LIDC-IDRI collection (The Cancer Imaging Archive, CC BY 3.0) and keep their own terms; see
[data/readme.md](data/readme.md).

## Authors

- **Xavi F. Aragones**¹ ²
- **Miguel A. González Ballester**¹ ³ ⁴

¹ BCN Medtech, Dept. of Engineering, Universitat Pompeu Fabra, Barcelona, Spain ·
² Parc Tecnològic TecnoCampus Mataró-Maresme – UPF, Spain ·
³ Quantic, Barcelona Supercomputing Center, Barcelona, Spain ·
⁴ ICREA, Barcelona, Spain
