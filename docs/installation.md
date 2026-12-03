# Installation

Run the commands from the repository root. The reference environment uses Python 3.9, PyTorch 2.6 with CUDA 12.6, PyTorch Geometric 2.6.1, and FAIRChem Core 1.10.0. The manuscript training and physical analyses require a CUDA-capable NVIDIA GPU. The polarization unit tests run on CPU.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell. Use a Python 3.9 interpreter to create it.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install torch-scatter torch-sparse torch-cluster -f https://data.pyg.org/whl/torch-2.6.0+cu126.html
python -m pip install -r requirements.txt
python -m pip install --no-deps fairchem-core==1.10.0
python -m pip install --no-deps -e .
```

FAIRChem 1.10.0 declares a PyTorch 2.4 dependency. The separate installation preserves the PyTorch 2.6 version used for the experiments. For wheel availability and driver requirements, consult the upstream installation guides. [PyTorch](https://pytorch.org/get-started/previous-versions/), [PyG](https://pytorch-geometric.readthedocs.io/en/2.6.0/notes/installation.html), [FAIRChem](https://pypi.org/project/fairchem-core/1.10.0/).

```bash
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python -m unittest discover -s tests -v
```

## Additional baseline dependencies

XGBoost, PIP, PaiNN, and EquiformerV2 use the main environment. Install these optional dependencies only for the corresponding baselines.

| Baseline | Setup |
| --- | --- |
| NequIP | `python -m pip install nequip==0.6.2` |
| MACE-OFF23 | `python -m pip install --target .baseline_deps --no-deps -r requirements-mace.txt`. Download the upstream [MACE-OFF23 small checkpoint](https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_small.model) to `.baseline_deps/MACE-OFF23_small.model`. Use a separate Python process for MACE runs so the serialized model loads with its matching e3nn version. |
| mbGDML | `python -m pip install --target .official_baselines numpy==1.26.4 mbGDML==0.1.1`. The isolated target directory supplies the baseline's Pydantic 1 dependency. |

Continue with [dataset preparation](datasets.md).
