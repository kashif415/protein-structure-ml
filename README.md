# 🧪 Protein Structure ML

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.1+-red.svg)](https://pytorch.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

Deep learning toolkit for protein structure prediction, analysis, and design. Wraps ESMFold and AlphaFold2, and includes original graph neural networks for contact-map prediction, binding-site detection, and structure scoring.

## ✨ Features

- **Structure prediction**: ESMFold (single-sequence), AlphaFold2/ColabFold, OmegaFold
- **Sequence embeddings**: ESM-2, ProtBERT, ProtT5
- **Contact maps**: Transformer-based contact prediction from MSA
- **Binding sites**: Graph neural network for pocket prediction
- **Structure scoring**: pLDDT, pTM, TM-score, GDT-TS, lDDT, RMSD
- **Protein design**: ProteinMPNN sequence design
- **Visualization**: py3Dmol, PyMOL scripting

## 🔧 Installation

```bash
git clone https://github.com/kashif415/protein-structure-ml.git
cd protein-structure-ml
mamba env create -f environment.yml
mamba activate protein-ml
pip install -e .
```

For GPU (CUDA 11.8+):
```bash
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
```

## 🚀 Quick Start

```python
from protein_ml import StructurePredictor, StructureAnalyzer

# Predict structure from sequence
predictor = StructurePredictor(model="esmfold")
result = predictor.predict("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ...")

result.save("my_protein.pdb")
print(f"Mean pLDDT: {result.mean_plddt:.2f} ({result.confidence})")

# Analyze the structure
analyzer = StructureAnalyzer(result)
print(f"Secondary structure: {analyzer.secondary_structure()}")
print(f"Binding pockets: {analyzer.find_pockets()}")
```

### CLI

```bash
# Batch predict structures
protein-predict --input sequences.fasta --output results/ --model esmfold --device cuda

# Compare predicted vs reference
protein-score --pred model.pdb --ref reference.pdb --metrics tm_score,lddt
```

## 📊 Benchmarks (CASP15)

| Model | Mean TM-Score | GDT-TS | Runtime (300aa) |
|-------|--------------:|-------:|----------------:|
| ESMFold | 0.68 | 54.2 | 15s (GPU) |
| AlphaFold2 (MSA) | 0.82 | 68.1 | 8 min (GPU) |
| OmegaFold | 0.62 | 49.8 | 20s (GPU) |

## 📁 Structure

```
protein-structure-ml/
├── protein_ml/
│   ├── models/
│   │   ├── esmfold_wrapper.py
│   │   ├── alphafold_wrapper.py
│   │   ├── binding_site_gnn.py         # Original model
│   │   └── contact_transformer.py      # Original model
│   ├── embeddings/esm.py
│   ├── analysis/
│   │   ├── metrics.py                  # TM-score, lDDT, GDT
│   │   ├── geometry.py
│   │   └── pockets.py
│   ├── design/proteinmpnn.py
│   └── visualization/
├── notebooks/
├── tests/
└── data/examples/
```

## 📝 Citation

```bibtex
@software{protein_ml_2024,
  author = {Kashif Saleem},
  title  = {Protein Structure ML: Deep Learning for Protein Analysis},
  year   = {2024}
}
```

## 📄 License

Apache License 2.0
