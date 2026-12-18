# SCMG

SCMG prioritizes cancer driver genes by averaging the raw logits of two models.

- **Bulk** uses a graph neural network with 48 bulk multi-omics features per gene.
- **Single-cell** uses LightGBM with stage-annotated epithelial expression and gene interaction features.

## Setup

For GPU runs, install a CUDA-enabled build of PyTorch first.

```bash
python -m pip install torch torch-geometric lightgbm h5py networkx numpy pandas scipy scikit-learn threadpoolctl
```

## Run

Use one matching `<network>_multiomics.h5` file per run. Supported networks are `CPDB`, `STRING`, `PCNet`, `PATHNET`, `IRef`, and `GGNET`.

Each H5 file contains the network, gene labels, bulk features, and expression counts for 24,000 epithelial cells or nuclei from eight datasets.

Place `CPDB_multiomics.h5` alongside `main.py`, `model.py`, and `utils.py`. From that directory, run stratified five-fold cross-validation.

```bash
python main.py
```

SCMG selects CUDA when available and falls back to CPU. This example runs STRING on CPU.

```bash
python main.py --data STRING_multiomics.h5 --device cpu --output results/STRING
```

The output directory must be new. If you omit `--output`, SCMG creates a timestamped directory.

## Results

- `summary.tsv` reports AUPR, AUROC, F1, and accuracy for SCMG and each branch. The `mean` column averages fold scores. The `pooled_oof` column uses all held-out predictions together.
- `OOF.tsv` contains the held-out logits, labels, and fold assignments for labeled genes.
- `fold_metrics.tsv` lists the metrics for each fold.
