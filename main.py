"""读取任一配套网络的原始计数 H5，完成现场特征生成、五折冷训与融合。"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from model import SCMGBulk, fuse_logits, single_cell_logits
from utils import (
    N_CELLS,
    PCA_COMPONENTS,
    PPI_PROPAGATION_STEPS,
    SC_INPUT_COLUMNS,
    array_hash,
    load_graph,
    load_single_cell,
    prepare_r86,
    save_fold,
    save_summary,
    write_json,
)


STEPS = 1200
LEARNING_RATE = 0.0008
TREE_STEPS = 1200
TREE_PARAMETERS = dict(
    objective="binary", verbosity=-1, num_threads=2, deterministic=True,
    force_col_wise=True, num_leaves=9, max_depth=4, min_data_in_leaf=30,
    learning_rate=0.015, lambda_l2=12.0, lambda_l1=0.1,
    feature_fraction=0.8, bagging_fraction=0.85, bagging_freq=1,
    min_data_in_bin=3, feature_pre_filter=False,
)


def train_bulk(model, features, edges, ids, labels):
    model.train()
    target = torch.as_tensor(labels[ids], device=features.device)
    query = torch.as_tensor(ids, device=features.device)
    weight = target.eq(0).sum() / target.eq(1).sum()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.)
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(features, edges)
        loss = F.binary_cross_entropy_with_logits(logits[query], target, pos_weight=weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % 400 == 0:
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError("分类损失非有限值")
            print(f"  step {step}/{STEPS}  loss {value:.5f}", flush=True)


def run(args):
    started = perf_counter()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("需要可用的显卡或显式指定 --device cpu")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"{output}  原始输入端到端冷训练  {device}", flush=True)
    preparation_start = perf_counter()
    graph, adjacency = load_graph(args.data)
    compact, ppi_features, row, profiles, hashes, feature_timing = prepare_r86(args.data, graph, adjacency, device)
    preprocessing_seconds = perf_counter() - preparation_start
    write_json(output / "preprocessing.json", dict(
        dataset=str(args.data.resolve()), network=graph.network, input_files=[args.data.name],
        nodes=len(graph.genes), cells=N_CELLS,
        input_hashes=hashes, preprocessing_seconds=preprocessing_seconds, **feature_timing,
    ))
    print(f"  共享数据准备完成  {preprocessing_seconds:.2f}s", flush=True)
    write_json(output / "config.json", dict(
        network=graph.network, bulk_variant="balance_common", sc_variant="R86", mode="cold",
        pca_components=PCA_COMPONENTS, ppi_propagation_steps=PPI_PROPAGATION_STEPS,
        sc_input_columns=SC_INPUT_COLUMNS, input_kind="cell_counts_bulk_ppi_h5",
        raw_cells=N_CELLS, split_seed=42, device=str(device),
        torch=str(torch.__version__), steps=STEPS, learning_rate=LEARNING_RATE,
        weight_decay=0, gradient_clip=5, seeds=[42, 43, 44, 45, 46],
        tree_iterations=TREE_STEPS, tree_parameters=TREE_PARAMETERS, fusion=[0.5, 0.5],
        score="native logit", classification_rule="fused_logit >= 0",
        aupr="trapezoidal precision-recall area", nodes=len(graph.genes), labeled=int(graph.benchmark.sum()),
    ))
    features = torch.from_numpy(graph.features).to(device)
    edges = torch.from_numpy(graph.edges).to(device)
    rows, bulk_folds, sc_folds, fused_folds = [], [], [], []
    fold_input_times = []
    for index, mask in enumerate(graph.train):
        fold = index + 1
        seed = 41 + fold
        ids = np.flatnonzero(mask)
        staging = output / f"fold_{fold}.partial"
        staging.mkdir()
        print(f"Fold {fold}/5  train={len(ids)}  test={graph.test[index].sum()}", flush=True)

        sc_start = perf_counter()
        tree_input = load_single_cell(compact, ppi_features, row, profiles[index], mask, device)
        r86_matrix_sha256 = array_hash(tree_input)
        r86_matrix_seconds = perf_counter() - sc_start
        fold_input_times.append(r86_matrix_seconds)
        print(f"  第 {fold} 折现场生成 {SC_INPUT_COLUMNS} 列特征  {r86_matrix_seconds:.2f}s", flush=True)
        recipe = dict(parameters=dict(TREE_PARAMETERS, seed=seed), iterations=TREE_STEPS)
        sc = single_cell_logits(tree_input, ids, graph.labels, recipe)
        sc_seconds = perf_counter() - sc_start
        del tree_input

        bulk_start = perf_counter()
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = SCMGBulk(graph.edges, len(graph.genes)).to(device)
        receipt = dict(fold=fold, seed=seed, training=array_hash(ids), labels=array_hash(graph.labels[ids]),
                       parameters=sum(p.numel() for p in model.parameters()))
        train_bulk(model, features, edges, ids, graph.labels)
        model.eval()
        with torch.inference_mode():
            bulk = model(features, edges).cpu().numpy()
        bulk_seconds = perf_counter() - bulk_start
        del model

        fused = fuse_logits(bulk, sc)
        fold_rows = save_fold(staging, graph, index, bulk, sc, fused)
        write_json(staging / "FIT.json", dict(
            **receipt, bulk_seconds=bulk_seconds, sc_seconds=sc_seconds, mode="cold",
            pca_components=PCA_COMPONENTS, ppi_propagation_steps=PPI_PROPAGATION_STEPS,
            sc_input_columns=SC_INPUT_COLUMNS, r86_matrix_sha256=r86_matrix_sha256,
            r86_matrix_seconds=r86_matrix_seconds,
        ))
        staging.rename(output / f"fold_{fold}")
        rows.extend(fold_rows)
        bulk_folds.append(bulk)
        sc_folds.append(sc)
        fused_folds.append(fused)
        print(f"  SCMG AUPR {fold_rows[0]['AUPR']:.4%}  bulk {bulk_seconds:.1f}s  sc {sc_seconds:.1f}s", flush=True)

    summary = save_summary(output, graph, rows, bulk_folds, sc_folds, fused_folds)
    fits = len(graph.train)
    write_json(output / "timing.json", dict(seconds=perf_counter()-started,
               preprocessing_seconds=preprocessing_seconds, fold_input_seconds=sum(fold_input_times), bulk_fits=fits, sc_fits=fits))
    print(summary[summary.model.eq("SCMG")].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("CPDB_multiomics.h5"),
                        help="六网之一的原始计数 H5 文件，默认使用脚本旁的 CPDB_multiomics.h5")
    parser.add_argument("--output", type=Path, default=Path.cwd() / ("scmg_" + datetime.now().strftime("%Y%m%d_%H%M%S")),
                        help="新建结果目录")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"找不到训练 H5 文件 {args.data}")
    with threadpool_limits(limits=2):
        run(args)
