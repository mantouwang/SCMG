"""由细胞级表达、Bulk 数据和蛋白互作图即时生成训练输入。"""

import hashlib
import json
import warnings
from dataclasses import dataclass
from time import perf_counter

import h5py
import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, auc, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold


NETWORKS = ("CPDB", "STRING", "PCNet", "PATHNET", "IRef", "GGNET")
CELLS_PER_GROUP = 1000
SOURCES = ("GSE251990", "GSE161277", "GSE218170", "GSE253572",
           "GSE308103", "GSE200334", "GSE201348", "GSE290927")
STAGES = ("normal", "precancer", "cancer")
N_CELLS = len(SOURCES) * len(STAGES) * CELLS_PER_GROUP
PCA_COMPONENTS = 128
PPI_PROPAGATION_STEPS = 2
SC_INPUT_COLUMNS = (508 + PCA_COMPONENTS) * (1 + PPI_PROPAGATION_STEPS) + 123
H5_SCHEMAS = ("scmg_cpdb_raw_counts_v1", "scmg_raw_counts_v1")


@dataclass
class GraphInputs:
    network: str
    features: np.ndarray
    edges: np.ndarray
    genes: np.ndarray
    labels: np.ndarray
    train: np.ndarray
    test: np.ndarray
    benchmark: np.ndarray


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def load_graph(data_file):
    """读取单 H5 网络输入并按原分层规则重建五折。"""
    with h5py.File(data_file, "r") as h5:
        network = h5.attrs.get("network_name")
        if network not in NETWORKS or h5.attrs.get("schema") not in H5_SCHEMAS or h5.attrs.get("split_seed") != 42:
            raise ValueError("请使用配套的六网原始计数 H5 数据文件")
        genes = h5["gene_symbols"].asstr()[:].astype(str)
        features = h5["features_raw/bulk"][:].astype(np.float32)
        labels = h5["labels"][:].reshape(-1).astype(np.float32)
        benchmark = h5["benchmark_mask"][:]
        if benchmark.shape != labels.shape or benchmark.dtype != bool:
            raise ValueError("基准标注掩码与标签不一致")
        adjacency = sparse.csr_matrix(h5["network"][:] != 0, dtype=np.float32)

    nodes = len(genes)
    if (features.shape != (nodes, 48) or len(set(genes)) != nodes
            or not np.isfinite(features).all() or labels.shape != (nodes,)
            or adjacency.shape != (nodes, nodes)):
        raise ValueError(f"{network} 输入与基因映射异常")
    values, class_counts = np.unique(labels[benchmark], return_counts=True)
    if not np.array_equal(values, [0, 1]) or class_counts.min() < 5:
        raise ValueError(f"{network} 的基准标签无法用于分层五折")

    nodes_with_labels = np.flatnonzero(benchmark)
    train = np.zeros((5, nodes), dtype=bool)
    test = np.zeros_like(train)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_index, test_index) in enumerate(splitter.split(nodes_with_labels, labels[nodes_with_labels])):
        train[fold, nodes_with_labels[train_index]] = True
        test[fold, nodes_with_labels[test_index]] = True
    np.testing.assert_array_equal(test.sum(axis=0), benchmark)
    np.testing.assert_array_equal(train, benchmark & ~test)

    edges = np.stack(adjacency.nonzero()).astype(np.int64)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency.sort_indices()
    return GraphInputs(network, features, edges, genes, labels, train, test, benchmark), adjacency


def load_cells(data_file, genes):
    """将 H5 的三阶段计数块恢复为原训练使用的细胞顺序。"""
    nodes = len(genes)
    stage_cells = len(SOURCES) * CELLS_PER_GROUP
    counts = np.empty((nodes, N_CELLS), dtype=np.float32)
    donors = np.empty(N_CELLS, dtype=object)
    library_totals = np.empty(N_CELLS, dtype=np.int64)
    expected_sources = np.repeat(SOURCES, CELLS_PER_GROUP)
    cell_ids = []

    with h5py.File(data_file, "r") as h5:
        np.testing.assert_array_equal(h5["gene_symbols"].asstr()[:], genes)
        coverage = h5["features_raw/scrna_coverage"][:]
        for stage_index, stage in enumerate(STAGES):
            matrix = h5[f"features_raw/scrna/{stage}"]
            metadata = h5[f"cell_metadata/{stage}"]
            source_labels = metadata["source"].asstr()[:]
            stage_ids = metadata["cell_id"].asstr()[:]
            stage_donors = metadata["donor"].asstr()[:]
            stage_totals = metadata["library_total"][:]
            if matrix.shape != (nodes, stage_cells) or matrix.dtype != np.float32:
                raise ValueError(f"{stage} 的计数矩阵维数或类型异常")
            if any(values.shape != (stage_cells,) for values in (stage_ids, stage_donors, stage_totals)):
                raise ValueError(f"{stage} 的细胞注释与计数矩阵不一致")
            np.testing.assert_array_equal(source_labels, expected_sources)
            if np.any(stage_ids == "") or np.any(stage_donors == ""):
                raise ValueError(f"{stage} 的细胞或供体标识为空")
            if (not np.issubdtype(stage_totals.dtype, np.integer)
                    or np.any(stage_totals[CELLS_PER_GROUP:] <= 0)):
                raise ValueError(f"{stage} 的原始文库总量异常")
            cell_ids.extend(stage_ids.tolist())

            for source_index in range(len(SOURCES)):
                start = source_index * CELLS_PER_GROUP
                h5_columns = slice(start, start + CELLS_PER_GROUP)
                input_columns = cell_slice(source_index, stage_index)
                matrix.read_direct(counts, np.s_[:, h5_columns], np.s_[:, input_columns])
                donors[input_columns] = stage_donors[h5_columns]
                library_totals[input_columns] = stage_totals[h5_columns]

    if coverage.shape != (nodes, len(SOURCES), len(STAGES)) or coverage.dtype != bool:
        raise ValueError("单细胞基因覆盖标记与来源及阶段不一致")
    if len(set(cell_ids)) != N_CELLS:
        raise ValueError("单细胞 ID 存在重复")
    return counts, coverage, donors, library_totals


def normalize_cell_expression(counts, library_totals):
    """按原采集口径将同一批细胞的计数转换为对数表达。"""
    logged = np.empty_like(counts, order="C")
    for si in range(len(SOURCES)):
        for ti in range(len(STAGES)):
            block = cell_slice(si, ti)
            values = np.array(counts[:, block], dtype=np.float32, order="C", copy=True)
            if si == 0:
                # 胃来源的作者连续读数按当次输入列总量归一化。
                denominator = values.sum(axis=0, dtype=np.float64).astype(np.float32)
                if (denominator <= 0).any():
                    raise ValueError("胃来源存在没有有效表达量的细胞")
                logged[:, block] = np.log1p(values / denominator * np.float32(10000))
            else:
                normalized = np.log1p(values.astype(np.float64) / library_totals[block] * 10000.0)
                # 保留来源表达矩阵文本导出的十位有效数字精度。
                measured = normalized > 0
                positive = normalized[measured]
                scale = np.power(10.0, 9 - np.floor(np.log10(positive)))
                normalized[measured] = np.rint(positive * scale) / scale
                logged[:, block] = normalized
    if not np.isfinite(logged).all():
        raise ValueError("逐细胞归一化结果异常")
    return logged


def cell_slice(source, stage):
    start = (source * len(STAGES) + stage) * CELLS_PER_GROUP
    return slice(start, start + CELLS_PER_GROUP)


def segment_neighbors(values, columns, counts):
    if columns.numel() <= 1_000_000 or values.shape[1] <= 32:
        messages = values.index_select(0, columns)
        return torch.segment_reduce(messages, "sum", lengths=counts, axis=0)
    # 大图沿特征列分块，保留每列邻居累加顺序。
    return torch.cat([torch.segment_reduce(part.index_select(0, columns), "sum", lengths=counts, axis=0)
                      for part in values.split(32, dim=1)], dim=1)


def stage_summaries(aggregates):
    """保留发布版的 13 项汇总及三个阶段的来源分块。"""
    count_sum, detection_rate, lognorm_mean, expressing_mean, cells = (
        np.stack([item[i] for item in aggregates], axis=1) for i in range(5)
    )
    # 每个阶段的细胞数以阶段和来源索引广播。
    cells = cells.T
    count_mean = np.log1p(count_sum / (cells.reshape(1, 3, -1) + 1e-6)).astype(np.float32)
    blocks = np.stack([lognorm_mean, detection_rate, expressing_mean, count_mean], axis=-1).astype(np.float32)
    source_log = blocks[..., 0]
    source_expr = blocks[..., 2]

    def source_correct(values):
        return values - values.mean(axis=1, keepdims=True) + values.mean(axis=(1, 2), keepdims=True)

    def consistency(differences):
        mean = differences.mean(axis=1)
        agree = (np.sign(differences) == np.sign(mean)[:, None]).mean(axis=1)
        small = (np.abs(differences) <= 1e-6).mean(axis=1)
        return np.where(np.abs(mean) > 1e-6, agree, small).astype(np.float32)

    stage_log = source_correct(source_log).mean(axis=2)
    stage_detect = blocks[..., 1].mean(axis=2)
    stage_expr = source_correct(source_expr).mean(axis=2)
    source_agreement = ((consistency(source_log[:, 1] - source_log[:, 0])
                         + consistency(source_log[:, 2] - source_log[:, 1])
                         + consistency(source_log[:, 2] - source_log[:, 0])) / 3.0).astype(np.float32)
    static = np.column_stack([stage_log, stage_detect, stage_expr, stage_log[:, 1] - stage_log[:, 0],
                              stage_log[:, 2] - stage_log[:, 1], stage_log[:, 2] - stage_log[:, 0],
                              source_agreement]).astype(np.float32)
    return blocks, static


def cell_statistics(counts, logged, coverage, adjacency, device):
    """计算基因的单细胞汇总及表达分布，矩阵仅在内存中使用。"""
    nodes = len(counts)
    columns = torch.as_tensor(adjacency.indices.astype(np.int64), device=device)
    row_counts = torch.as_tensor(np.diff(adjacency.indptr).astype(np.int64), device=device)
    aggregates = []
    distribution = np.zeros((nodes, 3, 8, 20), dtype=np.float32)
    for ti, stage in enumerate(STAGES):
        count_sum = np.empty((nodes, 8), dtype=np.float32)
        detection = np.empty_like(count_sum)
        means = np.empty_like(count_sum)
        positive = np.empty_like(count_sum)
        for si, source in enumerate(SOURCES):
            block = cell_slice(si, ti)
            count_sum[:, si] = counts[:, block].sum(1, dtype=np.float64).astype(np.float32)
            # 按原计算顺序保留数组布局和表达值的舍入。
            x = np.array(logged[:, block], order="F" if si < 3 else "C", copy=True)
            positive_cells = (x > 0).sum(1)
            sums = x.sum(1, dtype=np.float64)
            detection[:, si] = positive_cells / CELLS_PER_GROUP
            means[:, si] = sums / CELLS_PER_GROUP
            positive[:, si] = np.divide(sums, positive_cells, out=np.zeros_like(sums), where=positive_cells > 0)
            distribution[:, ti, si] = distribution_statistics(x, columns, row_counts, device)
            print(f"  单细胞统计  {source} {stage}", flush=True)
        aggregates.append((count_sum, detection, means, positive, np.full(8, CELLS_PER_GROUP, np.float32)))

    pb, static = stage_summaries(aggregates)
    differences = np.stack([pb[:, 1] - pb[:, 0], pb[:, 2] - pb[:, 1], pb[:, 2] - pb[:, 0]], 1)
    base = np.concatenate([static, pb.reshape(nodes, -1), differences.reshape(nodes, -1)], 1).astype(np.float32)
    mean = distribution.mean(2)
    deviation = distribution.std(2)
    upper = np.sort(distribution, axis=2)[:, :, -2:].mean(2)
    differences = np.stack([mean[:, 1] - mean[:, 0], mean[:, 2] - mean[:, 1], mean[:, 2] - mean[:, 0]], 1)
    source_differences = np.stack([distribution[:, 1] - distribution[:, 0],
                                  distribution[:, 2] - distribution[:, 1],
                                  distribution[:, 2] - distribution[:, 0]], 1)
    coverage = coverage.transpose(0, 2, 1).astype(np.float32)
    compact = np.concatenate([base, mean.reshape(nodes, -1), deviation.reshape(nodes, -1),
                              upper.reshape(nodes, -1), differences.reshape(nodes, -1),
                              np.mean(np.sign(source_differences), 2).reshape(nodes, -1),
                              coverage.mean(2)], 1).astype(np.float32)
    if compact.shape != (nodes, 508) or not np.isfinite(compact).all():
        raise ValueError("单细胞汇总矩阵异常")
    return compact


def distribution_statistics(x, columns, counts, device):
    (n, c) = x.shape
    out = np.zeros((n, 20), np.float32)
    means = x.mean(1)
    var = x.var(1)
    std = np.sqrt(var)
    for start in range(0, n, 256):
        z = x[start:start + 256].astype(np.float64)
        m = z.mean(1)
        v = z.var(1)
        sd = np.sqrt(v)
        sort = np.sort(z, axis=1)
        total = sort.sum(1)
        pos = np.where(z > 0, z, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pq = np.nanquantile(pos, [0.25, 0.5, 0.75, 0.9], axis=1).T
            ps = np.nanstd(pos, axis=1)
        q = np.quantile(z, [0.9, 0.95, 0.99], axis=1).T
        weights = np.divide(z, total[:, None], out=np.zeros_like(z), where=total[:, None] > 0)
        entropy = -(weights * np.log(np.maximum(weights, 1e-30))).sum(1) / np.log(c)
        gini = np.divide((sort * np.arange(1, c + 1)[None, :]).sum(1) * 2, total * c, out=np.zeros_like(total), where=total > 0) - (c + 1) / c
        gini[total == 0] = 0
        skew = np.mean((z - m[:, None]) ** 3, 1) / np.maximum(sd, 1e-06) ** 3
        stats = np.column_stack([np.log1p(v), np.log1p(sd / np.maximum(m, 1e-06)), ps, pq, q, sort[:, -1], sort[:, -10:].sum(1) / np.maximum(total, 1e-09), sort[:, -100:].sum(1) / np.maximum(total, 1e-09), gini, entropy, np.sign(skew) * np.log1p(np.abs(skew))])
        out[start:start + len(z), :16] = np.nan_to_num(stats)
    valid = std > 1e-06
    z = (x - means[:, None]) / np.maximum(std[:, None], 1e-06)
    z[~valid] = 0
    with torch.no_grad():
        standardized = torch.from_numpy(z).to(device)
        is_variable = torch.from_numpy(valid.astype(np.float32)).to(device)
        valid_neighbors = segment_neighbors(is_variable[:, None], columns, counts)
        denominator = valid_neighbors.clamp_min(1)
        neighbor = segment_neighbors(standardized, columns, counts) / denominator
        correlation = (standardized * neighbor).mean(1)
        coherence = neighbor.square().mean(1).sqrt()
        fraction = denominator[:, 0] / counts.clamp_min(1)
        fraction[valid_neighbors[:, 0] == 0] = 0
        out[:, 16:] = torch.stack([correlation, coherence, correlation / coherence.clamp_min(1e-06),
                                   fraction], 1).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("单细胞表达分布统计异常")
    return out


def structural_features(a,degree):
    g = nx.from_scipy_sparse_array(a)
    stats = []

    def add(values):
        stats.append(np.asarray(values, np.float32))
    add(np.log1p(degree))
    cores=np.array([v for _,v in sorted(nx.core_number(g).items())],np.float32);add(np.log1p(cores))
    cl=np.array([v for _,v in sorted(nx.clustering(g).items())],np.float32);add(cl);add(np.log1p(cl*degree*(degree-1)/2))
    from scipy.sparse.linalg import eigsh
    _,vectors=eigsh(a.astype(np.float64),k=1,which='LA',v0=np.ones(a.shape[0]),tol=0)
    ev=np.abs(vectors[:,0].astype(np.float32));add(np.log1p(ev*len(g)))
    print(f"  PPI 中心度  {len(g)} 个基因  {g.number_of_edges()} 条边", flush=True)
    between=nx.betweenness_centrality(g,k=96,seed=42);bv=np.array([between[i] for i in range(len(g))],np.float32);add(np.log1p(bv*len(g)))
    row=(sparse.diags(1/np.maximum(degree,1))@a).tocsr()
    for v in (cores, cl, np.log1p(degree), ev * len(g), bv * len(g)):
        mean=np.asarray(row@v).ravel();std=np.sqrt(np.maximum(np.asarray(row@(v*v)).ravel()-mean**2,0))
        add(mean);add(std);add(np.asarray(row@mean).ravel())
    result=np.stack(stats,1);assert np.isfinite(result).all()
    return result


def topology_features(s, degree):
    a = s.copy()
    a.setdiag(0)
    a.eliminate_zeros()
    a.data[:] = 1
    raw_svd = TruncatedSVD(n_components=64, n_iter=7, random_state=34001).fit_transform(a).astype(np.float32)
    norm_svd = TruncatedSVD(n_components=32, n_iter=7, random_state=34002).fit_transform(s).astype(np.float32)
    row = (sparse.diags(1 / np.maximum(degree, 1)) @ a).tocsr()
    logd = np.log1p(degree)
    mean = np.asarray(row @ logd).ravel()
    std = np.sqrt(np.maximum(np.asarray(row @ logd ** 2).ravel() - mean ** 2, 0))
    maxd = np.asarray(a.multiply(logd.reshape(1, -1)).max(axis=1).toarray()).ravel()
    nei_sum = np.log1p(np.asarray(a @ degree).ravel())
    pr = np.full(len(degree), 1 / len(degree), dtype=np.float32)
    for _ in range(80):
        pr = 0.85 * (row.T @ pr + pr[degree == 0].sum() / len(degree)) + 0.15 / len(degree)
    topo = np.column_stack([raw_svd, norm_svd, mean, std, maxd, nei_sum, np.log1p(pr * len(pr)), logd]).astype(np.float32)
    assert topo.shape == (len(degree), 102) and np.isfinite(topo).all()
    return topo


def within_donor_profile(values, donors):
    out = values.copy()
    for donor in np.unique(donors):
        indices = np.flatnonzero(donors == donor)
        group = out[:, indices]
        out[:, indices] = group - group.mean(axis=1, keepdims=True)
    energy = np.einsum("ij,ij->i", out, out)
    good = energy > 1e-12
    out /= np.where(good, np.sqrt(energy), 1)[:, None]
    out[~good] = 0
    return out, good


def sketch_weights(reference, width, seed):
    rng = np.random.RandomState(seed)
    out = np.zeros((len(reference), width), dtype=np.float32)
    n = int(reference.sum())
    assert n > width
    out[reference] = (2*rng.randint(0, 2, size=(n,width))-1) / np.sqrt(n)
    return out


def correlate_with_reference(profile, weights, device):
    x = torch.from_numpy(profile).to(device)
    w = torch.from_numpy(weights).to(device)
    with torch.no_grad():
        ans = x @ (x.T @ w)
        ans -= x.square().sum(1, keepdim=True) * w
    return ans.cpu().numpy()


def reference_center(values, available, reference):
    assert (reference & ~available).sum() == 0
    centered = values[reference].astype(np.float64)
    centered -= centered.mean(axis=0, keepdims=True)
    scale = float(np.sqrt(np.mean(centered ** 2)))
    assert np.isfinite(scale) and scale > 1e-8
    result = np.zeros_like(values, dtype=np.float32)
    result[available] = ((values[available] - values[reference].mean(axis=0)) / scale).astype(np.float32)
    return result, scale


def build_profile_views(logged, donors, masks, device):
    """按训练折参考基因生成阶段相邻的表达相关性投影。"""
    profiles = [np.empty((len(logged), 1024), dtype=np.float32) for _ in masks]
    for si, source in enumerate(SOURCES):
        normalized_stages = []
        eligible_stages = []
        for ti in range(len(STAGES)):
            block = cell_slice(si, ti)
            x = np.array(logged[:, block], np.float64)
            counts = (x > 0).sum(1)
            x -= x.mean(1, keepdims=True)
            norm = np.linalg.norm(x, axis=1, keepdims=True)
            profile = np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-8).astype(np.float32)
            centered, variable = within_donor_profile(profile, donors[block])
            normalized_stages.append(centered)
            eligible_stages.append(variable & (counts >= 20))
        available = np.logical_and.reduce(eligible_stages)
        for index, mask in enumerate(masks):
            reference = mask & available
            weights = sketch_weights(reference, 64, 860042 + 100 * (index + 1) + si)
            normal, precancer, cancer = [correlate_with_reference(values, weights, device)
                                         for values in normalized_stages]
            for pair, values in enumerate((.5 * (precancer + normal), .5 * (cancer + precancer))):
                projected, _ = reference_center(values, available, reference)
                start = (2 * si + pair) * 64
                profiles[index][:, start:start + 64] = projected
        print(f"  单细胞阶段投影  {source}", flush=True)
    return profiles


def training_pca(profiles, training, device):
    """只使用本折训练基因拟合 PCA，随后转换全图基因。"""
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    own = torch.as_tensor(np.array(profiles[training], dtype=np.float32, copy=True), device=device)
    center = own.mean(0, keepdim=True)
    centered = own - center
    with torch.no_grad():
        _, _, components = torch.pca_lowrank(centered, q=PCA_COMPONENTS, center=False, niter=4)
        pivot = components.abs().argmax(dim=0)
        direction = components[pivot, torch.arange(PCA_COMPONENTS, device=device)].sign()
        components = components * direction[None, :]
        basis = components.cpu().numpy().copy()
        mean = center.cpu().numpy().copy()

    embedding = np.empty((len(profiles), PCA_COMPONENTS), dtype=np.float32)
    for start in range(0, len(profiles), 256):
        rows = np.array(profiles[start:start + 256], np.float32, copy=True)
        embedding[start:start + len(rows)] = (rows - mean) @ basis
    if not np.isfinite(embedding).all():
        raise ValueError("折内 PCA 输出异常")
    return embedding


def prepare_r86(data_file, graph, adjacency, device):
    """在本次训练中构造基础统计、PPI 和折级投影。"""
    counts, coverage, donors, library_totals = load_cells(data_file, graph.genes)
    start = perf_counter()
    logged = normalize_cell_expression(counts, library_totals)
    normalization_seconds = perf_counter() - start
    expression_sha256 = array_hash(logged)
    print(f"  逐细胞计数归一化完成  {normalization_seconds:.2f}s", flush=True)

    start = perf_counter()
    compact = cell_statistics(counts, logged, coverage, adjacency, device)
    cell_seconds = perf_counter() - start
    del counts, coverage

    start = perf_counter()
    degree = np.asarray(adjacency.sum(1)).ravel().astype(np.float32)
    row = (sparse.diags(1 / degree.clip(1)) @ adjacency).tocsr()
    full = adjacency + sparse.eye(adjacency.shape[0], format="csr", dtype=np.float32)
    inv = 1 / np.sqrt(np.maximum(np.asarray(full.sum(1)).ravel(), 1))
    normalized = (sparse.diags(inv) @ full @ sparse.diags(inv)).tocsr()
    structural = structural_features(adjacency, degree)
    topology = topology_features(normalized, degree)
    ppi_features = np.column_stack((topology, structural))
    ppi_seconds = perf_counter() - start

    start = perf_counter()
    profiles = build_profile_views(logged, donors, graph.train, device)
    profile_seconds = perf_counter() - start
    hashes = dict(normalized_expression=expression_sha256, compact=array_hash(compact),
                  topology=array_hash(topology), structural=array_hash(structural),
                  ppi=array_hash(ppi_features), profile=[array_hash(values) for values in profiles],
                  genes=array_hash(graph.genes), bulk=array_hash(graph.features), edges=array_hash(graph.edges),
                  labels=array_hash(graph.labels), train=array_hash(graph.train), test=array_hash(graph.test),
                  benchmark=array_hash(graph.benchmark))
    timings = dict(cell_normalization_seconds=normalization_seconds,
                   cell_statistics_seconds=cell_seconds, ppi_features_seconds=ppi_seconds,
                   stage_profiles_seconds=profile_seconds)
    return compact, ppi_features, row, profiles, hashes, timings


def load_single_cell(compact, ppi_features, adjacency, profiles, training, device):
    """由当次运行的数据即时生成本折的 2,031 列 R86 输入。"""
    local = propagation_blocks(standardize(compact, training), adjacency)
    base = standardize(np.column_stack((*local, ppi_features)).astype(np.float32), training)
    embedding = training_pca(profiles, training, device)
    propagated = propagation_blocks(standardize(embedding, training), adjacency)
    pca = standardize(np.column_stack(propagated).astype(np.float32), training)
    values = np.column_stack((base, pca))
    if values.shape != (len(training), SC_INPUT_COLUMNS) or not np.isfinite(values).all():
        raise ValueError("折内 R86 输入异常")
    return values


def standardize(values, training):
    selected = values[training]
    mean = selected.mean(axis=0, keepdims=True)
    std = selected.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1
    return np.clip(np.nan_to_num((values - mean) / std), -10, 10).astype(np.float32)


def propagation_blocks(values, adjacency):
    blocks = [values]
    for _ in range(PPI_PROPAGATION_STEPS):
        values = adjacency @ values
        blocks.append(values)
    return blocks


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def metrics(labels, logits):
    precision, recall, _ = precision_recall_curve(labels, logits)
    calls = logits >= 0
    return dict(AUPR=auc(recall, precision), AUROC=roc_auc_score(labels, logits),
                F1=f1_score(labels, calls, zero_division=0), ACC=accuracy_score(labels, calls))


def save_fold(folder, graph, index, bulk, sc, fused):
    arrays = {"bulk_logit": bulk, "sc_logit": sc, "fused_logit": fused}
    if any(v.shape != graph.labels.shape or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("全图预测分数无效")
    test = graph.test[index]
    rows = []
    for name, logits in [("SCMG", fused), ("SCMG(Bulk)", bulk), ("SCMG(SC)", sc)]:
        rows.append(dict(fold=index + 1, model=name, n=int(test.sum()), positives=int(graph.labels[test].sum()),
                         **metrics(graph.labels[test], logits[test])))
    np.savez_compressed(folder / "scores.npz", gene=graph.genes, node=np.arange(len(fused)),
                        label=np.where(graph.benchmark, graph.labels, -1).astype(np.int8),
                        train=graph.train[index], test=test, unlabeled=~graph.benchmark,
                        probability=expit(fused), prediction=(fused >= 0).astype(np.int8), **arrays)
    pd.DataFrame(rows).to_csv(folder / "metrics.tsv", sep="\t", index=False)
    return rows


def save_summary(output, graph, fold_rows, bulk_folds, sc_folds, fused_folds):
    frame = pd.DataFrame(fold_rows)
    frame.to_csv(output / "fold_metrics.tsv", sep="\t", index=False)
    ids = np.flatnonzero(graph.benchmark)
    fold_ids = graph.test[:, ids].argmax(axis=0)
    oof = pd.DataFrame(dict(node=ids, gene=graph.genes[ids], fold=fold_ids + 1, label=graph.labels[ids].astype(int)))
    summary = []
    for name, field, scores in [("SCMG", "fused_logit", fused_folds), ("SCMG(Bulk)", "bulk_logit", bulk_folds),
                                ("SCMG(SC)", "sc_logit", sc_folds)]:
        oof[field] = np.stack(scores)[fold_ids, ids]
        pooled = metrics(oof.label, oof[field])
        for metric, value in pooled.items():
            folds = frame.loc[frame.model.eq(name), metric]
            summary.append(dict(model=name, metric=metric, mean=folds.mean(), sd=folds.std(ddof=1), pooled_oof=value))
    oof.to_csv(output / "OOF.tsv", sep="\t", index=False)
    result = pd.DataFrame(summary)
    result.to_csv(output / "summary.tsv", sep="\t", index=False)
    return result
