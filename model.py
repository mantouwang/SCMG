"""公共尺度图残差多组学分支、单细胞树模型与等权融合。"""

import lightgbm as lgb
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import dropout_edge


class LocalGraphBlock(nn.Module):
    def __init__(self, inputs, outputs, disagreement=False):
        super().__init__()
        self.graph = GCNConv(inputs, outputs, add_self_loops=False)
        self.local = nn.Linear(inputs, outputs)
        self.neighbor_scale = nn.Parameter(torch.zeros(()))
        self.disagreement_gate = None
        if disagreement:
            self.disagreement_gate = nn.Sequential(
                nn.Linear(3 * outputs, 4), nn.GELU(), nn.Linear(4, outputs)
            )
            self.disagreement_alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x, edges):
        graph = self.neighbor_scale.exp() * self.graph(x, edges)
        local = F.relu(self.local(x))
        result = local + graph
        if self.disagreement_gate is not None:
            differences = torch.cat((local, graph, (local - graph).abs()), dim=1)
            gate = self.disagreement_gate(differences).tanh()
            result = result + self.disagreement_alpha.tanh() * gate * graph
        return result


class PairwiseRelation(nn.Module):
    widths = (11, 11, 10)

    def __init__(self, hidden, dropout):
        super().__init__()
        self.difference = nn.Linear(hidden, sum(self.widths))
        self.project = nn.Sequential(nn.Dropout(dropout), nn.Linear(sum(self.widths), hidden), nn.GELU())

    def forward(self, differences):
        weights = self.difference.weight.split(self.widths)
        biases = self.difference.bias.split(self.widths)
        channels = [F.gelu(F.linear(d, w, b)) for d, w, b in zip(differences, weights, biases)]
        return torch.cat(channels, dim=1)


def _ordered_neighbor_rows(receivers, senders, weights, num_nodes):
    order = np.lexsort((senders, receivers))
    offsets = np.r_[0, np.bincount(receivers, minlength=num_nodes).cumsum()]
    return (
        torch.from_numpy(senders[order].astype(np.int64)),
        torch.from_numpy(weights[order].astype(np.float32)),
        torch.from_numpy(offsets.astype(np.int64)),
    )


def _weighted_neighbor_sum(values, indices, weights, offsets):
    messages = values.index_select(0, indices) * weights[:, None]
    return torch.segment_reduce(messages, "sum", offsets=offsets)


class _NeighborAggregation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, incoming, outgoing):
        ctx.save_for_backward(*outgoing)
        return _weighted_neighbor_sum(values, *incoming)

    @staticmethod
    def backward(ctx, grad_output):
        return _weighted_neighbor_sum(grad_output, *ctx.saved_tensors), None, None


class CommonScaleFusion(nn.Module):
    """用原始图的一跳邻居补充融合表示，所有通道共用一个修正尺度。"""

    def __init__(self, edge_index, num_nodes):
        super().__init__()
        if torch.is_tensor(edge_index):
            edge_index = edge_index.detach().cpu().numpy()
        edges = np.asarray(edge_index)
        if edges.ndim != 2 or edges.shape[0] != 2 or not np.issubdtype(edges.dtype, np.integer):
            raise ValueError("边索引应为两行整数，第一行为发送节点，第二行为接收节点")
        if num_nodes < 1 or (edges.size and (edges.min() < 0 or edges.max() >= num_nodes)):
            raise ValueError("边索引与节点数不一致")

        senders, receivers = edges.astype(np.int64, copy=False)
        non_self = senders != receivers
        senders, receivers = senders[non_self], receivers[non_self]
        counts = np.bincount(receivers, minlength=num_nodes)
        weights = 1.0 / np.sqrt(counts[receivers])
        incoming = _ordered_neighbor_rows(receivers, senders, weights, num_nodes)
        outgoing = _ordered_neighbor_rows(senders, receivers, weights, num_nodes)
        names = ("incoming_indices", "incoming_weights", "incoming_offsets",
                 "outgoing_indices", "outgoing_weights", "outgoing_offsets")
        for name, tensor in zip(names, incoming + outgoing):
            self.register_buffer(name, tensor, persistent=False)

        self.amplitude = 0.009
        self.sender = nn.Parameter(torch.zeros(num_nodes, 4))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(6312600)
            self.read = nn.Linear(4, 64, bias=False)

    def forward(self, features, layers):
        if features.shape != (self.sender.shape[0], 448):
            raise ValueError("请按建图时的节点顺序传入全图 448 维表征")
        incoming = (self.incoming_indices, self.incoming_weights, self.incoming_offsets)
        outgoing = (self.outgoing_indices, self.outgoing_weights, self.outgoing_offsets)
        neighborhood = _NeighborAggregation.apply(self.sender, incoming, outgoing)
        correction = self.amplitude * torch.tanh(self.read(neighborhood))
        fused = layers(features)
        common_scale = fused.detach().square().mean(0).add(1e-8).sqrt().mean()
        return fused + common_scale * correction


class GraphClassifier(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.graph1 = GCNConv(100, 200, add_self_loops=False)
        self.graph2 = GCNConv(200, 1, add_self_loops=False)
        self.local1 = nn.Linear(100, 200)
        self.local2 = nn.Linear(200, 1)
        self.graph_scale1 = nn.Parameter(torch.zeros(()))
        self.graph_scale2 = nn.Parameter(torch.zeros(()))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edges):
        graph = self.graph_scale1.exp() * self.graph1(x, edges)
        hidden = self.dropout(F.relu(graph) + F.relu(self.local1(x)))
        return self.graph_scale2.exp() * self.graph2(hidden, edges) + self.local2(hidden)


class RankReadouts(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(100, rank), nn.GELU(), nn.Linear(rank, 1)) for rank in (6, 10)
        )
        self.alphas = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        return sum(a.tanh() * head(x.detach()) for a, head in zip(self.alphas, self.heads))


class SCMGBulk(nn.Module):
    def __init__(self, edge_index, num_nodes):
        super().__init__()
        hidden = 64
        self.input_dropout = nn.Dropout(0.35)
        self.dropout = nn.Dropout(0.55)
        self.public_encoder = LocalGraphBlock(16, hidden)
        self.private_encoders = nn.ModuleList(LocalGraphBlock(16, hidden) for _ in range(3))
        self.public_alpha = nn.Parameter(torch.full((3,), -3.0))
        self.private_adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(16, 4), nn.GELU(), nn.Linear(4, hidden)) for _ in range(3)
        )
        self.private_adapter_alpha = nn.Parameter(torch.zeros(3))
        self.view_identity = nn.Parameter(torch.empty(3, hidden))
        nn.init.normal_(self.view_identity, std=0.02)
        self.directed_pair_encoder = PairwiseRelation(hidden, self.dropout.p)
        # 保留封存训练的随机抽样顺序。
        for shape in [(hidden, hidden)] * 6 + [(16, hidden), (16,), (hidden, 16), (hidden,)]:
            torch.empty(shape).uniform_()
        self.fusion = nn.Sequential(
            nn.Linear(7 * hidden, hidden), nn.GELU(), nn.Dropout(self.dropout.p),
            nn.Linear(hidden, hidden), nn.GELU()
        )
        self.view_heads = nn.ModuleList(nn.Linear(hidden, 1) for _ in range(3))
        self.relation_head = nn.Linear(hidden, 1)
        torch.empty(1, hidden).uniform_()
        torch.empty(1).uniform_()
        self.dispersion_head = nn.Linear(2 * hidden, 1)
        self.raw_view_heads = nn.ModuleList(nn.Linear(16, 1) for _ in range(3))
        self.expert_alphas = nn.Parameter(torch.tensor([-4., -4., -4., -3.]))
        self.extra_expert_alphas = nn.Parameter(torch.tensor([-5., -5., -5., -4.5]))
        self.project = LocalGraphBlock(hidden, 100, disagreement=True)
        self.classifier = GraphClassifier(self.dropout.p)
        self.rank_readouts = RankReadouts()
        self.fusion_routes = CommonScaleFusion(edge_index, num_nodes)

    def forward(self, x, edges):
        edges, _ = dropout_edge(edges, p=0.55, force_undirected=True, training=self.training)
        tokens = []
        for i, block in enumerate(self.input_dropout(x).split(16, dim=1)):
            public = self.public_encoder(block, edges)
            private = self.private_encoders[i](block, edges)
            token = private + self.public_alpha[i].sigmoid() * public
            token = token + self.private_adapter_alpha[i].tanh() * self.private_adapters[i](block)
            tokens.append(token + self.view_identity[i])

        mf, meth, ge = tokens
        differences = (mf - meth, mf - ge, meth - ge)
        channels = self.directed_pair_encoder(differences)
        relation = self.directed_pair_encoder.project(channels)
        features = torch.cat([*tokens, *differences, relation], dim=1)
        z = self.project(self.fusion_routes(features, self.fusion), edges)
        score = self.classifier(self.dropout(z), edges) + self.rank_readouts(z)

        # 两个关系读出在训练时各抽取一次独立的随机掩码。
        experts = [head(token) for head, token in zip(self.view_heads, tokens)]
        experts.append(self.relation_head(self.directed_pair_encoder.project(channels)))
        score = score + sum(a.tanh() * v for a, v in zip(self.expert_alphas, experts))

        raw = self.input_dropout(x).split(16, dim=1)
        extra = [head(block) for head, block in zip(self.raw_view_heads, raw)]
        stack = torch.stack(tokens, dim=1)
        dispersion = torch.cat((stack.std(dim=1, unbiased=False), stack.max(1).values - stack.min(1).values), dim=1)
        extra.append(self.dispersion_head(dispersion))
        return (score + sum(a.tanh() * v for a, v in zip(self.extra_expert_alphas, extra))).flatten()

def single_cell_logits(features, train_ids, labels, recipe):
    pool = lgb.Dataset(features[train_ids], label=labels[train_ids])
    tree = lgb.train(recipe["parameters"], pool, num_boost_round=recipe["iterations"])
    if features.shape[1] != tree.num_feature():
        raise ValueError("单细胞特征列数与树模型不匹配")
    return tree.predict(features, raw_score=True, num_threads=2)


def fuse_logits(bulk, single_cell):
    return 0.5 * np.asarray(bulk, dtype=np.float64) + 0.5 * np.asarray(single_cell, dtype=np.float64)

