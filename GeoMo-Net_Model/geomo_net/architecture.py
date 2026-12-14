import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from mamba_ssm import Mamba


def aggregate_to_aha(node_feats, y_aha_node, num_classes=17):
    one_hot = F.one_hot(y_aha_node, num_classes=num_classes).float()
    counts = one_hot.sum(dim=1).clamp(min=1)
    aha_feats = torch.einsum("bni,bnd->bid", one_hot, node_feats) / counts.unsqueeze(-1)
    return aha_feats


class MambaLayer(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.mamba = Mamba(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.mamba(x)
        return self.norm(x + self.dropout(out))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.geo_conv1 = GCNConv(5, 16)
        self.dyn_conv1 = GCNConv(7, 24)
        self.branch_weights = nn.Parameter(torch.ones(2))
        self.conv_drop = nn.Dropout(0.15)
        self.conv2 = GCNConv(40, 64)
        self.proj_in = nn.Linear(64, 128)
        self.mamba_layers = nn.Sequential(
            MambaLayer(d_model=128), MambaLayer(d_model=128)
        )
        self.fc = nn.Linear(128, 32)

    def forward(self, feat_dyn, feat_stat, edge_index):
        batch_size, num_frames, num_nodes, _ = feat_dyn.shape
        num_graphs = batch_size * num_frames
        num_edges = edge_index.shape[1]

        offsets = (
            torch.arange(num_graphs, device=feat_dyn.device).view(1, -1) * num_nodes
        )
        offsets = offsets.repeat_interleave(num_edges, dim=1)
        batched_edge_index = edge_index.repeat(1, num_graphs) + offsets

        feat_stat_exp = feat_stat.unsqueeze(1).expand(-1, num_frames, -1, -1)

        geo_input = torch.cat([feat_dyn[..., 0:3], feat_stat_exp], dim=-1)
        dyn_input = torch.cat(
            [feat_dyn[..., 6:9], feat_dyn[..., 3:6], feat_dyn[..., 9:10]], dim=-1
        )

        xt_geo = geo_input.view(num_graphs * num_nodes, -1)
        xt_dyn = dyn_input.view(num_graphs * num_nodes, -1)

        weights = F.softmax(self.branch_weights, dim=0)

        h_geo = F.relu(self.geo_conv1(xt_geo, batched_edge_index))
        h_dyn = F.relu(self.dyn_conv1(xt_dyn, batched_edge_index))

        h_fused = torch.cat([h_geo * weights[0], h_dyn * weights[1]], dim=-1)
        h_t = F.relu(self.conv2(h_fused, batched_edge_index))

        h = self.conv_drop(h_t.view(batch_size, num_frames, num_nodes, -1))

        h = h.transpose(1, 2).contiguous().view(batch_size * num_nodes, num_frames, -1)
        h = self.proj_in(h)
        h = self.mamba_layers(h)
        h = self.fc(h)

        h = h.view(batch_size, num_nodes, num_frames, -1).transpose(1, 2).contiguous()
        return h


class AHANodeCrossAttention(nn.Module):
    def __init__(self, d_model=32, n_heads=4, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads

        self.aha_embedding = nn.Embedding(17, d_model)
        nn.init.normal_(self.aha_embedding.weight, mean=0.0, std=0.02)
        # Start with a gentle anatomical signal: sigmoid(-2.1972) = 0.1.
        self.anatomy_logit = nn.Parameter(torch.tensor(-2.1972246))
        # softplus(-1.2587) = 0.25: softly favor a node's own AHA token.
        self.same_region_bias_raw = nn.Parameter(torch.tensor(-1.2586915))

        # Nodes query the AHA tokens.
        self.node_to_aha = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )

        self.norm_node_1 = nn.LayerNorm(d_model)
        self.norm_node_2 = nn.LayerNorm(d_model)

        self.ffn_node = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, node_feats, aha_feats, y_aha_node):
        # Give queries and AHA tokens the same anatomical coordinate system.
        batch_size = node_feats.size(0)
        aha_ids = torch.arange(17, device=node_feats.device)
        aha_pos = self.aha_embedding(aha_ids).unsqueeze(0).expand(batch_size, -1, -1)
        node_pos = self.aha_embedding(y_aha_node)
        anatomy_scale = torch.sigmoid(self.anatomy_logit)

        node_query = node_feats + anatomy_scale * node_pos
        aha_tokens = aha_feats + anatomy_scale * aha_pos

        same_region = F.one_hot(y_aha_node, num_classes=17).to(node_feats.dtype)
        same_region_bias = F.softplus(self.same_region_bias_raw)
        attn_mask = (same_region_bias * same_region).repeat_interleave(
            self.n_heads, dim=0
        )

        node_ctx, attn_weights = self.node_to_aha(
            query=node_query,
            key=aha_tokens,
            value=aha_tokens,
            attn_mask=attn_mask,
            need_weights=True,
            average_attn_weights=True,
        )

        node_feats = self.norm_node_1(node_feats + node_ctx)
        node_feats = self.norm_node_2(node_feats + self.ffn_node(node_feats))

        # AHA tokens are returned without an attention update.
        return node_feats, aha_feats, attn_weights


class AnatomyDualHead(nn.Module):
    def __init__(self, latent_dim=32, n_heads=4, attn_dropout=0.1):
        super().__init__()

        self.aha_ratio_head = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid()
        )

        self.aha_prior_encoder = nn.Sequential(
            nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU()
        )

        self.cross_attn = AHANodeCrossAttention(
            d_model=latent_dim, n_heads=n_heads, dropout=attn_dropout
        )

        self.scar_node_head = nn.Sequential(
            nn.Linear(latent_dim * 2 + 16, 64), nn.ReLU(), nn.Linear(64, 1)
        )

    def forward(self, latents, y_aha_node):
        num_nodes = latents.size(2)

        node_feats = latents.transpose(1, 2).mean(dim=2)

        aha_feats = aggregate_to_aha(node_feats, y_aha_node)
        aha_ratio_preds = self.aha_ratio_head(aha_feats).squeeze(-1)

        # Feed each node its own AHA segment's predicted scar burden.
        node_aha_ratio = torch.gather(aha_ratio_preds, 1, y_aha_node)
        aha_prior = self.aha_prior_encoder(node_aha_ratio.unsqueeze(-1))

        node_feats_refined, _, attn_weights = self.cross_attn(
            node_feats, aha_feats, y_aha_node
        )

        global_feat = node_feats_refined.max(dim=1, keepdim=True)[0].expand(
            -1, num_nodes, -1
        )
        fused = torch.cat([node_feats_refined, global_feat, aha_prior], dim=-1)
        scar_logits = self.scar_node_head(fused).squeeze(-1)

        return scar_logits, aha_ratio_preds, attn_weights


class MeshDualSupervisionModel(nn.Module):
    def __init__(self, edge=None):
        super().__init__()
        self.register_buffer("edge_index", edge, persistent=False)
        self.encoder = Encoder()
        self.dual_head = AnatomyDualHead()

    def forward(self, feat_dyn, feat_stat, y_aha_node, edge_index=None):
        graph = self.edge_index if edge_index is None else edge_index
        if graph is None:
            raise ValueError("Provide the mesh edge_index.")
        params = self.encoder(feat_dyn, feat_stat, graph)
        scar_logits, aha_ratio_preds, attn_weights = self.dual_head(params, y_aha_node)
        return scar_logits, aha_ratio_preds, attn_weights
