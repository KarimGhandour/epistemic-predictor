"""Lightweight, device-agnostic PyTorch neural predictors for E1 and E2.

Architectures are intentionally minimal and parameter-matched to isolate the scientific
effects of epistemic contextualization and dependence-aware aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from epistemic.evaluation.registry import resolve_device
from epistemic.predictors.classical import EpistemicPredictor
from epistemic.worlds.schemas import ObservableBatch


def _build_event_tensors(
    obs: ObservableBatch,
    source_to_idx: dict[int, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Convert ObservableBatch into standardized numeric tensors (strictly observable-only)."""
    claims_signed = (2.0 * obs.claims.astype(np.float32) - 1.0) * obs.mask.astype(np.float32)
    m = obs.history_total.astype(np.float32)
    k = obs.history_correct.astype(np.float32)
    # Observable Laplace-smoothed empirical accuracy centered to [-1, 1]
    emp_rate_centered = (2.0 * ((k + 1.0) / (m + 2.0)) - 1.0) * obs.mask.astype(np.float32)
    log_m = (np.log1p(m) / np.log1p(50.0)) * obs.mask.astype(np.float32)
    is_unseen_hist = ((m == 0.0) & obs.mask).astype(np.float32)
    k_scaled = (k / 25.0) * obs.mask.astype(np.float32)
    wrong_scaled = ((m - k) / 25.0) * obs.mask.astype(np.float32)
    copy_prob = obs.observed_copy_probs.astype(np.float32) * obs.mask.astype(np.float32)
    prov_known = obs.provenance_known.astype(np.float32) * obs.mask.astype(np.float32)

    # Map source IDs to vocabulary indices (0 reserved for UNK / unseen / masked)
    w_count, max_n = obs.claims.shape
    src_idx = np.zeros((w_count, max_n), dtype=np.int64)
    if source_to_idx:
        for w in range(w_count):
            for i in range(max_n):
                if obs.mask[w, i]:
                    src_idx[w, i] = source_to_idx.get(int(obs.source_ids[w, i]), 0)

    # Remap observed_cluster_ids per world densely into 0..C_w-1 (-1 for masked).
    # Hard anti-leakage guard: reports with provenance_known == False are ALWAYS isolated
    # into distinct singleton clusters so hidden provenance cannot be grouped accidentally.
    dense_cids = np.full((w_count, max_n), -1, dtype=np.int64)
    for w in range(w_count):
        active_pos = np.where(obs.mask[w])[0]
        if active_pos.size == 0:
            continue
        raw_cids = obs.observed_cluster_ids[w, active_pos].copy()
        pk = obs.provenance_known[w, active_pos]
        if not np.all(pk):
            next_cid = int(np.max(raw_cids)) + 1
            for local_i in range(len(raw_cids)):
                if not pk[local_i]:
                    raw_cids[local_i] = next_cid
                    next_cid += 1
        _, inv = np.unique(raw_cids, return_inverse=True)
        dense_cids[w, active_pos] = inv

    hist_feats = np.stack(
        [claims_signed, emp_rate_centered, log_m, is_unseen_hist, k_scaled, wrong_scaled],
        axis=-1,
    ).astype(np.float32)
    prov_feats = np.stack([copy_prob, prov_known], axis=-1).astype(np.float32)

    return {
        "claims_signed": torch.from_numpy(claims_signed.astype(np.float32)).unsqueeze(-1),  # (W, N, 1)
        "hist_feats": torch.from_numpy(hist_feats),  # (W, N, 6)
        "prov_feats": torch.from_numpy(prov_feats),  # (W, N, 2)
        "src_idx": torch.from_numpy(src_idx),  # (W, N)
        "cluster_ids": torch.from_numpy(dense_cids),  # (W, N)
        "mask": torch.from_numpy(obs.mask.astype(np.float32)),  # (W, N)
    }


class _RawEvidenceNet(nn.Module):
    """B1: Permutation-invariant Deep Sets seeing ONLY raw claims."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, claims_signed: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([claims_signed, mask.unsqueeze(-1)], dim=-1)
        h = self.phi(x) * mask.unsqueeze(-1)
        pooled = h.sum(dim=1)
        count = torch.log1p(mask.sum(dim=1, keepdim=True))
        return self.rho(torch.cat([pooled, count], dim=-1)).squeeze(-1)


class _SourceConditionedNet(nn.Module):
    """B2: Deep Sets seeing raw claims and learned source_id embeddings (NO history)."""

    def __init__(self, vocab_size: int, emb_dim: int = 16, hidden_dim: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.phi = nn.Sequential(
            nn.Linear(1 + emb_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, claims_signed: torch.Tensor, src_idx: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        e = self.emb(src_idx)
        x = torch.cat([claims_signed, e], dim=-1)
        h = self.phi(x) * mask.unsqueeze(-1)
        pooled = h.sum(dim=1)
        return self.rho(pooled).squeeze(-1)


class _ContextualizedDeepSetsNet(nn.Module):
    """M1: Epistemically contextualized Deep Sets over (claim, history, optional source_id)."""

    def __init__(
        self,
        vocab_size: int,
        use_source_id: bool = True,
        emb_dim: int = 8,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.use_source_id = use_source_id
        in_dim = 6
        if use_source_id:
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            in_dim += emb_dim
        else:
            self.emb = None
        self.phi = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, hist_feats: torch.Tensor, src_idx: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if self.use_source_id and self.emb is not None:
            x = torch.cat([hist_feats, self.emb(src_idx)], dim=-1)
        else:
            x = hist_feats
        h = self.phi(x) * mask.unsqueeze(-1)
        pooled = h.sum(dim=1)
        return self.rho(pooled).squeeze(-1)


class _FlatConcatContextualizedNet(nn.Module):
    """Information-matched representation ablation: flat fixed-slot MLP with identical inputs."""

    def __init__(
        self,
        max_reports: int,
        vocab_size: int,
        use_source_id: bool = True,
        emb_dim: int = 8,
        hidden_dim: int = 48,
    ) -> None:
        super().__init__()
        self.max_reports = max_reports
        self.use_source_id = use_source_id
        per_slot = 7  # 6 hist_feats + 1 mask
        if use_source_id:
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            per_slot += emb_dim
        else:
            self.emb = None
        self.net = nn.Sequential(
            nn.Linear(max_reports * per_slot, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, hist_feats: torch.Tensor, src_idx: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        # Handle evaluation batches whose N differs from training max_reports via pad/truncate
        bsz, n_rep, _ = hist_feats.shape
        parts = [hist_feats, mask.unsqueeze(-1)]
        if self.use_source_id and self.emb is not None:
            parts.append(self.emb(src_idx) * mask.unsqueeze(-1))
        x = torch.cat(parts, dim=-1)
        if n_rep < self.max_reports:
            pad = torch.zeros(bsz, self.max_reports - n_rep, x.shape[-1], device=x.device, dtype=x.dtype)
            x = torch.cat([x, pad], dim=1)
        elif n_rep > self.max_reports:
            x = x[:, : self.max_reports, :]
        return self.net(x.reshape(bsz, -1)).squeeze(-1)


class _ClusterAwareHierarchicalNet(nn.Module):
    """M2: Two-stage hierarchical provenance-aware set predictor for dependent evidence.

    Stage 1 aggregates reports within each observed provenance cluster using permutation-
    invariant mean and spread pooling (avoiding linear double-counting of exact copies),
    weighted with observable copy-fidelity features. Stage 2 sums independent cluster
    representations across the world (matching additive log-odds across independent clusters).
    """

    def __init__(
        self,
        vocab_size: int,
        use_source_id: bool = False,
        include_raw_cluster_size: bool = False,
        emb_dim: int = 8,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.use_source_id = use_source_id
        self.include_raw_cluster_size = include_raw_cluster_size
        in_dim = 8  # 6 hist_feats + 2 prov_feats (copy_prob, prov_known)
        if use_source_id:
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            in_dim += emb_dim
        else:
            self.emb = None

        self.report_enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # Cluster summary receives: [mean_h (H), spread_h (H), mean_copy_prob (1), noisy_eff_k (1)]
        # Optionally raw log1p(cluster_size) for ablation comparing generalization at OOD k=16.
        cluster_in = 2 * hidden_dim + 2 + (1 if include_raw_cluster_size else 0)
        self.cluster_enc = nn.Sequential(
            nn.Linear(cluster_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.world_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        hist_feats: torch.Tensor,
        prov_feats: torch.Tensor,
        src_idx: torch.Tensor,
        cluster_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        parts = [hist_feats, prov_feats]
        if self.use_source_id and self.emb is not None:
            parts.append(self.emb(src_idx))
        x = torch.cat(parts, dim=-1)
        h = self.report_enc(x) * mask.unsqueeze(-1)  # (B, N, H)

        bsz, max_n, hdim = h.shape
        max_c = int(cluster_ids.max().item()) + 1 if cluster_ids.numel() > 0 else 1
        max_c = max(max_c, 1)

        # Build (B, C, N) binary cluster membership matrix for fully vectorized GPU/CPU pooling
        c_range = torch.arange(max_c, device=h.device).view(1, max_c, 1)
        member = (cluster_ids.unsqueeze(1) == c_range) & (mask.unsqueeze(1) > 0.5)  # (B, C, N)
        member_f = member.float()
        counts = member_f.sum(dim=-1, keepdim=True)  # (B, C, 1)
        active_c = (counts > 0.5).float()  # (B, C, 1)
        safe_counts = counts.clamp(min=1.0)

        # Within-cluster mean representation
        cluster_mean = torch.bmm(member_f, h) / safe_counts  # (B, C, H)

        # Within-cluster RMS spread (0 for exact copies, >0 when noisy copies disagree!)
        # E[(h - mean)^2] = E[h^2] - mean^2
        cluster_sq_mean = torch.bmm(member_f, h * h) / safe_counts
        cluster_std = torch.sqrt((cluster_sq_mean - cluster_mean * cluster_mean).clamp(min=0.0) + 1e-8) * active_c

        copy_probs = prov_feats[..., 0:1]  # (B, N, 1)
        mean_copy_prob = torch.bmm(member_f, copy_probs) / safe_counts  # (B, C, 1)

        # Effective redundancy signal: identically 0 when copy_prob == 1.0 (exact copy), positive for noisy copies
        noisy_eff_k = torch.log1p((counts - 1.0).clamp(min=0.0)) * (1.0 - mean_copy_prob)

        c_parts = [cluster_mean, cluster_std, mean_copy_prob, noisy_eff_k]
        if self.include_raw_cluster_size:
            c_parts.append(torch.log1p(counts))
        c_in = torch.cat(c_parts, dim=-1)  # (B, C, cluster_in)
        c_repr = self.cluster_enc(c_in) * active_c  # (B, C, H)

        # Stage 2: additive sum over independent clusters
        world_repr = c_repr.sum(dim=1)  # (B, H)
        return self.world_head(world_repr).squeeze(-1)


class _HistoryGatedSourceNet(nn.Module):
    """M1_id_history_gated: Reliability-history-gated balance between source ID and track record.

    Computes a transferable history-only report representation h_hist and a source-ID-augmented
    representation h_id. A learned gate g_i = sigmoid(gate_net(hist_meta)) * I[src_idx > 0]
    strictly zeroes the source-ID branch whenever a source is unseen (src_idx == 0), while
    allowing smooth blending on seen sources depending on track-record length m_i.
    """

    def __init__(self, vocab_size: int, emb_dim: int = 8, hidden_dim: int = 48) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.phi_hist = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.phi_id = nn.Sequential(
            nn.Linear(6 + emb_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # Gate depends on track-record sufficiency (log_m, is_unseen_hist) and ID-known indicator
        self.gate_net = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, hist_feats: torch.Tensor, src_idx: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        h_hist = self.phi_hist(hist_feats)
        e = self.emb(src_idx)
        h_id = self.phi_id(torch.cat([hist_feats, e], dim=-1))
        id_known = (src_idx > 0).float().unsqueeze(-1)
        # hist_feats[..., 2:4] = [log_m, is_unseen_hist]
        gate_in = torch.cat([hist_feats[..., 2:4], id_known], dim=-1)
        gate = torch.sigmoid(self.gate_net(gate_in)) * id_known
        h = ((1.0 - gate) * h_hist + gate * h_id) * mask.unsqueeze(-1)
        return self.rho(h.sum(dim=1)).squeeze(-1)


class _SetAttentionNet(nn.Module):
    """M3_set_attention: Permutation-invariant Set Transformer baseline for partial/hidden provenance.

    Uses zero positional encodings and multi-head self-attention over strictly observable
    report features (claims, track records, observed copy fidelity, provenance_known mask),
    plus an optional observable same-cluster pairwise indicator ONLY where both reports
    have provenance_known == True. Parameter-matched (~20k params) to M2_cluster_aware.
    """

    def __init__(self, hidden_dim: int = 48, n_heads: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.n_heads = n_heads
        self.pair_bias = nn.Parameter(torch.zeros(n_heads))
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=n_heads, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.world_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        hist_feats: torch.Tensor,
        prov_feats: torch.Tensor,
        cluster_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([hist_feats, prov_feats], dim=-1)  # (B, N, 8)
        h = self.in_proj(x) * mask.unsqueeze(-1)  # (B, N, H)
        bsz, n_rep, _ = h.shape

        # Observable same-cluster mask ONLY when BOTH reports have provenance_known == 1
        pk = prov_feats[..., 1] > 0.5  # (B, N)
        same_obs_cluster = (
            (cluster_ids.unsqueeze(2) == cluster_ids.unsqueeze(1))
            & pk.unsqueeze(2)
            & pk.unsqueeze(1)
            & (mask.unsqueeze(2) > 0.5)
            & (mask.unsqueeze(1) > 0.5)
        ).float()  # (B, N, N)

        # Build additive attention bias (B * n_heads, N, N) with -inf on padded keys
        bias = same_obs_cluster.unsqueeze(1) * self.pair_bias.view(1, self.n_heads, 1, 1)
        pad_key = (mask < 0.5).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
        # Avoid all-masked rows producing NaN in softmax by unmasking diagonal for padded queries
        eye = torch.eye(n_rep, device=h.device, dtype=torch.bool).unsqueeze(0).unsqueeze(1)
        attn_mask = bias.masked_fill(pad_key & ~eye, -1e9).reshape(bsz * self.n_heads, n_rep, n_rep)

        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        h = self.norm1(h + attn_out) * mask.unsqueeze(-1)
        h = self.norm2(h + self.ffn(h)) * mask.unsqueeze(-1)

        counts = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        sum_pool = h.sum(dim=1)
        mean_pool = sum_pool / counts
        return self.world_head(torch.cat([sum_pool, mean_pool], dim=-1)).squeeze(-1)


@dataclass
class NeuralTrainConfig:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = "auto"
    hidden_dim: int = 64
    source_id_dropout: float = 0.0
    randomize_source_ids: bool = False
    unknown_source_fallback: str = "zero"


class TorchEpistemicPredictor(EpistemicPredictor):
    """Unified training/inference wrapper for all EPISTEMIC PyTorch architectures."""

    def __init__(
        self,
        arch: str,
        train_config: NeuralTrainConfig | None = None,
        name: str | None = None,
    ) -> None:
        self.arch = arch
        self.cfg = train_config or NeuralTrainConfig()
        if self.cfg.unknown_source_fallback not in ("zero", "mean_embedding", "marginalize_seen_embeddings"):
            raise ValueError(f"Unsupported unknown_source_fallback: {self.cfg.unknown_source_fallback}")
        self.name = name or arch
        self._disable_source_id = bool(
            float(self.cfg.source_id_dropout) >= 1.0
            or arch
            in (
                "B1_raw_neural",
                "M1_history_only",
                "M2_cluster_aware",
                "M2_cluster_rawsize",
                "M2_mixed_provenance",
                "M3_set_attention",
            )
        )
        if float(self.cfg.source_id_dropout) >= 1.0 and arch in (
            "M1_id_dropout",
            "M1_deepsets",
            "M1_flat_concat",
            "M1_id_history_gated",
        ):
            self.information_regime = "claims_and_history_identity_disabled"
        else:
            self.information_regime = _REGIME_BY_ARCH[arch]
        self.device = resolve_device(self.cfg.device)
        self.source_to_idx: dict[int, int] = {}
        self.model: nn.Module | None = None

    @property
    def contains_neural_component(self) -> bool:
        return True

    def _build_model(self, vocab_size: int, max_reports: int) -> nn.Module:
        hd = self.cfg.hidden_dim
        if self.arch == "B1_raw_neural":
            return _RawEvidenceNet(hidden_dim=hd)
        if self.arch == "B2_source_id_neural":
            return _SourceConditionedNet(vocab_size=vocab_size, emb_dim=16, hidden_dim=hd)
        if self.arch in ("M1_deepsets", "M1_id_dropout", "M1_randomized_source_identity"):
            return _ContextualizedDeepSetsNet(
                vocab_size=vocab_size,
                use_source_id=not self._disable_source_id,
                emb_dim=0 if self._disable_source_id else 8,
                hidden_dim=hd,
            )
        if self.arch == "M1_id_history_gated":
            return _HistoryGatedSourceNet(
                vocab_size=vocab_size, emb_dim=8, hidden_dim=max(32, int(hd * 0.75))
            )
        if self.arch == "M1_history_only":
            return _ContextualizedDeepSetsNet(
                vocab_size=vocab_size, use_source_id=False, emb_dim=0, hidden_dim=hd
            )
        if self.arch == "M1_flat_concat":
            # Match parameter count closely to M1_deepsets (~9k-10k params)
            return _FlatConcatContextualizedNet(
                max_reports=max_reports,
                vocab_size=vocab_size,
                use_source_id=not self._disable_source_id,
                emb_dim=0 if self._disable_source_id else 8,
                hidden_dim=max(32, int(hd * 0.75)),
            )
        if self.arch in ("M2_cluster_aware", "M2_mixed_provenance"):
            return _ClusterAwareHierarchicalNet(
                vocab_size=vocab_size,
                use_source_id=False,
                include_raw_cluster_size=False,
                hidden_dim=hd,
            )
        if self.arch == "M2_cluster_rawsize":
            return _ClusterAwareHierarchicalNet(
                vocab_size=vocab_size,
                use_source_id=False,
                include_raw_cluster_size=True,
                hidden_dim=hd,
            )
        if self.arch == "M3_set_attention":
            # Match parameter count closely to M2_cluster_aware (~21k params)
            return _SetAttentionNet(hidden_dim=48, n_heads=4)
        raise ValueError(f"Unknown neural architecture: {self.arch}")

    def _forward_batch(
        self,
        claims_signed: torch.Tensor,
        hist_feats: torch.Tensor,
        prov_feats: torch.Tensor,
        src_idx: torch.Tensor,
        cluster_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        assert self.model is not None
        if self._disable_source_id:
            src_idx = torch.zeros_like(src_idx)
        if self.arch == "B1_raw_neural":
            return self.model(claims_signed, mask)
        if self.arch == "B2_source_id_neural":
            return self.model(claims_signed, src_idx, mask)
        if self.arch in (
            "M1_deepsets",
            "M1_id_dropout",
            "M1_id_history_gated",
            "M1_randomized_source_identity",
            "M1_history_only",
            "M1_flat_concat",
        ):
            return self.model(hist_feats, src_idx, mask)
        if self.arch in ("M2_cluster_aware", "M2_cluster_rawsize", "M2_mixed_provenance"):
            return self.model(hist_feats, prov_feats, src_idx, cluster_ids, mask)
        if self.arch == "M3_set_attention":
            return self.model(hist_feats, prov_feats, cluster_ids, mask)
        raise ValueError(f"Unknown arch: {self.arch}")

    def fit(self, train_obs: ObservableBatch, train_y: np.ndarray | None = None) -> TorchEpistemicPredictor:
        if train_y is None:
            raise ValueError(f"{self.name} requires binary training outcomes train_y.")

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        if self._disable_source_id:
            # Enforce identical train/eval information-access contract when identity is disabled:
            # no source vocabulary is populated and no untrained embedding rows exist.
            self.source_to_idx = {}
            vocab_size = 1
        else:
            active_sids = train_obs.source_ids[train_obs.mask]
            unique_sids = np.unique(active_sids[active_sids >= 0])
            # Reserve 0 for UNK / unseen sources
            self.source_to_idx = {int(s): idx + 1 for idx, s in enumerate(unique_sids)}
            vocab_size = len(unique_sids) + 1

        self.model = self._build_model(vocab_size=vocab_size, max_reports=train_obs.max_reports).to(
            self.device
        )
        tensors = _build_event_tensors(train_obs, self.source_to_idx)
        c_all = tensors["claims_signed"].to(self.device)
        h_all = tensors["hist_feats"].to(self.device)
        p_all = tensors["prov_feats"].to(self.device)
        s_all = tensors["src_idx"].to(self.device)
        cl_all = tensors["cluster_ids"].to(self.device)
        m_all = tensors["mask"].to(self.device)
        y_all = torch.from_numpy(train_y.astype(np.float32)).to(self.device)

        n_train = int(y_all.shape[0])
        bs = int(self.cfg.batch_size)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.cfg.seed)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.cfg.epochs))
        criterion = nn.BCEWithLogitsLoss()

        drop_p = float(self.cfg.source_id_dropout)
        rand_ids = bool(self.cfg.randomize_source_ids or self.arch == "M1_randomized_source_identity")
        drop_gen = torch.Generator(device=self.device)
        drop_gen.manual_seed(self.cfg.seed + 7919)

        self.model.train()
        for _ in range(self.cfg.epochs):
            perm = torch.randperm(n_train, generator=gen).to(self.device)
            for start in range(0, n_train, bs):
                idx = perm[start : start + bs]
                c_s = c_all[idx]
                h_f = h_all[idx]
                p_f = p_all[idx]
                s_i = s_all[idx]
                cl_i = cl_all[idx]
                m_f = m_all[idx]
                yb = y_all[idx]

                if self._disable_source_id:
                    s_i = torch.zeros_like(s_i)
                elif rand_ids and vocab_size > 1:
                    # Randomly remap active source IDs to uniform seen indices, destroying ID shortcut
                    rand_idx = torch.randint(
                        1, vocab_size, size=s_i.shape, generator=drop_gen, device=self.device
                    )
                    s_i = torch.where(m_f > 0.5, rand_idx, torch.zeros_like(s_i))
                elif drop_p > 0.0:
                    keep = torch.rand(s_i.shape, generator=drop_gen, device=self.device) >= drop_p
                    s_i = torch.where(keep, s_i, torch.zeros_like(s_i))

                optimizer.zero_grad(set_to_none=True)
                logits = self._forward_batch(c_s, h_f, p_f, s_i, cl_i, m_f)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()
        return self

    @torch.no_grad()
    def predict_proba(
        self,
        obs: ObservableBatch,
        *,
        unknown_source_fallback: str | None = None,
    ) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model must be fit before calling predict_proba.")
        fallback = self.cfg.unknown_source_fallback if unknown_source_fallback is None else unknown_source_fallback
        if fallback not in ("zero", "mean_embedding", "marginalize_seen_embeddings"):
            raise ValueError(f"Unsupported unknown_source_fallback: {fallback}")

        self.model.eval()
        tensors = _build_event_tensors(obs, {} if self._disable_source_id else self.source_to_idx)
        probs_list: list[np.ndarray] = []
        n = obs.n_worlds
        bs = max(256, self.cfg.batch_size)
        emb = getattr(self.model, "emb", None)
        has_seen_emb = (not self._disable_source_id) and (emb is not None) and (emb.weight.shape[0] > 1)

        orig_row0: torch.Tensor | None = None
        if fallback == "mean_embedding" and has_seen_emb:
            assert emb is not None
            orig_row0 = emb.weight.data[0].clone()
            emb.weight.data[0] = emb.weight.data[1:].mean(dim=0)

        try:
            for start in range(0, n, bs):
                end = min(n, start + bs)
                c_s = tensors["claims_signed"][start:end].to(self.device)
                h_f = tensors["hist_feats"][start:end].to(self.device)
                p_f = tensors["prov_feats"][start:end].to(self.device)
                s_i = tensors["src_idx"][start:end].to(self.device)
                cl_i = tensors["cluster_ids"][start:end].to(self.device)
                m_f = tensors["mask"][start:end].to(self.device)

                if fallback == "marginalize_seen_embeddings" and has_seen_emb and self.arch in (
                    "M1_deepsets",
                    "M1_id_dropout",
                    "M1_randomized_source_identity",
                    "B2_source_id_neural",
                ):
                    assert emb is not None
                    e_all = emb.weight[1:]  # (V - 1, E)
                    n_seen = e_all.shape[0]
                    base_in = c_s if self.arch == "B2_source_id_neural" else h_f
                    bsz, n_rep, _ = base_in.shape
                    h_seen = self.model.phi(torch.cat([base_in, emb(s_i)], dim=-1))
                    in_exp = base_in.unsqueeze(2).expand(bsz, n_rep, n_seen, -1)
                    e_exp = e_all.view(1, 1, n_seen, -1).expand(bsz, n_rep, n_seen, -1)
                    h_marg = self.model.phi(torch.cat([in_exp, e_exp], dim=-1)).mean(dim=2)
                    h_rep = torch.where((s_i == 0).unsqueeze(-1), h_marg, h_seen) * m_f.unsqueeze(-1)
                    logits = self.model.rho(h_rep.sum(dim=1)).squeeze(-1)
                else:
                    logits = self._forward_batch(c_s, h_f, p_f, s_i, cl_i, m_f)

                probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
                probs_list.append(probs)
        finally:
            if orig_row0 is not None and emb is not None:
                emb.weight.data[0] = orig_row0
        return np.concatenate(probs_list, axis=0)

    def count_parameters(self) -> int:
        if self.model is None:
            return 0
        return int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))


class EnsembleEpistemicPredictor(EpistemicPredictor):
    """Deep ensemble of K independently seeded TorchEpistemicPredictors (Phase P4.4).

    Note: Ensemble mean and member standard deviation provide an empirical calibration
    and disagreement heuristic, NOT a guaranteed epistemic uncertainty bound.
    """

    def __init__(
        self,
        arch: str,
        seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
        base_config: NeuralTrainConfig | None = None,
        name: str | None = None,
    ) -> None:
        self.arch = arch
        self.seeds = seeds
        self.base_config = base_config or NeuralTrainConfig()
        self.name = name or f"{arch}_ensemble{len(seeds)}"
        self.information_regime = f"{_REGIME_BY_ARCH[arch]}_ensemble"
        self.members: list[TorchEpistemicPredictor] = []

    @property
    def contains_neural_component(self) -> bool:
        return True

    def fit(
        self, train_obs: ObservableBatch, train_y: np.ndarray | None = None
    ) -> EnsembleEpistemicPredictor:
        self.members = []
        for s in self.seeds:
            cfg = NeuralTrainConfig(
                epochs=self.base_config.epochs,
                batch_size=self.base_config.batch_size,
                lr=self.base_config.lr,
                weight_decay=self.base_config.weight_decay,
                seed=s,
                device=self.base_config.device,
                hidden_dim=self.base_config.hidden_dim,
                source_id_dropout=self.base_config.source_id_dropout,
                randomize_source_ids=self.base_config.randomize_source_ids,
            )
            m = TorchEpistemicPredictor(arch=self.arch, train_config=cfg)
            m.fit(train_obs, train_y)
            self.members.append(m)
        return self

    def predict_with_member_std(self, obs: ObservableBatch) -> tuple[np.ndarray, np.ndarray]:
        preds = np.stack([m.predict_proba(obs) for m in self.members], axis=0)
        return np.mean(preds, axis=0), np.std(preds, axis=0, ddof=1 if len(self.members) > 1 else 0)

    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        mean_p, _ = self.predict_with_member_std(obs)
        return mean_p

    def count_parameters(self) -> int:
        return int(sum(m.count_parameters() for m in self.members))


_REGIME_BY_ARCH: dict[str, str] = {
    "B1_raw_neural": "raw_claims_only",
    "B2_source_id_neural": "claims_and_source_id",
    "M1_deepsets": "claims_source_id_and_history_deepsets",
    "M1_id_dropout": "claims_source_id_and_history_id_dropout",
    "M1_id_history_gated": "claims_source_id_and_history_gated",
    "M1_randomized_source_identity": "claims_randomized_source_id_and_history",
    "M1_history_only": "claims_and_history_no_source_id",
    "M1_flat_concat": "claims_source_id_and_history_flat_mlp",
    "M2_cluster_aware": "claims_history_and_observed_provenance_hierarchical",
    "M2_cluster_rawsize": "claims_history_and_observed_provenance_rawsize_ablation",
    "M2_mixed_provenance": "claims_history_and_mixed_provenance_hierarchical",
    "M3_set_attention": "claims_history_and_partial_provenance_set_attention",
}

