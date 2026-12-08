"""Lightweight, device-agnostic PyTorch neural predictors for E1 and E2.

Architectures are intentionally minimal and parameter-matched to isolate the scientific
effects of epistemic contextualization and dependence-aware aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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

    # Remap observed_cluster_ids per world densely into 0..C_w-1 (-1 for masked)
    dense_cids = np.full((w_count, max_n), -1, dtype=np.int64)
    for w in range(w_count):
        active_pos = np.where(obs.mask[w])[0]
        if active_pos.size == 0:
            continue
        raw_cids = obs.observed_cluster_ids[w, active_pos]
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


@dataclass
class NeuralTrainConfig:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = "auto"
    hidden_dim: int = 64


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
        self.name = name or arch
        self.information_regime = _REGIME_BY_ARCH[arch]
        self.device = resolve_device(self.cfg.device)
        self.source_to_idx: dict[int, int] = {}
        self.model: nn.Module | None = None

    def _build_model(self, vocab_size: int, max_reports: int) -> nn.Module:
        hd = self.cfg.hidden_dim
        if self.arch == "B1_raw_neural":
            return _RawEvidenceNet(hidden_dim=hd)
        if self.arch == "B2_source_id_neural":
            return _SourceConditionedNet(vocab_size=vocab_size, emb_dim=16, hidden_dim=hd)
        if self.arch == "M1_deepsets":
            return _ContextualizedDeepSetsNet(
                vocab_size=vocab_size, use_source_id=True, emb_dim=8, hidden_dim=hd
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
                use_source_id=True,
                emb_dim=8,
                hidden_dim=max(32, int(hd * 0.75)),
            )
        if self.arch == "M2_cluster_aware":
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
        if self.arch == "B1_raw_neural":
            return self.model(claims_signed, mask)
        if self.arch == "B2_source_id_neural":
            return self.model(claims_signed, src_idx, mask)
        if self.arch in ("M1_deepsets", "M1_history_only", "M1_flat_concat"):
            return self.model(hist_feats, src_idx, mask)
        if self.arch in ("M2_cluster_aware", "M2_cluster_rawsize"):
            return self.model(hist_feats, prov_feats, src_idx, cluster_ids, mask)
        raise ValueError(f"Unknown arch: {self.arch}")

    def fit(self, train_obs: ObservableBatch, train_y: np.ndarray | None = None) -> TorchEpistemicPredictor:
        if train_y is None:
            raise ValueError(f"{self.name} requires binary training outcomes train_y.")

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        active_sids = train_obs.source_ids[train_obs.mask]
        unique_sids = np.unique(active_sids[active_sids >= 0])
        # Reserve 0 for UNK / unseen sources
        self.source_to_idx = {int(s): idx + 1 for idx, s in enumerate(unique_sids)}
        vocab_size = len(unique_sids) + 1

        self.model = self._build_model(vocab_size=vocab_size, max_reports=train_obs.max_reports).to(
            self.device
        )
        tensors = _build_event_tensors(train_obs, self.source_to_idx)
        y_t = torch.from_numpy(train_y.astype(np.float32))

        ds = TensorDataset(
            tensors["claims_signed"],
            tensors["hist_feats"],
            tensors["prov_feats"],
            tensors["src_idx"],
            tensors["cluster_ids"],
            tensors["mask"],
            y_t,
        )
        gen = torch.Generator()
        gen.manual_seed(self.cfg.seed)
        loader = DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=True, generator=gen)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.cfg.epochs))
        criterion = nn.BCEWithLogitsLoss()

        self.model.train()
        for _ in range(self.cfg.epochs):
            for batch in loader:
                c_s, h_f, p_f, s_i, cl_i, m_f, yb = [x.to(self.device) for x in batch]
                optimizer.zero_grad(set_to_none=True)
                logits = self._forward_batch(c_s, h_f, p_f, s_i, cl_i, m_f)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()
        return self

    @torch.no_grad()
    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model must be fit before calling predict_proba.")
        self.model.eval()
        tensors = _build_event_tensors(obs, self.source_to_idx)
        probs_list: list[np.ndarray] = []
        n = obs.n_worlds
        bs = max(256, self.cfg.batch_size)
        for start in range(0, n, bs):
            end = min(n, start + bs)
            logits = self._forward_batch(
                tensors["claims_signed"][start:end].to(self.device),
                tensors["hist_feats"][start:end].to(self.device),
                tensors["prov_feats"][start:end].to(self.device),
                tensors["src_idx"][start:end].to(self.device),
                tensors["cluster_ids"][start:end].to(self.device),
                tensors["mask"][start:end].to(self.device),
            )
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
            probs_list.append(probs)
        return np.concatenate(probs_list, axis=0)

    def count_parameters(self) -> int:
        if self.model is None:
            return 0
        return int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))


_REGIME_BY_ARCH: dict[str, str] = {
    "B1_raw_neural": "raw_claims_only",
    "B2_source_id_neural": "claims_and_source_id",
    "M1_deepsets": "claims_source_id_and_history_deepsets",
    "M1_history_only": "claims_and_history_no_source_id",
    "M1_flat_concat": "claims_source_id_and_history_flat_mlp",
    "M2_cluster_aware": "claims_history_and_observed_provenance_hierarchical",
    "M2_cluster_rawsize": "claims_history_and_observed_provenance_rawsize_ablation",
}
