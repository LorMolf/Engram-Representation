"""
Unit tests verifying verbatim `third_party/hnet` (`goombalab/hnet`) execution, exact EMA math,
anisotropic ratio-loss convergence, and frozen-backbone unsupervised LM training (`train_hnet_engram`).
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from evaluation.train_hnet_blt import OfficialHNetBLTEngram
from evaluation.train_hnet_engram import (
    OfficialHNetQwenEngram,
    restore_engram_projections,
    snapshot_engram_projections,
    train_official_hnet_lm,
)
from memory.official_hnet import (
    ChunkLayer,
    DeChunkLayer,
    RoutingModule,
    STE,
    dechunk_with_official_hnet,
    load_balancing_loss,
    make_official_dechunk_layer,
    official_load_balancing_loss,
    ste_func,
)


class _ToyRMSNorm(nn.Module):
    """
    Minimal RMSNorm matching Qwen4 Layer-2 PLE norms.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight


class _ToyPLEEmbedding(nn.Module):
    """
    Minimal Engram lookup table matching Qwen4's frozen `ple_embedding` attribute name.
    """

    def __init__(self, vocab: int, embed_dim: int) -> None:
        super().__init__()
        self.table = nn.Embedding(vocab, embed_dim)

    def forward(self, input_ids: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        return self.table(input_ids)


class _ToyPLE(nn.Module):
    """
    Minimal Qwen4 Layer-2 PLE block with frozen lookup table and GPU-resident projections.
    """

    def __init__(self, vocab: int = 64, hidden_size: int = 16, ple_embed_dim: int = 16, hc_count: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        total = hc_count * hidden_size
        self.ple_embedding = _ToyPLEEmbedding(vocab, ple_embed_dim)
        self.key_proj = nn.Linear(ple_embed_dim, total, bias=False)
        self.value_proj = nn.Linear(ple_embed_dim, hidden_size, bias=False)
        self.norm_key = _ToyRMSNorm(total)
        self.norm_query = _ToyRMSNorm(total)
        self.norm_conv = _ToyRMSNorm(total)
        self.conv1d = nn.Conv1d(total, total, kernel_size=4, padding=3, groups=total)

    def _short_conv(self, x: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        return self.conv1d(x.transpose(1, 2))[:, :, : x.shape[1]].transpose(1, 2)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache=None, conv_mask=None, **kwargs) -> torch.Tensor:
        embs = self.ple_embedding(input_ids, cache)
        gv = self.value_proj(embs).unsqueeze(-2).expand(-1, -1, self.hc_count, -1).flatten(-2)
        return gv + self._short_conv(self.norm_conv(gv))


class _ToyCausalEngramLM(nn.Module):
    """
    Minimal 3-layer causal LM with Layer-2 PLE and non-reentrant gradient checkpointing.
    """

    def __init__(self, vocab: int = 64, hidden_size: int = 16, hc_count: int = 4) -> None:
        super().__init__()
        total = hc_count * hidden_size
        self.embed_tokens = nn.Embedding(vocab, total)
        self.ple = _ToyPLE(vocab=vocab, hidden_size=hidden_size, ple_embed_dim=hidden_size, hc_count=hc_count)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(total, total), nn.SiLU(), nn.Linear(total, total)) for _ in range(2)])
        self.lm_head = nn.Linear(total, vocab, bias=False)
        self.use_ckpt = False

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict | None = None) -> None:
        del gradient_checkpointing_kwargs
        self.use_ckpt = True

    def gradient_checkpointing_disable(self) -> None:
        self.use_ckpt = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
        del use_cache
        h = self.embed_tokens(input_ids)
        h = h + self.ple(h, input_ids, None, conv_mask=attention_mask)
        for blk in self.blocks:
            delta = ckpt.checkpoint(blk, h, use_reentrant=False) if self.use_ckpt else blk(h)
            h = h + 0.1 * delta
        return SimpleNamespace(logits=self.lm_head(h))


class _ByteToyTokenizer:
    """
    Deterministic right-padded tokenizer turning English sentences into `[1..63]` IDs.
    """

    padding_side = "right"

    def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 32) -> dict[str, torch.Tensor]:
        del return_tensors, padding, truncation
        seqs = [[1 + (b % 63) for b in t.encode("utf-8")[:max_length]] for t in texts]
        max_len = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), max_len), dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for row, seq in enumerate(seqs):
            ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[row, : len(seq)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def test_official_hnet_imports_are_verbatim_upstream() -> None:
    """
    Verify all dynamic chunking classes and losses come verbatim from `third_party/hnet`.
    """
    assert RoutingModule.__module__ == "hnet.modules.dc"
    assert ChunkLayer.__module__ == "hnet.modules.dc"
    assert DeChunkLayer.__module__ == "hnet.modules.dc"
    assert STE.__module__ == "hnet.models.hnet"
    assert load_balancing_loss.__module__ == "hnet.utils.train"


def test_official_dechunk_matches_exact_ema_and_differentiates() -> None:
    """
    Verify verbatim `DeChunkLayer` matches `z_j = p_j * x_j + (1 - p_j) * z_{j-1}` and passes grads to `p`.
    """
    torch.manual_seed(0)
    bsz, seq_len, d_model = 2, 10, 16
    values = torch.randn(bsz, seq_len, d_model, requires_grad=True)
    p_raw = torch.rand(bsz, seq_len, requires_grad=True)
    mask = torch.tensor([
        [True, False, False, True, False, True, False, False, True, False],
        [True, False, True, False, False, False, True, False, False, True],
    ])
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)

    dechunker = make_official_dechunk_layer(d_model, dtype=torch.float32)
    out = dechunk_with_official_hnet(values, mask, p_raw, valid_mask=valid, dechunk_layer=dechunker)

    expected = torch.zeros_like(values)
    for b in range(bsz):
        state = torch.zeros(d_model)
        for t in range(seq_len):
            if mask[b, t]:
                pt = p_raw[b, t].clamp(1e-4, 1.0 - 1e-4)
                state = pt * values[b, t] + (1.0 - pt) * state
            expected[b, t] = state

    assert torch.allclose(out, expected, atol=1e-4, rtol=1e-4)
    (out.pow(2).mean()).backward()
    assert values.grad is not None and values.grad.abs().sum() > 0
    assert p_raw.grad is not None and p_raw.grad.abs().sum() > 0


def test_official_hnet_lifts_anisotropic_states_to_target_ratio() -> None:
    """
    Verify identity-initialized `RoutingModule` + `official_load_balancing_loss(N=4)` lifts
    anisotropic hidden states (initial p_t ~ 0.16 < 0.5) up to ~25% boundary lookup rate.
    """
    torch.manual_seed(7)
    d_model = 32
    shared_dir = torch.randn(1, 1, d_model)
    hidden = 2.0 * shared_dir + 0.8 * torch.randn(4, 24, d_model)
    valid = torch.ones((4, 24), dtype=torch.bool)

    router = RoutingModule(d_model=d_model)
    init_rate = float(router(hidden, mask=valid).boundary_mask.float().mean().item())
    assert init_rate < 0.10

    opt = torch.optim.AdamW(router.parameters(), lr=2e-2)
    for _ in range(45):
        bpred = router(hidden, mask=valid)
        loss = official_load_balancing_loss(bpred, valid, compression_ratio=4.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    final_rate = float(router(hidden, mask=valid).boundary_mask.float().mean().item())
    assert 0.15 <= final_rate <= 0.40


def test_unsupervised_lm_training_freezes_backbone_and_trains_official_hnet() -> None:
    """
    Verify end-to-end unsupervised `L_LM + 0.03 * load_balancing_loss` with gradient checkpointing
    modifies zero backbone or LUT weights while updating official `RoutingModule` and lowering loss.
    """
    torch.manual_seed(11)
    model = _ToyCausalEngramLM(vocab=64, hidden_size=16, hc_count=4)
    tokenizer = _ByteToyTokenizer()
    texts = [
        "The European Central Bank updated interest rates across eurozone markets.",
        "Dynamic chunking segments sequences without static subword vocabularies.",
        "Hashed n-gram memory tables offload local pattern recall from transformer layers.",
        "Quantum error correction relies on redundant stabilizer measurements.",
    ]

    backbone_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith("ple.") or name.startswith("ple.ple_embedding.")
    }
    ple_snap = snapshot_engram_projections(model.ple)
    module = OfficialHNetQwenEngram(hidden_size=16, hc_count=4, bits=4)
    router_q_before = module.routing_module.q_proj_layer.weight.detach().clone()

    stats = train_official_hnet_lm(
        model=model,
        tokenizer=tokenizer,
        ple=model.ple,
        module=module,
        train_texts=texts,
        compression_ratio=4.0,
        train_scope="router+engram",
        steps=20,
        batch_size=2,
        lr=1e-2,
        max_length=24,
    )

    for name, before in backbone_before.items():
        after = dict(model.named_parameters())[name]
        assert torch.equal(before, after), f"frozen parameter changed: {name}"
    assert not torch.equal(router_q_before, module.routing_module.q_proj_layer.weight)
    assert stats["lm_loss_final"] < stats["lm_loss_step_0"]

    restore_engram_projections(model.ple, ple_snap)
    for name, before in ple_snap.items():
        after = dict(model.ple.named_parameters())[name]
        assert torch.equal(before, after)

    # Confirm STE identity in forward and direct gradient passthrough in backward.
    x = torch.tensor([0.3, 0.7], requires_grad=True)
    y = ste_func(x)
    assert torch.equal(y, torch.ones_like(x))
    (y * torch.tensor([2.0, -3.0])).sum().backward()
    assert torch.allclose(x.grad, torch.tensor([2.0, -3.0]))


def test_official_hnet_blt_engram_sparse_and_differentiable() -> None:
    """
    Verify byte-level `OfficialHNetBLTEngram` queries frozen hash tables only at chunk boundaries
    and passes non-zero unsupervised gradients into verbatim `RoutingModule`.
    """
    torch.manual_seed(19)
    bsz, seq_len, d_model = 2, 16, 32
    base_emb = torch.randn(bsz, seq_len, d_model)
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    valid[1, 12:] = False

    tables = nn.ModuleList([nn.Embedding(128, d_model) for _ in range(3)])
    tables.requires_grad_(False)
    hash_ids = [torch.randint(0, 128, (bsz, seq_len)) for _ in range(3)]

    mod = OfficialHNetBLTEngram(d_model=d_model, bits=4)
    out, bpred = mod.combine_hash_tables(base_emb, tables, hash_ids, valid)
    assert out.shape == (bsz, seq_len, d_model)
    assert bpred.boundary_mask[:, 0].all()

    loss = out[valid].pow(2).mean() + 0.5 * official_load_balancing_loss(bpred, valid, compression_ratio=4.0)
    loss.backward()
    assert mod.routing_module.q_proj_layer.weight.grad is not None
    assert mod.routing_module.q_proj_layer.weight.grad.abs().sum() > 0
    assert all(tbl.weight.grad is None for tbl in tables)

    stride_mod = OfficialHNetBLTEngram(d_model=d_model, bits=4, fixed_stride=4)
    out_s, bpred_s = stride_mod.combine_hash_tables(base_emb, tables, hash_ids, valid)
    assert out_s.shape == (bsz, seq_len, d_model)
    assert abs(float(bpred_s.boundary_mask[valid].float().mean().item()) - 0.25) < 0.05
