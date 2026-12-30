"""
Unit tests verifying verbatim `third_party/hnet` (`goombalab/hnet`) execution, exact EMA math,
anisotropic ratio-loss convergence, and frozen-backbone unsupervised LM training (`train_hnet_engram`).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from evaluation.qwen4_router_ops import load_brm_checkpoint, save_brm_checkpoint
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


def test_pregate_vs_postgate_and_brm_checkpoint_roundtrip(tmp_path: Path) -> None:
    """
    Verify Pre-Gate vs. Post-Gate `DeChunkLayer` widths, gradient flow, and full router+PLE checkpoint round-trip.
    """
    torch.manual_seed(23)
    ple = _ToyPLE(vocab=64, hidden_size=16, ple_embed_dim=16, hc_count=4)
    base_snap = snapshot_engram_projections(ple)

    pre_mod = OfficialHNetQwenEngram(hidden_size=16, hc_count=4, bits=4, dechunk_pos="pre", ple_embed_dim=16)
    post_mod = OfficialHNetQwenEngram(hidden_size=16, hc_count=4, bits=4, dechunk_pos="post", ple_embed_dim=16)
    assert pre_mod.dechunk_layer.d_model == 16
    assert post_mod.dechunk_layer.d_model == 64

    h = torch.randn(2, 12, 64)
    embs = torch.randn(2, 12, 16)
    valid = torch.ones((2, 12), dtype=torch.bool)
    out_pre, _ = pre_mod.forward_from_full_embs(ple, h, embs, valid, conv_mask=valid)
    out_post, _ = post_mod.forward_from_full_embs(ple, h, embs, valid, conv_mask=valid)
    assert out_pre.shape == h.shape and out_post.shape == h.shape
    (out_pre.pow(2).mean() + out_post.pow(2).mean()).backward()
    assert pre_mod.routing_module.q_proj_layer.weight.grad is not None
    assert post_mod.routing_module.q_proj_layer.weight.grad is not None

    with torch.no_grad():
        ple.value_proj.weight.add_(0.5)
    ckpt_path = tmp_path / "brm_n4_int4.pt"
    save_brm_checkpoint(ckpt_path, pre_mod.routing_module, ple, {"name": "brm_n4_int4", "dechunk_pos": "pre"})

    restore_engram_projections(ple, base_snap)
    assert torch.equal(ple.value_proj.weight, base_snap["value_proj.weight"])

    router, ple_proj, meta = load_brm_checkpoint(ckpt_path, hidden_size=16, device=torch.device("cpu"))
    assert router is not None and ple_proj is not None
    assert meta["dechunk_pos"] == "pre"
    assert torch.equal(router.q_proj_layer.weight, pre_mod.routing_module.q_proj_layer.weight)
    restore_engram_projections(ple, ple_proj)
    assert torch.allclose(ple.value_proj.weight, base_snap["value_proj.weight"] + 0.5)


def test_blt_order_pruning_ignores_high_order_tables() -> None:
    """
    Verify `OfficialHNetBLTEngram(max_ngram_order=6)` completely ignores `n=7, 8` byte hash tables.
    """
    torch.manual_seed(29)
    bsz, seq_len, d_model = 2, 14, 16
    base_emb = torch.randn(bsz, seq_len, d_model)
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    sizes = [3, 4, 5, 6, 7, 8]
    tables = nn.ModuleList([nn.Embedding(64, d_model) for _ in sizes])
    hash_ids = [torch.randint(0, 64, (bsz, seq_len)) for _ in sizes]

    mod = OfficialHNetBLTEngram(d_model=d_model, bits=4, fixed_stride=2, max_ngram_order=6, byte_group_sizes=sizes)
    out_clean, _ = mod.combine_hash_tables(base_emb, tables, hash_ids, valid)

    with torch.no_grad():
        tables[4].weight.fill_(1e4)
        tables[5].weight.fill_(-1e4)
    out_after, _ = mod.combine_hash_tables(base_emb, tables, hash_ids, valid)
    assert torch.equal(out_clean, out_after)


def test_hnet_wsd_param_groups_and_dual_rate_controller() -> None:
    """
    Verify H-Net App. C `3x/1x` param groups (`wd=0` on norms/biases), WSD schedule phases,
    primal-dual rate controller freeze during decay, and rate-feasible checkpoint selection.
    """
    from memory.official_hnet import (
        DualRateController,
        RoutingModule,
        build_hnet_param_groups,
        make_wsd_scheduler,
        select_rate_feasible_checkpoint,
    )

    ple = _ToyPLE(vocab=32, hidden_size=16, ple_embed_dim=16, hc_count=4)
    rm = RoutingModule(d_model=16)
    engram_named = [(n, p) for n, p in ple.named_parameters() if not n.startswith("ple_embedding.")]
    groups, params = build_hnet_param_groups(rm, engram_named, base_lr=3e-4, router_lr_mult=3.0, weight_decay=0.01)
    assert len(params) > 0
    router_lrs = {g["lr"] for g in groups if any(p is rm.q_proj_layer.weight for p in g["params"])}
    assert router_lrs == {9e-4}
    norm_wds = {g["weight_decay"] for g in groups if any(p is ple.norm_conv.weight for p in g["params"])}
    assert norm_wds == {0.0}

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    sched = make_wsd_scheduler(opt, total_steps=100, warmup_frac=0.10, decay_frac=0.20, min_lr_ratio=0.10)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[9] and abs(lrs[9] - 9e-4) < 1e-7
    assert abs(lrs[40] - 9e-4) < 1e-7
    assert lrs[-1] < 2e-4

    dual = DualRateController(target_rate=0.25, init_alpha=0.1, total_steps=100, warmup_frac=0.10, decay_frac=0.20)
    assert dual.update(5, 0.90) == 0.1
    a_stable = dual.update(20, 0.60)
    assert a_stable > 0.1
    a_frozen = dual.update(85, 0.95)
    assert a_frozen == dual.update(90, 0.05)

    recs = [
        {"step": 1, "val_loss": 0.10, "val_rate": 0.60},
        {"step": 2, "val_loss": 0.35, "val_rate": 0.26},
        {"step": 3, "val_loss": 0.25, "val_rate": 0.24},
    ]
    assert select_rate_feasible_checkpoint(recs, target_rate=0.25, tol=0.03)["step"] == 3


def test_convergence_triggered_wsd_and_deadband_dual_controller() -> None:
    """
    Verify `ConvergenceWSDScheduler` completes a full cosine decay tail after patience triggers,
    auto-decays before `max_steps`, and `DualRateController` respects its deadband and `freeze()`.
    """
    from memory.official_hnet import ConvergenceWSDScheduler, DualRateController

    param = nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW([{"params": [param], "lr": 1e-3}])
    sched = ConvergenceWSDScheduler(opt, max_steps=1000, warmup_steps=10, decay_steps=20, min_lr_ratio=0.10)

    assert abs(sched.step(0) - 0.1) < 1e-6
    assert abs(sched.step(9) - 1.0) < 1e-6
    assert abs(sched.step(50) - 1.0) < 1e-6
    assert not sched.in_decay(50) and not sched.is_finished(51)

    sched.trigger_decay(60)
    assert sched.decay_start_step == 60
    assert not sched.in_decay(59) and sched.in_decay(60)
    assert abs(sched.step(60) - 1.0) < 1e-6
    assert 0.50 < sched.step(69) < 0.65
    assert not sched.is_finished(79)
    assert sched.step(79) < 0.15
    assert sched.is_finished(80)

    # Deadband holds alpha steady when |ema_rate - target| <= 0.01; freeze() locks alpha permanently.
    dual = DualRateController(target_rate=0.25, init_alpha=0.5, total_steps=1000, warmup_steps=10, deadband=0.01)
    assert dual.update(15, 0.255) == 0.5
    raised = dual.update(16, 0.60)
    assert raised > 0.5
    dual.freeze()
    assert dual.update(17, 0.99) == raised


def test_mechanistic_hnet_routing_metrics() -> None:
    """
    Verify Pre-Gate boundary-vs-carried gate suppression, router->gate AUROC/Spearman,
    subword/PopQA entity enrichment, UTF-8 byte enrichment, and chunk-length stats.
    """
    import numpy as np

    from evaluation.analyze_hnet_routing import (
        compute_boundary_vs_carried_gate,
        compute_chunk_length_stats,
        compute_router_gate_alignment,
        compute_token_class_enrichment,
        compute_utf8_byte_enrichment,
    )

    bm = np.array([[1, 0, 1, 0, 0, 1, 1, 0]], dtype=bool)
    vm = np.ones_like(bm, dtype=bool)
    alpha = np.array([[0.8, 0.05, 0.90, 0.12, 0.08, 0.88, 0.85, 0.15]], dtype=np.float32)
    p = np.array([[1.0, 0.06, 0.92, 0.14, 0.10, 0.90, 0.86, 0.17]], dtype=np.float32)

    sup = compute_boundary_vs_carried_gate(alpha, bm, vm)
    assert sup["boundary_alpha_mean"] > 0.8 and sup["carried_alpha_mean"] < 0.2
    assert sup["carried_to_boundary_ratio"] < 0.25

    align = compute_router_gate_alignment(
        np.tile(p, (4, 1)), np.tile(alpha, (4, 1)), np.tile(vm, (4, 1)), top_frac=0.25,
    )
    assert align["auroc_top25_gate"] > 0.95 and align["spearman_rho"] > 0.7

    cl = compute_chunk_length_stats([bm], [vm])
    assert cl["num_chunks"] == 4 and abs(cl["mean_len"] - 2.0) < 1e-6

    toks = [["The", " novel", " Dune", " is", " by", " Frank", " Herb", "ert"]]
    ent = [np.array([0, 0, 1, 0, 0, 1, 1, 1], dtype=bool)]
    enr = compute_token_class_enrichment(toks, [bm[0]], entity_rows=ent)
    assert enr["popqa_entity"]["enrichment"] > enr["popqa_boilerplate"]["enrichment"]

    # Chinese UTF-8 bytes ("中" = E4 B8 AD) shifted by byte_offset=4.
    zh_bytes = np.array([[4 + 0xE4, 4 + 0xB8, 4 + 0xAD, 4 + 0xE6, 4 + 0x96, 4 + 0x87]])
    zh_mask = np.array([[1, 0, 0, 1, 0, 0]], dtype=bool)
    zh_enr = compute_utf8_byte_enrichment([zh_bytes], [zh_mask], [np.ones_like(zh_mask)], byte_offset=4)
    assert zh_enr["utf8_lead"]["enrichment"] > zh_enr["utf8_continuation"]["enrichment"]


class _SpyNgramEmbedding(nn.Module):
    """
    Spy wrapper around `nn.Embedding` counting exact physical token positions gathered per call.
    """

    def __init__(self, vocab: int, head_dim: int) -> None:
        super().__init__()
        self.inner = nn.Embedding(vocab, head_dim)
        self.weight = self.inner.weight
        self.physical_rows = 0

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        self.physical_rows += int(idx.shape[0]) if idx.ndim == 2 else int(idx.shape[0] * idx.shape[1])
        return self.inner(idx)


class _ToyNgramPLEEmbedding(nn.Module):
    """
    Minimal Qwen4-compatible `ple_embedding` exposing `ngram_embedding`, `context_len`, and `ngram_heads_*`.
    """

    def __init__(self, heads_per_ngram: int = 2, ngram_size: int = 3, head_dim: int = 4) -> None:
        super().__init__()
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.context_len = ngram_size - 1
        self.eos_token_id = 0
        total_heads = (ngram_size - 1) * heads_per_ngram
        self.register_buffer("layer_multipliers", torch.tensor([131, 257, 521], dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes", torch.full((total_heads,), 29, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.arange(total_heads, dtype=torch.long) * 29)
        self.ngram_embedding = _SpyNgramEmbedding(total_heads * 29, head_dim)

    def _shift_right_ignore_eos(self, hist: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return hist
        pad = torch.full((hist.shape[0], shift), self.eos_token_id, dtype=hist.dtype, device=hist.device)
        return torch.cat([pad, hist[:, :-shift]], dim=-1)

    def forward(self, input_ids: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        del cache, kwargs
        from evaluation.qwen4_router_ops import compute_qwen4_ngram_hash_ids  # noqa: PLC0415

        return self.ngram_embedding(compute_qwen4_ngram_hash_ids(self, input_ids)).flatten(-2)


def _make_toy_qwen4_with_spy_ple(vocab: int = 32, hidden_size: int = 16, hc_count: int = 4):
    """
    Construct a minimal Qwen4 wrapper exposing `model.language_model.layers[1].ple` with spy-counted LUT.
    """
    ple = _ToyPLE(vocab=vocab, hidden_size=hidden_size, ple_embed_dim=32, hc_count=hc_count)
    ple.ple_embedding = _ToyNgramPLEEmbedding(heads_per_ngram=4, ngram_size=3, head_dim=4)
    lm = nn.Module()
    lm.layers = nn.ModuleList([nn.Module(), nn.Module()])
    lm.layers[1].ple = ple
    inner = nn.Module()
    inner.language_model = lm
    top = nn.Module()
    top.model = inner
    return top, ple


def test_physical_sparse_gather_spy_and_qwen4_train_eval_parity() -> None:
    """
    Verify spy-counted physical gather rows equal logical active boundaries on Qwen4,
    `< 1e-5` Pre-Gate & Post-Gate train/eval parity, and final-token exclusion in `build_uniform_matched_mask`.
    """
    from evaluation.qwen4_router_ops import ModeSpec, Qwen4ExtendedEngramController, build_uniform_matched_mask
    from evaluation.train_hnet_engram import OfficialHNetQwenEngram

    torch.manual_seed(17)
    top, ple = _make_toy_qwen4_with_spy_ple(vocab=32, hidden_size=16, hc_count=4)
    ctrl = Qwen4ExtendedEngramController(top)
    hidden = torch.randn(2, 12, 64)
    ids = torch.randint(1, 30, (2, 12))
    vm = torch.ones((2, 12), dtype=torch.bool)
    vm[1, 9:] = False

    for pos in ("pre", "post"):
        mod = OfficialHNetQwenEngram(hidden_size=16, ple_embed_dim=32, hc_count=4, dechunk_pos=pos, bits=4).eval()
        ctrl.official_router = mod.routing_module
        ctrl.spec = ModeSpec(f"brm_{pos}", "hnet_official", "ema", 4, 0.0, 0.25, pos)
        ctrl.reset_stats()
        ple.ple_embedding.ngram_embedding.physical_rows = 0
        with torch.no_grad():
            out_ctrl = ctrl.ple(hidden, ids, None, conv_mask=vm)
            spy_count = ple.ple_embedding.ngram_embedding.physical_rows
            full_embs = ple.ple_embedding(ids)
            out_train, _ = mod.forward_from_full_embs(ple, hidden, full_embs, vm, conv_mask=vm)
        assert spy_count == ctrl.physical_lookup_hits == ctrl.lookup_hits
        assert torch.max(torch.abs(out_ctrl[vm] - out_train[vm])).item() < 1e-5

    um = build_uniform_matched_mask(vm, [3, 3])
    assert int(um[0].sum().item()) == 3 and not bool(um[0, 11].item())
    assert int(um[1].sum().item()) == 3 and not bool(um[1, 8].item()) and not bool(um[1, 9:].any().item())


def test_per_stream_dual_controller_and_anchored_patience() -> None:
    """
    Verify per-stream dual rate updates, per-stream feasible selection, and anchored early-stopping patience.
    """
    from evaluation.train_hnet_engram import _record_val_check
    from memory.official_hnet import (
        ConvergenceWSDScheduler,
        PerStreamDualRateController,
        select_rate_feasible_checkpoint,
    )

    p = nn.Parameter(torch.ones(2))
    opt = torch.optim.AdamW([{"params": [p], "lr": 1e-3}])
    sched = ConvergenceWSDScheduler(opt, max_steps=100, warmup_steps=5, decay_steps=10)
    dual = PerStreamDualRateController(["en", "zh"], target_rate=0.25, init_alpha=0.2, total_steps=100, warmup_steps=5, deadband=0.003, max_alpha=50.0)
    a1 = dual.update(10, {"en": 0.40, "zh": 0.251})
    assert a1["en"] > 0.2 and a1["zh"] == 0.2

    recs = [
        {"step": 1, "val_loss": 0.10, "val_rate": 0.252, "stream_val_rates": {"en": 0.21, "zh": 0.29}},
        {"step": 2, "val_loss": 0.12, "val_rate": 0.258, "stream_val_rates": {"en": 0.256, "zh": 0.260}},
        {"step": 3, "val_loss": 0.12005, "val_rate": 0.251, "stream_val_rates": {"en": 0.251, "zh": 0.251}},
    ]
    assert select_rate_feasible_checkpoint(recs, target_rate=0.25, tol=0.01, per_stream_tol=0.015)["step"] == 3

    best_loss, stale, val_recs = float("inf"), 0, []
    best_loss, stale = _record_val_check(val_recs, 10, 0.50, 0.25, 0.2, {}, 0.25, best_loss, stale)
    assert best_loss == 0.50 and stale == 0
    best_loss, stale = _record_val_check(val_recs, 20, 0.5005, 0.25, 0.2, {}, 0.25, best_loss, stale)
    assert best_loss == 0.50 and stale == 1
    best_loss, stale = _record_val_check(val_recs, 30, 0.5005, 0.25, 0.2, {}, 0.25, best_loss, stale)
    assert best_loss == 0.50 and stale == 2


def test_rate_feasibility_enforcement_and_bounded_snapshot_pruning() -> None:
    """
    Verify `require_feasible=True` refuses infeasible checkpoints (including aggregate-only stream
    violations) and `prune_val_record_states` bounds retained CPU states to <= 4 without changing selection.
    """
    import pytest  # noqa: PLC0415
    from memory.official_hnet import prune_val_record_states, select_rate_feasible_checkpoint

    infeasible_stream = [
        {"step": 100, "val_loss": 0.20, "val_rate": 0.25, "stream_val_rates": {"en": 0.40, "zh": 0.10}},
    ]
    res_agg = select_rate_feasible_checkpoint(infeasible_stream, target_rate=0.25, tol=0.01, per_stream_tol=0.015)
    assert res_agg["rate_feasible"] is False and res_agg["feasibility_tier"] == "fallback_aggregate_only"
    with pytest.raises(RuntimeError, match="No rate-feasible checkpoint"):
        select_rate_feasible_checkpoint(infeasible_stream, target_rate=0.25, tol=0.01, per_stream_tol=0.015, require_feasible=True)

    infeasible_far = [{"step": 100, "val_loss": 0.10, "val_rate": 0.56, "stream_val_rates": {"en": 0.56, "zh": 0.56}}]
    res_far = select_rate_feasible_checkpoint(infeasible_far, target_rate=0.25, tol=0.01, per_stream_tol=0.015)
    assert res_far["rate_feasible"] is False and res_far["feasibility_tier"] == "fallback_nearest_infeasible"
    with pytest.raises(RuntimeError, match="No rate-feasible checkpoint"):
        select_rate_feasible_checkpoint(infeasible_far, target_rate=0.25, tol=0.01, per_stream_tol=0.015, require_feasible=True)

    # 80 synthetic validation steps: incremental pruning must keep <= 4 live states and match unpruned selection.
    full_recs: list[dict] = []
    pruned_recs: list[dict] = []
    for i in range(1, 81):
        rate = 0.25 + ((i % 13) - 6) * 0.003
        loss = 1.0 / (1.0 + 0.02 * i) + 0.01 * (i % 5)
        sr = {"en": rate + 0.004 * ((i % 3) - 1), "zh": rate - 0.004 * ((i % 3) - 1)}
        rec = {
            "step": i * 100,
            "val_loss": loss,
            "val_rate": rate,
            "stream_val_rates": sr,
            "state": {"id": i},
        }
        full_recs.append(dict(rec))
        pruned_recs.append(dict(rec))
        prune_val_record_states(pruned_recs, target_rate=0.25, tol=0.01, per_stream_tol=0.015)
        live_count = sum(1 for r in pruned_recs if r.get("state") is not None)
        assert live_count <= 4

    best_full = select_rate_feasible_checkpoint(full_recs, target_rate=0.25, tol=0.01, per_stream_tol=0.015, require_feasible=True)
    best_pruned = select_rate_feasible_checkpoint(pruned_recs, target_rate=0.25, tol=0.01, per_stream_tol=0.015, require_feasible=True)
    assert best_pruned["step"] == best_full["step"]
    assert best_pruned["state"] == best_full["state"]
    assert best_pruned["rate_feasible"] is True and best_pruned["feasibility_tier"] == "strict_per_stream"


def test_stationary_dual_patience_guard_and_wandb_tracker() -> None:
    """
    Verify moving dual multipliers reset patience (preventing premature decay while `alpha` ramps)
    and `WandbTracker` sanitizes non-finite metrics and degrades cleanly when disabled.
    """
    from evaluation.train_hnet_engram import _record_val_check
    from evaluation.wandb_logger import WandbTracker, sanitize_wandb_dict

    recs: list[dict] = []
    best_l, stag = float("inf"), 0
    # Step 100: feasible at low alpha=5.0 -> anchors best_l=1.20.
    best_l, stag = _record_val_check(recs, 100, 1.20, 0.258, {"en": 5.0, "zh": 5.0}, {"s": 1}, 0.25, best_l, stag, stream_val_rates={"en": 0.258, "zh": 0.258}, prev_alpha=None)
    assert best_l == 1.20 and stag == 0
    # Step 200: alpha ramps > 5% (5.0 -> 8.0), loss rises to 1.25 as rate tightens -> MUST reset stag=0 and re-anchor!
    best_l, stag = _record_val_check(recs, 200, 1.25, 0.252, {"en": 8.0, "zh": 8.0}, {"s": 2}, 0.25, best_l, stag, stream_val_rates={"en": 0.252, "zh": 0.252}, prev_alpha={"en": 5.0, "zh": 5.0})
    assert stag == 0 and best_l == 1.25 and recs[-1]["dual_stationary"] is False
    # Step 300: alpha now stationary (8.0 -> 8.1, 1.25% <= 5%), loss stagnant at 1.251 -> increments stag=1!
    best_l, stag = _record_val_check(recs, 300, 1.251, 0.251, {"en": 8.1, "zh": 8.0}, {"s": 3}, 0.25, best_l, stag, stream_val_rates={"en": 0.251, "zh": 0.251}, prev_alpha={"en": 8.0, "zh": 8.0})
    assert stag == 1 and recs[-1]["dual_stationary"] is True

    clean = sanitize_wandb_dict({"ok": 1.25, "bad_nan": float("nan"), "bad_inf": float("inf"), "flag": True})
    assert clean == {"ok": 1.25, "flag": True}
    with WandbTracker(stage="unit_test", model_id="Qwen/Qwen4-35B-A3B-FP8", enabled=False) as wb:
        assert wb.active is False
        wb.log({"x": 1.0}, step=1)
        wb.log_table("tbl", [{"a": 1.0, "b": float("nan")}])
        wb.log_summary({"done": True})


def test_blt_causal_context_and_ste_ffill(tmp_path: Path) -> None:
    """
    Verify BLT `CausalByteContextEncoder` strict causality, zero-init identity, `ste_ffill` exact forward +
    router gradient flow, and checkpoint save/load round-trip.
    """
    from evaluation.qwen4_router_ops import expand_chunked_ffill
    from evaluation.train_hnet_blt import (
        CausalByteContextEncoder,
        OfficialHNetBLTEngram,
        _save_blt_router_ckpt,
        load_blt_brm_module,
    )

    torch.manual_seed(19)
    ctx = CausalByteContextEncoder(d_model=16, kernel_size=8)
    x = torch.randn(2, 12, 16)
    vm = torch.ones((2, 12), dtype=torch.bool)
    vm[1, 9:] = False
    assert torch.allclose(ctx(x, vm)[vm], x[vm], atol=1e-6)

    with torch.no_grad():
        ctx.fc2.weight.normal_(std=0.2)
    x_mut = x.clone()
    x_mut[:, 6:, :] += 10.0
    assert torch.allclose(ctx(x, vm)[:, :6, :], ctx(x_mut, vm)[:, :6, :], atol=1e-6)

    mod = OfficialHNetBLTEngram(d_model=16, bits=4, router_conv_kernel=8, carry_mode="ste_ffill")
    with torch.no_grad():
        mod.router_context.fc2.weight.normal_(std=0.1)
    tbls = nn.ModuleList([nn.Embedding(64, 16)])
    h_ids = [torch.randint(0, 64, (2, 12))]
    out_tr, bpred = mod.combine_hash_tables(x, tbls, h_ids, vm)
    out_tr.pow(2).mean().backward()
    assert mod.routing_module.q_proj_layer.weight.grad.abs().sum().item() > 0.0
    assert mod.router_context.fc2.weight.grad.abs().sum().item() > 0.0

    mod_ff = OfficialHNetBLTEngram(d_model=16, bits=4, router_conv_kernel=8, carry_mode="ffill")
    mod_ff.load_state_dict(mod.state_dict())
    with torch.no_grad():
        y_ste, _ = mod.eval().combine_hash_tables(x, tbls, h_ids, vm)
        y_ff, _ = mod_ff.eval().combine_hash_tables(x, tbls, h_ids, vm)
    assert torch.allclose(y_ste, y_ff, atol=1e-6)
    chunk_dummy = torch.randn(2, 12, 16)
    assert torch.allclose(mod._carry_chunk_sum(chunk_dummy, bpred, vm), expand_chunked_ffill(chunk_dummy, bpred.boundary_mask))

    ckpt_p = tmp_path / "brm_conv.pt"
    _save_blt_router_ckpt(ckpt_p, mod, "brm_n2_multi_int4", "multilingual", 2.0, 0.5, 8, 4, rate_feasible=True, feasibility_tier="strict_per_stream")
    reloaded, meta = load_blt_brm_module(ckpt_p, d_model=16, bits=4, device=torch.device("cpu"))
    assert meta["router_conv_kernel"] == 8 and meta["carry_mode"] == "ste_ffill" and reloaded.router_context is not None
    with torch.no_grad():
        y_rel, _ = reloaded.combine_hash_tables(x, tbls, h_ids, vm)
    assert torch.allclose(y_rel, y_ste, atol=1e-6)


def test_utf8_cont_mid_vs_final_enrichment() -> None:
    """
    Verify UTF-8 byte enrichment separates non-final (`utf8_cont_mid`) from character-completing (`utf8_cont_final`) bytes.
    """
    from evaluation.analyze_hnet_routing import compute_utf8_byte_enrichment
    import numpy as np  # noqa: PLC0415

    # UTF-8 3-byte Chinese ("中文" = E4 B8 AD, E6 96 87): selecting byte-2 only yields 100% mid / 0% final.
    zh_bytes = np.array([[4 + 0xE4, 4 + 0xB8, 4 + 0xAD, 4 + 0xE6, 4 + 0x96, 4 + 0x87]])
    mid_only = np.array([[1, 1, 0, 0, 1, 0]], dtype=bool)
    enr = compute_utf8_byte_enrichment([zh_bytes], [mid_only], [np.ones_like(mid_only)], byte_offset=4)
    assert enr["utf8_cont_mid"]["rate"] == 1.0
    assert enr["utf8_cont_final"]["rate"] == 0.0
    assert abs(enr["utf8_continuation"]["rate"] - 0.5) < 1e-9


def test_infeasible_streak_and_all_layer_tap_bos_mask() -> None:
    """
    Verify anchored infeasible validation checks advance stagnation patience and `_AllLayerTap` only masks actual BOS.
    """
    from types import SimpleNamespace
    from evaluation.acl_qwen4_scorers import _AllLayerTap
    from evaluation.train_hnet_engram import _record_val_check

    recs: list[dict] = []
    best_l, stag = float("inf"), 0
    best_l, stag = _record_val_check(
        recs, 100, 1.20, 0.251, {"en": 10.0, "zh": 10.0}, {"s": 1}, 0.25, best_l, stag,
        stream_val_rates={"en": 0.251, "zh": 0.251}, prev_alpha=None,
    )
    assert best_l == 1.20 and stag == 0
    # Stationary alpha (<=15% change) + infeasible stream slip must advance stagnation once anchored.
    best_l, stag = _record_val_check(
        recs, 200, 1.19, 0.255, {"en": 10.5, "zh": 10.0}, {"s": 2}, 0.25, best_l, stag,
        stream_val_rates={"en": 0.255, "zh": 0.280}, prev_alpha={"en": 10.0, "zh": 10.0},
    )
    assert best_l == 1.20 and stag == 1

    fake_model = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace()),
        config=SimpleNamespace(text_config=SimpleNamespace(hc_count=1, hidden_size=4)),
    )
    tap = _AllLayerTap(fake_model, bos_token_id=99)
    tap.attention_mask = torch.ones((2, 3), dtype=torch.long)
    tap.input_ids = torch.tensor([[10, 20, 30], [99, 20, 30]])
    feats = torch.tensor([[[10.0] * 4, [2.0] * 4, [0.0] * 4], [[10.0] * 4, [2.0] * 4, [0.0] * 4]])
    pooled = tap._pool(feats)
    # Row 0 starts with content token 10 -> mean(10, 2, 0) = 4.0; Row 1 starts with BOS 99 -> mean(2, 0) = 1.0.
    assert abs(float(pooled[0, 0]) - 4.0) < 1e-6
    assert abs(float(pooled[1, 0]) - 1.0) < 1e-6


def test_packed_recon_cache_and_frozen_teacher_ple_bit_exact(tmp_path: Path) -> None:
    """
    Verify valid-only packed recon batches + frozen `teacher_ple` recompute exact base PLE teachers even after training mutates `ple`.
    """
    from evaluation.train_hnet_engram import (
        _build_frozen_teacher_ple,
        _compute_frozen_ple_teacher,
        _load_recon_batch,
    )

    torch.manual_seed(23)
    ple = _ToyPLE(vocab=32, hidden_size=8, ple_embed_dim=8, hc_count=4)
    teacher_ple = _build_frozen_teacher_ple(ple)
    ids = torch.randint(0, 32, (2, 10))
    h_in = torch.randn(2, 10, 32, dtype=torch.bfloat16)
    vm = torch.ones((2, 10), dtype=torch.bool)
    vm[1, 6:] = False
    with torch.no_grad():
        embs = ple.ple_embedding(ids).to(torch.bfloat16)
        ref = ple.to(torch.bfloat16)(h_in, ids, None, conv_mask=vm).float()

    # Mutate live `ple` weights (simulating router+engram updates) and verify teacher stays frozen & bit-identical.
    teacher_ple = teacher_ple.to(torch.bfloat16)
    with torch.no_grad():
        ple.value_proj.weight.add_(5.0)
    shard = tmp_path / "batch_0000.pt"
    torch.save({"h_in_packed": h_in[vm], "embs_packed": embs[vm], "mask": vm}, shard)
    loaded = _load_recon_batch(shard)
    recomp = _compute_frozen_ple_teacher(teacher_ple, loaded["h_in"], loaded["embs"], loaded["mask"])
    assert torch.allclose(recomp[vm], ref[vm], atol=1e-6)


def test_mean_only_remove_mean_and_shared_energy_controls() -> None:
    """
    Verify Wang et al. (2026) `mean_only` (zero LUT gathers, exact `mu`), `remove_mean` (`native - mu`),
    BLT `mean_only` (non-BOS `mu`), and cross-validated Layer-2 Shared Energy `S_i`.
    """
    import numpy as np  # noqa: PLC0415
    from evaluation.analyze_hnet_routing import compute_cross_validated_shared_energy
    from evaluation.eval_acl_blt_suite import _SimpleBLTHashHook
    from evaluation.qwen4_router_ops import ModeSpec, Qwen4ExtendedEngramController

    torch.manual_seed(31)
    top, ple = _make_toy_qwen4_with_spy_ple(vocab=32, hidden_size=16, hc_count=4)
    ctrl = Qwen4ExtendedEngramController(top)
    hidden = torch.randn(2, 8, 64)
    ids = torch.randint(1, 30, (2, 8))
    vm = torch.ones((2, 8), dtype=torch.bool)
    vm[1, 5:] = False
    mu = torch.randn(64)
    ctrl.calibrated_mean_ple = mu

    # mean_only: zero physical gathers, exact constant mu on valid tokens, zero on padding.
    ctrl.spec = ModeSpec("mean_only", "mean_only", "zero", 8, 0.0, 0.0, "pre")
    ctrl.reset_stats()
    ple.ple_embedding.ngram_embedding.physical_rows = 0
    with torch.no_grad():
        y_mean = ctrl.ple(hidden, ids, None, conv_mask=vm)
    assert ple.ple_embedding.ngram_embedding.physical_rows == 0 and ctrl.lookup_hits == 0
    assert torch.allclose(y_mean[vm], mu.unsqueeze(0).expand(int(vm.sum()), -1), atol=1e-6)
    assert torch.allclose(y_mean[~vm], torch.zeros_like(y_mean[~vm]), atol=1e-6)

    # remove_mean: equals native on minus calibrated mu on valid tokens.
    ctrl.spec = ModeSpec("on", "all", "zero", 8, 0.0, 1.0, "pre")
    with torch.no_grad():
        y_on = ctrl.ple(hidden, ids, None, conv_mask=vm)
    ctrl.spec = ModeSpec("remove_mean", "remove_mean", "zero", 8, 0.0, 1.0, "pre")
    with torch.no_grad():
        y_rm = ctrl.ple(hidden, ids, None, conv_mask=vm)
    assert torch.allclose(y_rm[vm], (y_on - y_mean)[vm], atol=1e-5)

    # BLT mean_only: zero lookups, adds mu strictly to valid non-BOS bytes.
    blt_mu = torch.randn(16)
    hook = _SimpleBLTHashHook("mean_only", 8, 1, lambda *_a, **_kw: None, mean_vec=blt_mu)
    hook.valid_mask = vm
    emb = nn.Embedding(32, 16)
    le = SimpleNamespace(tok_embeddings=emb)
    out_blt = hook(ids, le, [], 1, [3], 32)
    base_blt = emb(ids)
    assert hook.hits == 0 and hook.physical_hits == 0
    assert torch.allclose(out_blt[:, 0], base_blt[:, 0], atol=1e-6)
    assert torch.allclose(out_blt[0, 1:] - base_blt[0, 1:], blt_mu.unsqueeze(0).expand(7, -1), atol=1e-6)
    assert torch.allclose(out_blt[1, 5:], base_blt[1, 5:], atol=1e-6)

    # Cross-validated shared energy S_i: stream 0 constant -> ~1.0, stream 1 zero-mean noise -> ~0.0.
    rng = np.random.default_rng(7)
    a = np.stack([np.ones((200, 8)) + 0.02 * rng.standard_normal((200, 8)), rng.standard_normal((200, 8))], axis=1)
    b = np.stack([np.ones((200, 8)) + 0.02 * rng.standard_normal((200, 8)), rng.standard_normal((200, 8))], axis=1)
    se = compute_cross_validated_shared_energy(a, b)
    assert se["stream_0"] > 0.99 and se["stream_1"] < 0.05
