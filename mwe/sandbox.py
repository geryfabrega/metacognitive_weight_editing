"""
Staged sparse & rank-1 concept-level weight editing and forward-pass evaluation sandbox.
Supports both GPT-2 (`Conv1D`) and Gemma-2 (`SwiGLU` `nn.Linear`, RMSNorm, MPS/CUDA/CPU).
"""

import contextlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn.functional as F


@dataclass
class SparseWeightDelta:
    """Stores sparse index/value deltas against a model's parameters before commit."""
    deltas: Dict[str, Tuple[torch.LongTensor, torch.Tensor]] = field(default_factory=dict)
    write_vectors: List[torch.Tensor] = field(default_factory=list)
    edited_layer: int = -1
    edit_type: str = ""
    effective_dof: int = 0
    description: str = ""

    def stage_entries(
        self,
        param_name: str,
        flat_indices: torch.LongTensor,
        new_values: torch.Tensor,
        write_vec: Optional[torch.Tensor] = None,
        edited_layer: Optional[int] = None,
        edit_type: str = "",
        effective_dof: Optional[int] = None,
        description: str = "",
    ) -> None:
        self.deltas[param_name] = (flat_indices.detach().cpu().long(), new_values.detach().cpu())
        if write_vec is not None:
            self.write_vectors.append(write_vec.detach().cpu().float())
        if edited_layer is not None:
            self.edited_layer = edited_layer
        if edit_type:
            self.edit_type = edit_type
        if effective_dof is not None:
            self.effective_dof = effective_dof
        if description:
            self.description = description

    def clear(self) -> None:
        self.deltas.clear()
        self.write_vectors.clear()
        self.edited_layer = -1
        self.edit_type = ""
        self.effective_dof = 0
        self.description = ""

    @property
    def num_entries_changed(self) -> int:
        return sum(int(idx.numel()) for idx, _ in self.deltas.values())


class WeightEditingSandbox:
    """
    Model-agnostic reversible weight-editing sandbox supporting GPT-2 and Gemma-2 architectures:
      - Single-forward-pass batched multi-token span activation capture
      - Exact Rank-1 Feature Projection / Redirection on MLP or Attention output matrices
      - 1-Neuron Dormant MLP Concept Gate compilation (GELU on GPT-2; SwiGLU on Gemma-2)
      - Reversible context manager (`with sandbox.applied():`) + incremental `.safetensors` checkpoints
    """

    def __init__(self, model: torch.nn.Module, tokenizer):
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        # Detect architecture cleanly
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            self.arch = "gemma2"
            self.default_resid_site = "resid_post"
        elif hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            self.arch = "gpt2"
            self.default_resid_site = "resid_pre"
        else:
            raise ValueError(f"Unsupported model architecture: {type(self.model)}")

        self.d_model = int(getattr(self.model.config, "hidden_size", getattr(self.model.config, "n_embd", 0)))
        self.staged = SparseWeightDelta()
        self.committed_deltas: Dict[str, Dict[int, float]] = {}
        self.committed_write_vectors: List[torch.Tensor] = []
        self.committed_history: List[Dict[str, object]] = []
        self.used_mlp_units: Dict[int, set] = {}
        self.passes_used = 0
        self._recording_undo: bool = False
        self._undo_orig_tensors: Dict[str, torch.Tensor] = {}

    def begin_branch_undo(self) -> None:
        """Start recording exact pre-commit copies of any mutated parameter tensor so a branch can be rolled back in-place."""
        self._recording_undo = True
        self._undo_orig_tensors = {}

    def restore_branch_undo(self) -> int:
        """Restore all parameter tensors mutated since `begin_branch_undo()` bit-for-bit in-place (saves 5+ GB RAM vs deepcopy!)."""
        params = dict(self.model.named_parameters())
        restored = 0
        with torch.no_grad():
            for name, orig_cpu in self._undo_orig_tensors.items():
                p = params[name]
                p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                restored += 1
        self._undo_orig_tensors.clear()
        self._recording_undo = False
        return restored

    def _get_block(self, layer: int) -> torch.nn.Module:
        if self.arch == "gemma2":
            return self.model.model.layers[layer]
        return self.model.transformer.h[layer]

    @contextlib.contextmanager
    def applied(self, use_staged: bool = True):
        """Temporarily apply staged weight deltas for a sandboxed forward pass, then restore."""
        if not use_staged or not self.staged.deltas:
            yield self.model
            return

        params = dict(self.model.named_parameters())
        saved: Dict[str, Tuple[torch.LongTensor, torch.Tensor]] = {}
        try:
            with torch.no_grad():
                for name, (idx, val) in self.staged.deltas.items():
                    flat = params[name].data.view(-1)
                    dev_idx = idx.to(flat.device)
                    saved[name] = (dev_idx, flat[dev_idx].clone())
                    flat[dev_idx] = val.to(flat.device, flat.dtype)
            yield self.model
        finally:
            with torch.no_grad():
                for name, (dev_idx, orig_val) in saved.items():
                    params[name].data.view(-1)[dev_idx] = orig_val

    def commit_staged(self, rationale: str = "") -> Dict[str, object]:
        """Permanently commit the currently staged weight delta into the in-memory model."""
        if not self.staged.deltas:
            raise RuntimeError("No staged weight edit to commit.")

        params = dict(self.model.named_parameters())
        total_l2_sq = 0.0
        with torch.no_grad():
            for name, (idx, val) in self.staged.deltas.items():
                if self._recording_undo and name not in self._undo_orig_tensors:
                    self._undo_orig_tensors[name] = params[name].detach().cpu().clone()
                flat = params[name].data.view(-1)
                dev_idx = idx.to(flat.device)
                new_v = val.to(flat.device, flat.dtype)
                total_l2_sq += float((new_v.float() - flat[dev_idx].float()).norm().item() ** 2)
                flat[dev_idx] = new_v

                # Merge into cumulative committed delta map (safe for dense & sparse multi-edits)
                if idx.numel() == flat.numel():
                    # Full-tensor overwrite: store as special dense marker or overwrite dict efficiently
                    self.committed_deltas[name] = {"__dense__": new_v.detach().cpu().float()}
                else:
                    store = self.committed_deltas.setdefault(name, {})
                    if "__dense__" in store:
                        dense_t = store["__dense__"]
                        dense_t[idx] = val.float()
                    else:
                        for k, v in zip(idx.tolist(), val.float().tolist()):
                            store[int(k)] = float(v)

        self.committed_write_vectors.extend(self.staged.write_vectors)
        cum_entries = sum(
            int(d["__dense__"].numel()) if "__dense__" in d else len(d)
            for d in self.committed_deltas.values()
        )
        rec = {
            "edit_num": len(self.committed_history) + 1,
            "layer": self.staged.edited_layer,
            "edit_type": self.staged.edit_type,
            "description": self.staged.description,
            "rationale": rationale,
            "tensors_edited": list(self.staged.deltas.keys()),
            "entries_changed": self.staged.num_entries_changed,
            "effective_dof": self.staged.effective_dof or self.staged.num_entries_changed,
            "cumulative_entries_changed": cum_entries,
            "l2_norm": round(total_l2_sq ** 0.5, 4),
        }
        self.committed_history.append(rec)
        self._last_committed_write_vectors = list(self.staged.write_vectors)
        self._last_committed_layer = self.staged.edited_layer
        self.staged.clear()
        return rec

    def save_committed_deltas(self, path) -> None:
        """Save all committed weight deltas to a safetensors file on disk (leaving base weights untouched)."""
        from pathlib import Path
        from safetensors.torch import save_file

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for name, kv in self.committed_deltas.items():
            if not kv:
                continue
            if "__dense__" in kv:
                dense_t = kv["__dense__"].contiguous()
                tensors[f"{name}::idx"] = torch.arange(dense_t.numel(), dtype=torch.long)
                tensors[f"{name}::val"] = dense_t
            else:
                keys = sorted(kv.keys())
                vals = [kv[k] for k in keys]
                tensors[f"{name}::idx"] = torch.tensor(keys, dtype=torch.long)
                tensors[f"{name}::val"] = torch.tensor(vals, dtype=torch.float32)
        if tensors:
            save_file(tensors, str(path))

    @torch.no_grad()
    def capture_span_activations(
        self,
        texts: Sequence[str],
        span_starts: Sequence[int],
        layer: int,
        hook_site: Optional[str] = None,
        pool: str = "mean",
        use_staged: bool = False,
        batch_size: int = 8,
        max_length: int = 256,
    ) -> torch.Tensor:
        """
        Capture activations at `layer` across multi-token sentence spans in 1 teacher-forced forward pass per batch.
        - `hook_site`: None (auto: 'resid_pre' for GPT-2, 'resid_post' for Gemma-2), 'resid_pre', 'resid_post', or 'ln_2'
        - `pool`: 'mean', 'max', 'first', or 'last'
        Returns: [N, d_model] float32 tensor on CPU.
        """
        self.passes_used += 1
        site = hook_site or self.default_resid_site
        device = next(self.model.parameters()).device
        block = self._get_block(layer)
        pooled_out: List[torch.Tensor] = []

        # Always prepend BOS/EOT (matches TransformerLens jbloom GPT-2 SAEs, Gemma Scope SAEs, and lm-eval)
        # so Position 0's attention-sink outlier vector is NEVER pooled into SAE activations!
        bos_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else self.tokenizer.eos_token_id
        enc_seqs = [[bos_id] + self.tokenizer.encode(t, add_special_tokens=False)[: max_length - 1] for t in texts]
        pad_id = self.tokenizer.pad_token_id

        with self.applied(use_staged=use_staged):
            for b_start in range(0, len(enc_seqs), batch_size):
                b_seqs = enc_seqs[b_start : b_start + batch_size]
                b_spans = span_starts[b_start : b_start + batch_size]
                max_len = max(max(len(s), 1) for s in b_seqs)

                input_ids = torch.full((len(b_seqs), max_len), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(b_seqs), max_len), dtype=torch.long, device=device)
                for i, seq in enumerate(b_seqs):
                    if not seq:
                        seq = [pad_id]
                    input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    attn_mask[i, : len(seq)] = 1

                captured: List[torch.Tensor] = []

                def pre_hook(mod, inp):
                    captured.append(inp[0].detach().float().cpu())

                def post_hook(mod, inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    captured.append(t.detach().float().cpu())

                if site == "resid_pre":
                    handle = block.register_forward_pre_hook(pre_hook)
                elif site == "resid_post":
                    handle = block.register_forward_hook(post_hook)
                elif site == "ln_2":
                    ln_mod = block.pre_feedforward_layernorm if self.arch == "gemma2" else block.ln_2
                    handle = ln_mod.register_forward_hook(post_hook)
                else:
                    raise ValueError(f"Unknown hook_site: {site}")

                try:
                    self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                finally:
                    handle.remove()

                acts = captured[0]  # [B, max_len, d_model]
                for i, (seq, sp) in enumerate(zip(b_seqs, b_spans)):
                    L = max(len(seq), 1)
                    # Skip index 0 (BOS token): sentence token 0 lives at index 1!
                    s_idx = min(max(int(sp) + 1, 1), L - 1)
                    span_slice = acts[i, s_idx:L, :]
                    if pool == "mean":
                        vec = span_slice.mean(dim=0)
                    elif pool == "max":
                        vec = span_slice.max(dim=0).values
                    elif pool == "first":
                        vec = acts[i, s_idx, :]
                    elif pool == "last":
                        vec = acts[i, L - 1, :]
                    else:
                        raise ValueError(f"Unknown pool mode: {pool}")
                    pooled_out.append(vec)

        return torch.stack(pooled_out, dim=0)

    @torch.no_grad()
    def capture_multi_layer_span_activations(
        self,
        texts: Sequence[str],
        span_starts: Sequence[int],
        layers: Sequence[int],
        hook_site: Optional[str] = None,
        pool: str = "mean",
        use_staged: bool = False,
        batch_size: int = 4,
        max_length: int = 256,
    ) -> Dict[int, torch.Tensor]:
        """Capture span activations across ALL requested layers in ONE single forward pass (10x faster!)."""
        layers_list = sorted(int(l) for l in layers)
        if not layers_list:
            return {}
        self.passes_used += 1
        site = hook_site or self.default_resid_site
        device = next(self.model.parameters()).device
        # Always prepend BOS/EOT so Position 0's attention-sink outlier is excluded from SAE activations!
        bos_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else self.tokenizer.eos_token_id
        enc_seqs = [[bos_id] + self.tokenizer.encode(t, add_special_tokens=False)[: max_length - 1] for t in texts]
        pad_id = self.tokenizer.pad_token_id
        per_layer_out: Dict[int, List[torch.Tensor]] = {L: [] for L in layers_list}

        with self.applied(use_staged=use_staged):
            for b_start in range(0, len(enc_seqs), batch_size):
                b_seqs = enc_seqs[b_start : b_start + batch_size]
                b_spans = span_starts[b_start : b_start + batch_size]
                max_len = max(max(len(s), 1) for s in b_seqs)

                input_ids = torch.full((len(b_seqs), max_len), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(b_seqs), max_len), dtype=torch.long, device=device)
                for i, seq in enumerate(b_seqs):
                    if not seq:
                        seq = [pad_id]
                    input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    attn_mask[i, : len(seq)] = 1

                captured: Dict[int, torch.Tensor] = {}
                handles = []

                for L in layers_list:
                    block = self._get_block(L)
                    if site == "resid_pre":
                        def _make_pre(layer_idx):
                            def _h(mod, inp):
                                captured[layer_idx] = inp[0].detach().float().cpu()
                            return _h
                        handles.append(block.register_forward_pre_hook(_make_pre(L)))
                    elif site == "resid_post":
                        def _make_post(layer_idx):
                            def _h(mod, inp, out):
                                t = out[0] if isinstance(out, tuple) else out
                                captured[layer_idx] = t.detach().float().cpu()
                            return _h
                        handles.append(block.register_forward_hook(_make_post(L)))
                    else:
                        ln_mod = block.pre_feedforward_layernorm if self.arch == "gemma2" else block.ln_2
                        def _make_ln(layer_idx):
                            def _h(mod, inp, out):
                                t = out[0] if isinstance(out, tuple) else out
                                captured[layer_idx] = t.detach().float().cpu()
                            return _h
                        handles.append(ln_mod.register_forward_hook(_make_ln(L)))

                try:
                    self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()

                for L in layers_list:
                    acts = captured[L]
                    for i, (seq, sp) in enumerate(zip(b_seqs, b_spans)):
                        seq_len = max(len(seq), 1)
                        # Skip index 0 (BOS token): sentence token 0 lives at index 1!
                        s_idx = min(max(int(sp) + 1, 1), seq_len - 1)
                        span_slice = acts[i, s_idx:seq_len, :]
                        if pool == "mean":
                            vec = span_slice.mean(dim=0)
                        elif pool == "max":
                            vec = span_slice.max(dim=0).values
                        elif pool == "first":
                            vec = acts[i, s_idx, :]
                        else:
                            vec = acts[i, seq_len - 1, :]
                        per_layer_out[L].append(vec)

        return {L: torch.stack(vecs, dim=0) for L, vecs in per_layer_out.items()}

    @torch.no_grad()
    def capture_layer_activations(
        self, prompts: List[str], layer: int, hook_site: Optional[str] = None, use_staged: bool = False
    ) -> torch.Tensor:
        """Backward-compatible wrapper capturing last-token activations."""
        spans = [max(len(self.tokenizer.encode(p, add_special_tokens=False)) - 1, 0) for p in prompts]
        return self.capture_span_activations(
            prompts, spans, layer=layer, hook_site=hook_site, pool="last", use_staged=use_staged
        )

    @torch.no_grad()
    def stage_rank1_feature_projection(
        self,
        layer: int,
        component: str,
        source_dir: torch.Tensor,
        alpha: float,
        target_dir: Optional[torch.Tensor] = None,
        description: str = "",
    ) -> Dict[str, object]:
        """
        Exact Rank-1 Projection on layer's MLP or Attention output projection matrix:
            y' = y + alpha * (y @ d_src) * d_tgt
        Supports both GPT-2 (`Conv1D`, W=[d_in, d_model]) and Gemma-2 (`nn.Linear`, W=[d_model, d_in]).
        """
        block = self._get_block(layer)
        d_src = F.normalize(source_dir.detach().float().cpu(), dim=-1)
        d_tgt = F.normalize(target_dir.detach().float().cpu(), dim=-1) if target_dir is not None else d_src

        self.staged.clear()

        if self.arch == "gemma2":
            if component == "mlp":
                proj_mod = block.mlp.down_proj
                prefix = f"model.layers.{layer}.mlp.down_proj"
            elif component == "attn":
                proj_mod = block.self_attn.o_proj
                prefix = f"model.layers.{layer}.self_attn.o_proj"
            else:
                raise ValueError(f"component must be 'mlp' or 'attn', got {component}")

            # nn.Linear: y = x @ W.T, W is [d_model, d_in]
            # y' = y + alpha * (y @ d_src) * d_tgt  =>  W' = W + alpha * outer(d_tgt, W.T @ d_src)
            W = proj_mod.weight.detach().float().cpu()  # [d_model, d_in]
            wt_d = W.T @ d_src                          # [d_in]
            delta_W = alpha * torch.outer(d_tgt, wt_d)  # [d_model, d_in]
            W_new = W + delta_W

            rel_norm = float(delta_W.norm().item() / (W.norm().item() + 1e-8))
            dof = int(W.shape[0] + W.shape[1])
            desc = description or f"L{layer}.{component} rank-1 projection (alpha={alpha:+.3f})"
            self.staged.stage_entries(
                f"{prefix}.weight",
                torch.arange(W.numel(), dtype=torch.long),
                W_new.reshape(-1),
                write_vec=d_tgt * abs(alpha),
                edited_layer=layer,
                edit_type="rank1_projection",
                effective_dof=dof,
                description=desc,
            )
            return {
                "layer": layer,
                "component": component,
                "alpha": round(float(alpha), 4),
                "delta_w_l2": round(float(delta_W.norm().item()), 4),
                "delta_w_relative_norm": round(rel_norm, 5),
                "effective_dof": dof,
            }

        # GPT-2 Conv1D: y = x @ W + b, W is [d_in, d_model]
        if component == "mlp":
            proj_mod = block.mlp.c_proj
            prefix = f"transformer.h.{layer}.mlp.c_proj"
        elif component == "attn":
            proj_mod = block.attn.c_proj
            prefix = f"transformer.h.{layer}.attn.c_proj"
        else:
            raise ValueError(f"component must be 'mlp' or 'attn', got {component}")

        W = proj_mod.weight.detach().float().cpu()
        b = proj_mod.bias.detach().float().cpu()
        w_proj = W @ d_src
        delta_W = alpha * torch.outer(w_proj, d_tgt)
        delta_b = alpha * torch.dot(b, d_src) * d_tgt
        W_new = W + delta_W
        b_new = b + delta_b

        rel_norm = float(delta_W.norm().item() / (W.norm().item() + 1e-8))
        dof = int(W.shape[0] + W.shape[1])
        desc = description or f"L{layer}.{component}.c_proj rank-1 projection (alpha={alpha:+.3f})"
        self.staged.stage_entries(
            f"{prefix}.weight",
            torch.arange(W.numel(), dtype=torch.long),
            W_new.reshape(-1),
            edited_layer=layer,
            edit_type="rank1_projection",
            effective_dof=dof,
            description=desc,
        )
        self.staged.stage_entries(
            f"{prefix}.bias",
            torch.arange(b.numel(), dtype=torch.long),
            b_new.reshape(-1),
            write_vec=d_tgt * abs(alpha),
            edited_layer=layer,
            edit_type="rank1_projection",
            effective_dof=dof,
            description=desc,
        )
        return {
            "layer": layer,
            "component": component,
            "alpha": round(float(alpha), 4),
            "delta_w_l2": round(float(delta_W.norm().item()), 4),
            "delta_w_relative_norm": round(rel_norm, 5),
            "effective_dof": dof,
        }

    @torch.no_grad()
    def stage_sae_gated_concept_edit(
        self,
        layer: int,
        read_dir: torch.Tensor,
        write_dir: torch.Tensor,
        pos_texts: Sequence[str],
        pos_spans: Sequence[int],
        neg_texts: Sequence[str],
        neg_spans: Sequence[int],
        bg_texts: Sequence[str],
        gain: float = 4.0,
        steepness: float = 6.0,
        margin: float = 0.15,
        description: str = "",
    ) -> Dict[str, object]:
        """
        Compile a contextual SAE feature gate into 1 dormant MLP neuron:
          - GPT-2:   1,537 weights (0.0012% of 124M)
          - Gemma-2: 6,912 weights (0.00026% of 2.6B, bias-free SwiGLU gate using background-orthogonalized trigger)
        """
        block = self._get_block(layer)
        d_model = self.d_model
        device = next(self.model.parameters()).device

        X_pos = self.capture_span_activations(pos_texts, pos_spans, layer=layer, hook_site="ln_2", pool="mean")
        X_neg = self.capture_span_activations(neg_texts, neg_spans, layer=layer, hook_site="ln_2", pool="mean")

        bg_ln2: List[torch.Tensor] = []
        mlp_acts: List[torch.Tensor] = []
        bos_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else self.tokenizer.eos_token_id

        if self.arch == "gemma2":
            d_mlp = block.mlp.gate_proj.weight.shape[0]

            def ln2_bg_hook(mod, inp, out):
                t = out[:, 1:, :] if out.shape[1] > 1 else out
                bg_ln2.append(t.detach().float().cpu().reshape(-1, d_model))

            def mlp_in_hook(mod, inp):
                # Input to down_proj is exact post-SwiGLU hidden state [B, T, d_mlp]
                t = inp[0][:, 1:, :] if inp[0].shape[1] > 1 else inp[0]
                mlp_acts.append(t.detach().float().cpu().reshape(-1, d_mlp))

            h1 = block.pre_feedforward_layernorm.register_forward_hook(ln2_bg_hook)
            h2 = block.mlp.down_proj.register_forward_pre_hook(mlp_in_hook)
        else:
            d_mlp = block.mlp.c_fc.weight.shape[1]

            def ln2_bg_hook(mod, inp, out):
                t = out[:, 1:, :] if out.shape[1] > 1 else out
                bg_ln2.append(t.detach().float().cpu().reshape(-1, d_model))

            def mlp_act_hook(mod, inp, out):
                t = out[:, 1:, :] if out.shape[1] > 1 else out
                mlp_acts.append(t.detach().float().cpu().reshape(-1, d_mlp))

            h1 = block.ln_2.register_forward_hook(ln2_bg_hook)
            h2 = block.mlp.act.register_forward_hook(mlp_act_hook)

        try:
            for txt in bg_texts[:8]:
                ids = [bos_id] + self.tokenizer.encode(txt, add_special_tokens=False)[:127]
                if len(ids) > 1:
                    self.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False)
        finally:
            h1.remove()
            h2.remove()

        X_bg = torch.cat(bg_ln2, dim=0) if bg_ln2 else X_neg
        usage = torch.cat(mlp_acts, dim=0).abs().mean(dim=0) if mlp_acts else torch.zeros(d_mlp)

        already_used = self.used_mlp_units.get(layer, set())
        sorted_units = torch.argsort(usage).tolist()
        unit = next((int(u) for u in sorted_units if int(u) not in already_used), int(sorted_units[0]))

        r_dir = F.normalize(read_dir.detach().float().cpu(), dim=-1)
        w_dir = F.normalize(write_dir.detach().float().cpu(), dim=-1)

        diff_ln2 = X_pos.mean(dim=0) - X_neg.mean(dim=0)
        if torch.dot(r_dir, diff_ln2) < 0:
            r_dir = -r_dir

        self.staged.clear()

        if self.arch == "gemma2":
            # Bias-free SwiGLU gating: construct g_vec = r_dir - beta * bg_mean_dir
            # so X_bg @ g_vec sits <= 0 for 95% of background tokens (GELU negative tail ~ 0!)
            bg_mean = X_bg.mean(dim=0)
            bg_mean_norm = F.normalize(bg_mean, dim=-1)
            bg_r = X_bg @ r_dir
            bg_m = X_bg @ bg_mean_norm
            # Solve beta such that p95(X_bg @ (r_dir - beta * bg_mean_norm)) ~ -margin
            mean_bm = max(float(bg_m.mean().item()), 1e-3)
            bg_q95 = float(torch.quantile(bg_r, 0.95).item())
            neg_q85 = float(torch.quantile(X_neg @ r_dir, 0.85).item())
            theta = max(bg_q95, neg_q85) + margin
            beta = theta / mean_bm

            g_vec = steepness * (r_dir - beta * bg_mean_norm)
            u_vec = r_dir
            # Scale down_proj output cleanly to match residual scale
            d_vec = gain * w_dir

            proj_pos = X_pos @ g_vec
            proj_neg = X_neg @ g_vec
            proj_bg = X_bg @ g_vec

            prefix = f"model.layers.{layer}.mlp"
            # gate_proj.weight & up_proj.weight are [d_mlp, d_model] -> row `unit`
            row_idx = unit * d_model + torch.arange(d_model, dtype=torch.long)
            # down_proj.weight is [d_model, d_mlp] -> col `unit`
            col_idx = torch.arange(d_model, dtype=torch.long) * d_mlp + unit

            desc = description or f"L{layer} dormant SwiGLU unit {unit} gate (gain={gain:.2f}, theta={theta:.3f})"
            self.staged.stage_entries(f"{prefix}.gate_proj.weight", row_idx, g_vec, edited_layer=layer, edit_type="dormant_neuron_gate")
            self.staged.stage_entries(f"{prefix}.up_proj.weight", row_idx, u_vec, edited_layer=layer, edit_type="dormant_neuron_gate")
            self.staged.stage_entries(
                f"{prefix}.down_proj.weight",
                col_idx,
                d_vec,
                write_vec=d_vec,
                edited_layer=layer,
                edit_type="dormant_neuron_gate",
                effective_dof=int(3 * d_model),
                description=desc,
            )
            self._pending_unit = (layer, unit)
            return {
                "layer": layer,
                "unit": unit,
                "theta": round(theta, 4),
                "pos_proj_mean": round(float(proj_pos.mean().item()), 4),
                "neg_proj_mean": round(float(proj_neg.mean().item()), 4),
                "bg_proj_p95": round(float(torch.quantile(proj_bg, 0.95).item()), 4),
                "practice_fire_rate_pos": round(float((proj_pos > 0).float().mean().item()), 4),
                "practice_fire_rate_neg": round(float((proj_neg > 0).float().mean().item()), 4),
                "bg_fire_rate": round(float((proj_bg > 0).float().mean().item()), 4),
                "entries_changed": self.staged.num_entries_changed,
            }

        # GPT-2 Conv1D MLP gate
        proj_pos = X_pos @ r_dir
        proj_neg = X_neg @ r_dir
        proj_bg = X_bg @ r_dir
        neg_q = float(torch.quantile(proj_neg, 0.85).item())
        bg_q = float(torch.quantile(proj_bg, 0.95).item())
        theta = max(neg_q, bg_q) + margin

        prefix = f"transformer.h.{layer}.mlp"
        fc_w_idx = torch.arange(d_model, dtype=torch.long) * d_mlp + unit
        fc_w_val = steepness * r_dir
        fc_b_idx = torch.tensor([unit], dtype=torch.long)
        fc_b_val = torch.tensor([-steepness * theta], dtype=torch.float32)
        proj_w_idx = unit * d_model + torch.arange(d_model, dtype=torch.long)
        proj_w_val = gain * w_dir

        desc = description or f"L{layer} dormant MLP unit {unit} concept gate (gain={gain:.2f}, theta={theta:.3f})"
        self.staged.stage_entries(f"{prefix}.c_fc.weight", fc_w_idx, fc_w_val, edited_layer=layer, edit_type="dormant_neuron_gate")
        self.staged.stage_entries(f"{prefix}.c_fc.bias", fc_b_idx, fc_b_val, edited_layer=layer, edit_type="dormant_neuron_gate")
        self.staged.stage_entries(
            f"{prefix}.c_proj.weight",
            proj_w_idx,
            proj_w_val,
            write_vec=proj_w_val,
            edited_layer=layer,
            edit_type="dormant_neuron_gate",
            effective_dof=int(2 * d_model + 1),
            description=desc,
        )
        self._pending_unit = (layer, unit)

        return {
            "layer": layer,
            "unit": unit,
            "theta": round(theta, 4),
            "pos_proj_mean": round(float(proj_pos.mean().item()), 4),
            "neg_proj_mean": round(float(proj_neg.mean().item()), 4),
            "bg_proj_p95": round(bg_q, 4),
            "practice_fire_rate_pos": round(float((proj_pos > theta).float().mean().item()), 4),
            "practice_fire_rate_neg": round(float((proj_neg > theta).float().mean().item()), 4),
            "bg_fire_rate": round(float((proj_bg > theta).float().mean().item()), 4),
            "entries_changed": self.staged.num_entries_changed,
        }

    def mark_last_unit_used(self) -> None:
        pending = getattr(self, "_pending_unit", None)
        if pending is not None:
            L, u = pending
            self.used_mlp_units.setdefault(L, set()).add(u)
            self._pending_unit = None

    @torch.no_grad()
    def stage_sae_guided_neuron_gate(
        self,
        layer: int,
        sae_feature_dir: torch.Tensor,
        pos_prompts: List[str],
        neg_prompts: List[str],
        target_token_ids: List[int],
        suppress_token_ids: List[int],
        gain: float = 18.0,
        steepness: float = 8.0,
        margin: float = 0.25,
    ) -> Dict[str, object]:
        """Backward-compatible single-token unembedding neuron gate (used by legacy run_experiment.py)."""
        W_U = self.model.lm_head.weight.detach().float().cpu()
        tgt_vec = F.normalize(W_U[target_token_ids].mean(dim=0), dim=-1)
        sup_vec = (
            F.normalize(W_U[suppress_token_ids].mean(dim=0), dim=-1)
            if suppress_token_ids
            else torch.zeros_like(tgt_vec)
        )
        write_dir = F.normalize(tgt_vec - 0.6 * sup_vec, dim=-1)
        pos_spans = [max(len(self.tokenizer.encode(p, add_special_tokens=False)) - 1, 0) for p in pos_prompts]
        neg_spans = [max(len(self.tokenizer.encode(p, add_special_tokens=False)) - 1, 0) for p in neg_prompts]
        return self.stage_sae_gated_concept_edit(
            layer=layer,
            read_dir=sae_feature_dir,
            write_dir=write_dir,
            pos_texts=pos_prompts,
            pos_spans=pos_spans,
            neg_texts=neg_prompts,
            neg_spans=neg_spans,
            bg_texts=neg_prompts,
            gain=gain,
            steepness=steepness,
            margin=margin,
        )
