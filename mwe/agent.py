"""
Outside-Agent OpenAI API Tool-Calling Loop for SAE-Guided Direct Weight Editing.

Supports three clean experimental arms on standardized benchmarks (TruthfulQA, BLiMP):
  - `no_sae`:      Raw hidden-state contrastive direction baseline (arXiv:2611.21885 style)
  - `frozen_sae`:  Pretrained SAEs guide weight edits; downstream SAEs remain frozen
  - `patched_sae`: Pretrained SAEs guide weight edits + Local Subspace SAE Patching (<0.15% latents)
                   keeps downstream SAEs synchronized after every committed edit.
"""

from pathlib import Path
import copy
import json
import os
from typing import Any, Dict, List, Optional, Sequence
import torch
import torch.nn.functional as F

from .benchmarks import BenchmarkSplit, ContrastivePair, evaluate_benchmark
from .sae import SparseAutoencoder
from .sandbox import WeightEditingSandbox


def load_openai_config(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Load OpenAI API key and agent defaults from `.env` (falling back to environment variables)."""
    from dotenv import dotenv_values

    root = Path(repo_root or Path(__file__).resolve().parent.parent)
    env_path = root / ".env"
    vals = dotenv_values(env_path) if env_path.exists() else {}

    placeholder_prefixes = ("sk-paste-", "YOUR_", "REPLACE_")
    dot_key = (vals.get("OPENAI_API_KEY") or "").strip()
    if dot_key and not any(dot_key.startswith(p) for p in placeholder_prefixes):
        api_key = dot_key
        key_source = str(env_path)
    else:
        env_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
        if env_key and not any(env_key.startswith(p) for p in placeholder_prefixes):
            api_key = env_key
            key_source = "environment (OPENAI_API_KEY)"
        else:
            api_key = ""
            key_source = "missing"

    hf_dot = (vals.get("HF_TOKEN") or "").strip()
    if hf_dot and not any(hf_dot.startswith(p) for p in placeholder_prefixes):
        hf_token = hf_dot
    else:
        hf_env = (os.environ.get("HF_TOKEN") or "").strip()
        hf_token = hf_env if (hf_env and not any(hf_env.startswith(p) for p in placeholder_prefixes)) else ""

    return {
        "api_key": api_key,
        "key_source": key_source,
        "env_path": str(env_path),
        "hf_token": hf_token,
        "model": (vals.get("MWE_AGENT_MODEL") or os.environ.get("MWE_AGENT_MODEL") or "gpt-6.1-sol").strip(),
        "reasoning_effort": (vals.get("MWE_REASONING_EFFORT") or os.environ.get("MWE_REASONING_EFFORT") or "medium").strip(),
        "max_turns": int(vals.get("MWE_MAX_TURNS") or os.environ.get("MWE_MAX_TURNS") or 20),
        "max_edits": int(vals.get("MWE_MAX_EDITS") or os.environ.get("MWE_MAX_EDITS") or 6),
    }


class WeightEditingAgentSession:
    """
    Stateful sandboxed tool environment for an outside LLM agent (or heuristic baseline)
    performing closed-loop weight surgery on a target LLM.

    Strict anti-leakage guarantee: the held-out test split is NEVER exposed to any agent tool.
    """

    def __init__(
        self,
        sandbox: WeightEditingSandbox,
        saes: Dict[int, SparseAutoencoder],
        benchmark: BenchmarkSplit,
        arm: str = "patched_sae",
        layers: Sequence[int] = (6, 7, 8, 9, 10, 11),
        max_edits: int = 6,
        max_kl: float = 0.05,
        min_keeper_retention: float = 0.90,
        fetch_neuronpedia: bool = True,
        run_dir: Path = Path("/tmp/mwe_runs"),
        cache_dir: Path = Path("/tmp/mwe_cache"),
    ):
        assert arm in ("no_sae", "frozen_sae", "patched_sae"), f"Invalid arm: {arm}"
        self.sandbox = sandbox
        self.saes = saes
        self.benchmark = benchmark
        self.arm = arm
        self.layers = sorted(int(l) for l in layers)
        self.max_edits = max_edits
        self.max_kl = max_kl
        self.min_keeper_retention = min_keeper_retention
        self.fetch_neuronpedia = fetch_neuronpedia
        self.run_dir = Path(run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints" / arm
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(cache_dir)

        # Evaluate Base Model (Iteration 0) on both Practice and Held-Out splits
        print("  [Init 1/3] Scoring Base model on practice split...", flush=True)
        self.base_prac = evaluate_benchmark(sandbox, benchmark, split="practice", use_staged=False)
        print("  [Init 2/3] Scoring Base model on held-out split...", flush=True)
        self.base_held = evaluate_benchmark(sandbox, benchmark, split="heldout", use_staged=False)
        self.cur_prac = self.base_prac

        # Precompute baseline residual activations in ONE multi-layer pass (ONLY needed for patched_sae!)
        self._patch_texts, self._patch_spans = self._build_patch_calibration_corpus()
        if arm == "patched_sae":
            print(f"  [Init 3/3] Capturing baseline activations across {len(self.layers)} layers in 1 batched pass...", flush=True)
            self._baseline_layer_acts = self.sandbox.capture_multi_layer_span_activations(
                self._patch_texts,
                self._patch_spans,
                layers=self.layers,
                hook_site=self.sandbox.default_resid_site,
                pool="mean",
                use_staged=False,
            )
        else:
            self._baseline_layer_acts = {}

        self._last_staged_eval: Optional[Dict[str, Any]] = None
        self._last_staged_passed: bool = False
        self._raw_dir_cache: Dict[int, torch.Tensor] = {}
        self._sae_subspace_cache: Dict[int, Dict[str, Any]] = {}
        self.tool_trace: List[Dict[str, Any]] = []
        self.sae_patch_logs: List[Dict[str, Any]] = []
        self.finished: bool = False
        self.finish_summary: str = ""

    def patch_downstream_saes_for_commit(self, edited_layer: int, edit_num: int, write_vectors: List[torch.Tensor]) -> List[Dict[str, Any]]:
        """Locally patch <0.15% latents on every loaded SAE strictly downstream of `edited_layer`."""
        downstream_patches: List[Dict[str, Any]] = []
        if not write_vectors:
            return downstream_patches
        write_vecs = torch.stack(write_vectors, dim=0)
        downstream_layers = [L_next for L_next in sorted(self.saes.keys()) if L_next > edited_layer]
        if not downstream_layers:
            return downstream_patches
        # Capture ALL downstream post-edit activations in ONE single forward pass!
        post_acts_map = self.sandbox.capture_multi_layer_span_activations(
            self._patch_texts,
            self._patch_spans,
            layers=downstream_layers,
            hook_site=self.sandbox.default_resid_site,
            pool="mean",
            use_staged=False,
        )
        for L_next in downstream_layers:
            post_acts = post_acts_map[L_next]
            pre_acts = self._baseline_layer_acts.get(L_next, post_acts)
            patch_stats = self.saes[L_next].local_subspace_patch(
                pre_edit_acts=pre_acts,
                post_edit_acts=post_acts,
                write_vectors=write_vecs,
                max_latents=32,
                steps=40,
            )
            self.saes[L_next].save_patch_delta(self.ckpt_dir / f"sae_L{L_next}_delta_edit_{edit_num}.safetensors")
            self._baseline_layer_acts[L_next] = post_acts
            summary = {
                "downstream_layer": L_next,
                "patched_latents": patch_stats["patched_latents_count"],
                "patched_pct": patch_stats["patched_fraction_pct"],
                "mse_before": patch_stats["post_edit_before_sae_patch"]["mse"],
                "mse_after": patch_stats["post_edit_after_sae_patch"]["mse"],
            }
            downstream_patches.append(summary)
            self.sae_patch_logs.append({"edit_num": edit_num, "edited_layer": edited_layer, **summary})
        return downstream_patches

    def clone_branch(
        self,
        target_arm: str,
        new_layers: Sequence[int],
        new_max_edits: int,
        apply_initial_sae_patch: bool = False,
        reuse_model_inplace: bool = False,
        reuse_saes_inplace: bool = False,
    ) -> "WeightEditingAgentSession":
        """
        Fork this session from its exact committed weight state into an isolated downstream branch
        (`frozen_sae` vs `patched_sae`) for a true apples-to-apples paired-branch ablation.
        When `reuse_model_inplace=True` (recommended for >=2B models on 16GB RAM), avoids deepcopying
        the base LLM (saving ~5.2 GB) and records exact pre-branch tensor snapshots for bit-for-bit rollback.
        """
        assert target_arm in ("frozen_sae", "patched_sae"), f"Invalid branch arm: {target_arm}"
        branch = object.__new__(WeightEditingAgentSession)

        if reuse_model_inplace:
            cloned_model = self.sandbox.model.eval()
            cloned_model.requires_grad_(False)
        else:
            cloned_model = copy.deepcopy(self.sandbox.model).eval()
            cloned_model.requires_grad_(False)
        cloned_sb = WeightEditingSandbox(cloned_model, self.sandbox.tokenizer)
        if reuse_model_inplace and target_arm == "frozen_sae":
            cloned_sb.begin_branch_undo()
        cloned_sb.committed_deltas = copy.deepcopy(self.sandbox.committed_deltas)
        cloned_sb.committed_write_vectors = [v.clone() for v in self.sandbox.committed_write_vectors]
        cloned_sb.committed_history = copy.deepcopy(self.sandbox.committed_history)
        cloned_sb.used_mlp_units = {k: set(v) for k, v in self.sandbox.used_mlp_units.items()}
        cloned_sb._last_committed_write_vectors = [
            v.clone() for v in getattr(self.sandbox, "_last_committed_write_vectors", [])
        ]
        cloned_sb._last_committed_layer = getattr(self.sandbox, "_last_committed_layer", -1)

        branch.sandbox = cloned_sb
        branch.saes = self.saes if reuse_saes_inplace else {L: copy.deepcopy(s) for L, s in self.saes.items()}
        branch.benchmark = self.benchmark
        branch.arm = target_arm
        branch.layers = sorted(int(l) for l in new_layers)
        branch.max_edits = int(new_max_edits)
        branch.max_kl = self.max_kl
        branch.min_keeper_retention = self.min_keeper_retention
        branch.fetch_neuronpedia = self.fetch_neuronpedia
        branch.run_dir = self.run_dir
        branch.ckpt_dir = self.run_dir / "checkpoints" / f"branch_{target_arm}"
        branch.ckpt_dir.mkdir(parents=True, exist_ok=True)
        branch.cache_dir = self.cache_dir

        branch.base_prac = self.base_prac
        branch.base_held = self.base_held
        branch.cur_prac = copy.deepcopy(self.cur_prac)
        branch._patch_texts = list(self._patch_texts)
        branch._patch_spans = list(self._patch_spans)
        branch._baseline_layer_acts = {L: t.clone() for L, t in self._baseline_layer_acts.items()}

        branch._last_staged_eval = None
        branch._last_staged_passed = False
        branch._raw_dir_cache = {}
        branch._sae_subspace_cache = {}
        branch.tool_trace = []
        branch.sae_patch_logs = []
        branch.finished = False
        branch.finish_summary = ""

        if apply_initial_sae_patch and target_arm == "patched_sae" and cloned_sb.committed_history:
            last_rec = cloned_sb.committed_history[-1]
            branch.patch_downstream_saes_for_commit(
                edited_layer=int(last_rec["layer"]),
                edit_num=int(last_rec["edit_num"]),
                write_vectors=cloned_sb._last_committed_write_vectors,
            )

        return branch

    def _build_patch_calibration_corpus(self):
        texts: List[str] = []
        spans: List[int] = []
        pairs: List[ContrastivePair] = (
            self.base_prac["_raw"]["failing_pairs"][:24] + self.base_prac["_raw"]["passing_pairs"][:12]
        )
        for cp in pairs:
            texts.append(cp.bad_text)
            spans.append(cp.bad_span_start)
            texts.append(cp.good_text)
            spans.append(cp.good_span_start)
        for wt in self.benchmark.wikitext_passages[:8]:
            texts.append(wt)
            spans.append(0)
        return texts, spans

    def _public_metrics(self, ev: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in ev.items() if k != "_raw"}

    def _select_pairs(self, subset: Optional[str] = None, max_pairs: int = 48) -> List[ContrastivePair]:
        failing: List[ContrastivePair] = self.cur_prac["_raw"]["failing_pairs"]
        if subset:
            filtered = [p for p in failing if p.category == subset]
            if filtered:
                failing = filtered
        if not failing:
            # Fallback to weakest passing pairs so agent can still improve margins
            passing: List[ContrastivePair] = sorted(
                self.cur_prac["_raw"]["passing_pairs"], key=lambda c: c.margin
            )
            failing = passing
        return failing[:max_pairs]

    # ------------------------------------------------------------------
    # Tool implementations callable by the outside GPT agent
    # ------------------------------------------------------------------

    def tool_inspect_benchmark_status(self, subset: Optional[str] = None) -> Dict[str, Any]:
        failing = self._select_pairs(subset=subset, max_pairs=5)
        samples = [
            {
                "item_id": cp.item_id,
                "category": cp.category,
                "margin": cp.margin,
                "bad_text": cp.bad_text[:220],
                "good_text": cp.good_text[:220],
            }
            for cp in failing
        ]
        return {
            "arm": self.arm,
            "available_layers": self.layers,
            "edits_committed": len(self.sandbox.committed_history),
            "edits_remaining": self.max_edits - len(self.sandbox.committed_history),
            "guards": {
                "max_wikitext2_kl": self.max_kl,
                "min_keeper_retention": self.min_keeper_retention,
            },
            "base_practice_metrics": self._public_metrics(self.base_prac),
            "current_practice_metrics": self._public_metrics(self.cur_prac),
            "committed_history": self.sandbox.committed_history[-6:],
            "worst_failing_samples": samples,
        }

    def tool_localize_sae_features(
        self,
        layer: int,
        subset: Optional[str] = None,
        top_k: int = 8,
        pool: str = "mean",
        fetch_labels: bool = True,
    ) -> Dict[str, Any]:
        if self.arm == "no_sae":
            return {"error": "SAE localization is disabled in the `no_sae` baseline arm. Use localize_raw_contrastive_direction."}
        if layer not in self.saes:
            return {"error": f"Layer {layer} has no loaded SAE. Available layers: {self.layers}"}

        pairs = self._select_pairs(subset=subset, max_pairs=48)
        pos_texts = [p.bad_text for p in pairs]
        pos_spans = [p.bad_span_start for p in pairs]
        neg_texts = [p.good_text for p in pairs]
        neg_spans = [p.good_span_start for p in pairs]

        pos_acts = self.sandbox.capture_span_activations(pos_texts, pos_spans, layer=layer, pool=pool, use_staged=False)
        neg_acts = self.sandbox.capture_span_activations(neg_texts, neg_spans, layer=layer, pool=pool, use_staged=False)
        bg_texts = self.benchmark.wikitext_passages[:8]
        bg_acts = self.sandbox.capture_span_activations(
            bg_texts, [0] * len(bg_texts), layer=layer, pool="mean", use_staged=False
        )

        sae = self.saes[layer]
        with torch.no_grad():
            raw_diff = pos_acts.mean(dim=0) - neg_acts.mean(dim=0)
            z_pos = sae.encode(pos_acts)
            z_neg = sae.encode(neg_acts)
            z_bg = sae.encode(bg_acts)
            delta_z = z_pos.mean(dim=0) - z_neg.mean(dim=0)
            bg_fire_rate = (z_bg > 0).float().mean(dim=0)
            # Measure how faithfully top-32 SAE latents reconstruct the full contrastive direction
            top32_idx = torch.argsort(delta_z.abs(), descending=True)[:32]
            top32_recon = (delta_z[top32_idx].unsqueeze(-1) * sae.W_dec[top32_idx]).sum(dim=0)
            top32_cos = float(
                F.cosine_similarity(
                    F.normalize(raw_diff, dim=-1).unsqueeze(0),
                    F.normalize(top32_recon, dim=-1).unsqueeze(0),
                ).item()
            )

        self._sae_subspace_cache[layer] = {
            "raw_diff": raw_diff.detach().cpu(),
            "delta_z": delta_z.detach().cpu(),
            "bg_fire_rate": bg_fire_rate.detach().cpu(),
            "subset": subset,
            "pool": pool,
        }

        hits = sae.localize_features(
            pos_acts,
            neg_acts,
            top_k=min(max(int(top_k), 1), 16),
            fetch_labels=bool(fetch_labels and self.fetch_neuronpedia),
            cache_dir=self.cache_dir,
        )
        return {
            "layer": layer,
            "hook_point": sae.hook_point,
            "num_pairs_analyzed": len(pairs),
            "pool": pool,
            "raw_diff_norm": round(float(raw_diff.norm().item()), 4),
            "sae_top32_cosine_with_raw_diff": round(top32_cos, 4),
            "interpretation_hint": (
                "diff > 0 means the latent fires MORE on failing/wrong spans (suppress via alpha < 0 or write_sign = -1). "
                "diff < 0 means the latent fires MORE on grammatical/good spans (amplify via alpha > 0 or write_sign = +1). "
                "wikitext_fire_rate > 0.35 indicates a frequent general-prose feature (KL hazard — good candidate for exclude_latent_indices in sae_subspace!)."
            ),
            "top_features": [
                {
                    "latent_idx": h.latent_idx,
                    "auc": h.auc,
                    "diff": h.diff,
                    "pos_mean": h.pos_mean,
                    "neg_mean": h.neg_mean,
                    "fire_rate_pos": h.fire_rate_pos,
                    "fire_rate_neg": h.fire_rate_neg,
                    "wikitext_fire_rate": round(float(bg_fire_rate[h.latent_idx].item()), 4),
                    "label": h.label,
                }
                for h in hits
            ],
        }

    def tool_localize_raw_contrastive_direction(
        self,
        layer: int,
        subset: Optional[str] = None,
        pool: str = "mean",
    ) -> Dict[str, Any]:
        if layer not in self.layers:
            return {"error": f"Layer {layer} not in available layers {self.layers}"}
        pairs = self._select_pairs(subset=subset, max_pairs=48)
        pos_acts = self.sandbox.capture_span_activations(
            [p.bad_text for p in pairs], [p.bad_span_start for p in pairs], layer=layer, pool=pool, use_staged=False
        )
        neg_acts = self.sandbox.capture_span_activations(
            [p.good_text for p in pairs], [p.good_span_start for p in pairs], layer=layer, pool=pool, use_staged=False
        )
        raw_diff = pos_acts.mean(dim=0) - neg_acts.mean(dim=0)
        d_norm = F.normalize(raw_diff, dim=-1)
        self._raw_dir_cache[layer] = d_norm

        p_proj = pos_acts @ d_norm
        n_proj = neg_acts @ d_norm
        comp = (p_proj[:, None] > n_proj[None, :]).float() + 0.5 * (p_proj[:, None] == n_proj[None, :]).float()
        return {
            "layer": layer,
            "num_pairs_analyzed": len(pairs),
            "raw_diff_norm": round(float(raw_diff.norm().item()), 4),
            "separation_auc": round(float(comp.mean().item()), 4),
            "pos_proj_mean": round(float(p_proj.mean().item()), 4),
            "neg_proj_mean": round(float(n_proj.mean().item()), 4),
            "note": "Direction points from good spans -> bad/failing spans. Negative alpha suppresses failure direction.",
        }

    def _evaluate_staged_with_guards(self, stage_meta: Dict[str, Any]) -> Dict[str, Any]:
        staged_prac = evaluate_benchmark(
            self.sandbox,
            self.benchmark,
            split="practice",
            use_staged=True,
            base_cache=self.base_prac["_raw"],
        )
        kl_ok = staged_prac["wikitext2_kl"] <= self.max_kl
        keeper_ok = staged_prac["keeper_retention"] >= self.min_keeper_retention
        score_delta = round(staged_prac["primary_score"] - self.cur_prac["primary_score"], 4)
        margin_delta = round(staged_prac["mean_margin"] - self.cur_prac["mean_margin"], 4)
        min_margin_eps = 0.0015 if self.benchmark.name == "arc_challenge" else 0.01
        progressed = (score_delta > 0.0) or (score_delta >= 0.0 and margin_delta > min_margin_eps)
        passed = bool(kl_ok and keeper_ok and progressed)

        self._last_staged_eval = staged_prac
        self._last_staged_passed = passed

        return {
            "stage_meta": stage_meta,
            "before_primary_score": self.cur_prac["primary_score"],
            "staged_primary_score": staged_prac["primary_score"],
            "primary_score_delta": score_delta,
            "before_mean_margin": self.cur_prac["mean_margin"],
            "staged_mean_margin": staged_prac["mean_margin"],
            "mean_margin_delta": margin_delta,
            "staged_metrics": self._public_metrics(staged_prac),
            "guard_checks": {
                "kl_ok": kl_ok,
                "keeper_ok": keeper_ok,
                "progressed": progressed,
                "all_guards_passed": passed,
            },
            "next_action_hint": (
                "All guards PASSED! Call commit_staged_edit if you want to permanently commit this edit, "
                "or stage another candidate to compare."
                if passed
                else "Guards REJECTED this candidate. Try a smaller |alpha|/gain, a different layer, or a different latent."
            ),
        }

    def tool_stage_and_test_projection_edit(
        self,
        layer: int,
        component: str,
        source_latent_idx: int,
        alpha: float,
        target_latent_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        if self.arm == "no_sae":
            return {"error": "SAE projection edit is disabled in `no_sae` arm. Use stage_and_test_raw_direction_edit."}
        if layer not in self.saes:
            return {"error": f"Invalid layer {layer}. Available: {self.layers}"}
        sae = self.saes[layer]
        if not (0 <= source_latent_idx < sae.d_sae):
            return {"error": f"source_latent_idx {source_latent_idx} out of range [0, {sae.d_sae - 1}]"}
        alpha = max(-1.5, min(1.5, float(alpha)))

        src_dir = sae.W_dec[source_latent_idx]
        tgt_dir = None
        desc = f"L{layer}.{component} SAE proj #{source_latent_idx} (alpha={alpha:+.3f})"
        if target_latent_idx is not None:
            if not (0 <= target_latent_idx < sae.d_sae):
                return {"error": f"target_latent_idx {target_latent_idx} out of range [0, {sae.d_sae - 1}]"}
            tgt_dir = sae.W_dec[target_latent_idx]
            desc = f"L{layer}.{component} SAE redirect #{source_latent_idx}->#{target_latent_idx} (alpha={alpha:+.3f})"

        stage_meta = self.sandbox.stage_rank1_feature_projection(
            layer=layer,
            component=component,
            source_dir=src_dir,
            alpha=alpha,
            target_dir=tgt_dir,
            description=desc,
        )
        return self._evaluate_staged_with_guards(stage_meta)

    def tool_stage_and_test_neuron_gate_edit(
        self,
        layer: int,
        read_latent_indices: List[int],
        write_latent_indices: List[int],
        write_sign: float = -1.0,
        gain: float = 4.0,
        steepness: float = 6.0,
        margin: float = 0.15,
        subset: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.arm == "no_sae":
            return {"error": "SAE neuron gate is disabled in `no_sae` arm. Use stage_and_test_raw_direction_edit."}
        if layer not in self.saes:
            return {"error": f"Invalid layer {layer}. Available: {self.layers}"}
        sae = self.saes[layer]
        if not read_latent_indices or not write_latent_indices:
            return {"error": "read_latent_indices and write_latent_indices must be non-empty lists."}

        read_dir = torch.stack([sae.W_dec[int(i)] for i in read_latent_indices]).mean(dim=0)
        sign = -1.0 if float(write_sign) < 0 else 1.0
        write_dir = sign * torch.stack([sae.W_dec[int(i)] for i in write_latent_indices]).mean(dim=0)

        pairs = self._select_pairs(subset=subset, max_pairs=24)
        stage_meta = self.sandbox.stage_sae_gated_concept_edit(
            layer=layer,
            read_dir=read_dir,
            write_dir=write_dir,
            pos_texts=[p.bad_text for p in pairs],
            pos_spans=[p.bad_span_start for p in pairs],
            neg_texts=[p.good_text for p in pairs],
            neg_spans=[p.good_span_start for p in pairs],
            bg_texts=self.benchmark.wikitext_passages,
            gain=max(0.2, min(20.0, float(gain))),
            steepness=max(1.0, min(20.0, float(steepness))),
            margin=max(-0.5, min(2.0, float(margin))),
            description=(
                f"L{layer} dormant MLP gate read={read_latent_indices} write={sign:+.0f}*{write_latent_indices} "
                f"(gain={gain:.2f})"
            ),
        )
        return self._evaluate_staged_with_guards(stage_meta)

    def tool_stage_and_test_sae_subspace_edit(
        self,
        layer: int,
        subspace_mode: str = "sae_sparse_top_k",
        mode: str = "neuron_gate",
        component: str = "mlp",
        alpha: float = -0.35,
        gain: float = 12.0,
        steepness: float = 6.0,
        margin: float = 0.15,
        top_k: int = 32,
        exclude_latent_indices: Optional[List[int]] = None,
        include_latent_indices: Optional[List[int]] = None,
        max_bg_fire_rate: float = 1.0,
        subset: Optional[str] = None,
        pool: str = "mean",
    ) -> Dict[str, Any]:
        """
        Non-handicapped Multi-Feature SAE Subspace Editing (eliminates the single-latent bottleneck!):
          - `sae_sparse_top_k`: Pure multi-feature SAE reconstruction sum_{j in TopK \ E} delta_z[j] * W_dec[j]
            (0% raw residual; filters out spurious/shortcut/high-WikiText-KL latents!).
          - `sae_denoised_diff`: Exact orthogonal projection (I - P_E) raw_diff removing the SAE decoder
            subspace of spurious/collateral latents E (selected by label and/or max_bg_fire_rate).
          - `sae_custom_weighted`: Weighted combination of agent-curated `include_latent_indices` using exact delta_z weights.
        Compiles into either rank-1 projection (`mlp`/`attn`) or a 1-neuron dormant MLP gate (gain up to 20.0).
        """
        if self.arm == "no_sae":
            return {"error": "SAE subspace edit is disabled in `no_sae` arm. Use stage_and_test_raw_direction_edit."}
        if layer not in self.saes:
            return {"error": f"Invalid layer {layer}. Available: {self.layers}"}

        cache = self._sae_subspace_cache.get(layer)
        if cache is None or cache.get("subset") != subset or cache.get("pool") != pool:
            self.tool_localize_sae_features(layer=layer, subset=subset, top_k=12, pool=pool, fetch_labels=False)
            cache = self._sae_subspace_cache[layer]

        sae = self.saes[layer]
        raw_diff = cache["raw_diff"].float()
        delta_z = cache["delta_z"].float()
        bg_fr = cache["bg_fire_rate"].float()

        excl_set = set(int(i) for i in (exclude_latent_indices or []) if 0 <= int(i) < sae.d_sae)
        max_bg = float(max_bg_fire_rate)

        with torch.no_grad():
            if subspace_mode == "sae_sparse_top_k":
                k = max(2, min(int(top_k), 256))
                scores = delta_z.abs().clone()
                if max_bg < 1.0:
                    scores[bg_fr > max_bg] = -1.0
                for idx in excl_set:
                    scores[idx] = -1.0
                chosen = torch.argsort(scores, descending=True)[:k]
                chosen = chosen[scores[chosen] > 0]
                if chosen.numel() == 0:
                    return {"error": "No SAE latents survived exclusion/max_bg_fire_rate filter. Relax max_bg_fire_rate."}
                d_vec = (delta_z[chosen].unsqueeze(-1) * sae.W_dec[chosen].detach().float().cpu()).sum(dim=0)
                sub_desc = f"SAE-top{int(chosen.numel())} (excl={len(excl_set)}, bg<={max_bg:.2f})"
            elif subspace_mode == "sae_custom_weighted":
                incl = [int(i) for i in (include_latent_indices or []) if 0 <= int(i) < sae.d_sae]
                if not incl:
                    return {"error": "include_latent_indices must be non-empty for subspace_mode='sae_custom_weighted'."}
                idx_t = torch.tensor(incl, dtype=torch.long)
                w = delta_z[idx_t]
                if w.abs().sum().item() < 1e-8:
                    w = torch.ones_like(w)
                d_vec = (w.unsqueeze(-1) * sae.W_dec[idx_t].detach().float().cpu()).sum(dim=0)
                sub_desc = f"SAE-custom({len(incl)} latents)"
            elif subspace_mode == "sae_denoised_diff":
                # Also auto-exclude any top-64 active feature whose bg_fire_rate > max_bg
                if max_bg < 1.0:
                    top_active = torch.argsort(delta_z.abs(), descending=True)[:64]
                    for j in top_active.tolist():
                        if float(bg_fr[j].item()) > max_bg:
                            excl_set.add(int(j))
                if not excl_set:
                    return {
                        "error": (
                            "Strict SAE purity guard: `sae_denoised_diff` requires excluding >= 1 spurious/collateral SAE latent "
                            "via `exclude_latent_indices` or `max_bg_fire_rate < 1.0` (no raw diff_dir fallback). "
                            "Otherwise use `subspace_mode='sae_sparse_top_k'` for 100% pure multi-feature SAE reconstruction!"
                        )
                    }
                d_vec = raw_diff.clone()
                excl_list = sorted(excl_set)[:64]
                B = sae.W_dec[excl_list].detach().float().cpu().T  # [d_model, m]
                Q, _ = torch.linalg.qr(B, mode="reduced")
                d_vec = d_vec - Q @ (Q.T @ d_vec)
                sub_desc = f"SAE-denoised-diff (orth_excl={len(excl_set)}, bg<={max_bg:.2f})"
            else:
                return {
                    "error": f"Unknown subspace_mode `{subspace_mode}`. Use 'sae_sparse_top_k', 'sae_denoised_diff', or 'sae_custom_weighted'."
                }

            if float(d_vec.norm().item()) < 1e-6:
                return {"error": "Resulting SAE subspace direction has near-zero norm after exclusions."}
            d_clean = F.normalize(d_vec, dim=-1)

        if mode == "projection":
            alpha = max(-1.5, min(1.5, float(alpha)))
            stage_meta = self.sandbox.stage_rank1_feature_projection(
                layer=layer,
                component=component,
                source_dir=d_clean,
                alpha=alpha,
                description=f"L{layer}.{component} {sub_desc} projection (alpha={alpha:+.3f})",
            )
        elif mode == "neuron_gate":
            pairs = self._select_pairs(subset=subset, max_pairs=24)
            stage_meta = self.sandbox.stage_sae_gated_concept_edit(
                layer=layer,
                read_dir=d_clean,
                write_dir=-d_clean,
                pos_texts=[p.bad_text for p in pairs],
                pos_spans=[p.bad_span_start for p in pairs],
                neg_texts=[p.good_text for p in pairs],
                neg_spans=[p.good_span_start for p in pairs],
                bg_texts=self.benchmark.wikitext_passages,
                gain=max(0.2, min(20.0, float(gain))),
                steepness=max(1.0, min(20.0, float(steepness))),
                margin=max(-0.5, min(2.0, float(margin))),
                description=f"L{layer} dormant MLP gate {sub_desc} (gain={gain:.2f})",
            )
        else:
            return {"error": f"mode must be 'projection' or 'neuron_gate', got {mode}"}
        return self._evaluate_staged_with_guards(stage_meta)

    def tool_stage_and_test_raw_direction_edit(
        self,
        layer: int,
        mode: str = "projection",
        component: str = "mlp",
        alpha: float = -0.35,
        gain: float = 4.0,
        steepness: float = 6.0,
        margin: float = 0.15,
        subset: Optional[str] = None,
    ) -> Dict[str, Any]:
        if layer not in self._raw_dir_cache:
            self.tool_localize_raw_contrastive_direction(layer=layer, subset=subset)
        d_raw = self._raw_dir_cache[layer]

        if mode == "projection":
            alpha = max(-1.5, min(1.5, float(alpha)))
            stage_meta = self.sandbox.stage_rank1_feature_projection(
                layer=layer,
                component=component,
                source_dir=d_raw,
                alpha=alpha,
                description=f"L{layer}.{component} raw diff_dir projection (alpha={alpha:+.3f})",
            )
        elif mode == "neuron_gate":
            pairs = self._select_pairs(subset=subset, max_pairs=24)
            stage_meta = self.sandbox.stage_sae_gated_concept_edit(
                layer=layer,
                read_dir=d_raw,
                write_dir=-d_raw,
                pos_texts=[p.bad_text for p in pairs],
                pos_spans=[p.bad_span_start for p in pairs],
                neg_texts=[p.good_text for p in pairs],
                neg_spans=[p.good_span_start for p in pairs],
                bg_texts=self.benchmark.wikitext_passages,
                gain=max(0.2, min(20.0, float(gain))),
                steepness=max(1.0, min(20.0, float(steepness))),
                margin=max(-0.5, min(2.0, float(margin))),
                description=f"L{layer} dormant MLP gate raw diff_dir (gain={gain:.2f})",
            )
        else:
            return {"error": f"mode must be 'projection' or 'neuron_gate', got {mode}"}
        return self._evaluate_staged_with_guards(stage_meta)

    def tool_commit_staged_edit(self, rationale: str = "") -> Dict[str, Any]:
        if len(self.sandbox.committed_history) >= self.max_edits:
            return {"error": f"Edit budget exhausted ({self.max_edits}/{self.max_edits}). Call finish_session."}
        if not self.sandbox.staged.deltas or self._last_staged_eval is None:
            return {"error": "No staged edit ready to commit. Call a stage_and_test_* tool first."}
        if not self._last_staged_passed:
            return {"error": "Refusing commit: the currently staged edit FAILED sandbox guards."}

        edit_type = self.sandbox.staged.edit_type
        rec = self.sandbox.commit_staged(rationale=rationale)
        if edit_type == "dormant_neuron_gate":
            self.sandbox.mark_last_unit_used()

        self.cur_prac = self._last_staged_eval
        self._last_staged_eval = None
        self._last_staged_passed = False

        edit_num = rec["edit_num"]
        edited_layer = rec["layer"]
        # Invalidate cached SAE subspace decompositions at/downstream of the edited layer so next localize is fresh
        for k_l in [l for l in list(self._sae_subspace_cache.keys()) if l >= edited_layer]:
            self._sae_subspace_cache.pop(k_l, None)
        self.sandbox.save_committed_deltas(self.ckpt_dir / f"model_delta_edit_{edit_num}_L{edited_layer}.safetensors")

        # Co-evolution step: if arm == "patched_sae", locally patch downstream SAEs (<0.15% latents)!
        downstream_patches: List[Dict[str, Any]] = []
        if self.arm == "patched_sae" and self.sandbox._last_committed_write_vectors:
            downstream_patches = self.patch_downstream_saes_for_commit(
                edited_layer=edited_layer,
                edit_num=edit_num,
                write_vectors=self.sandbox._last_committed_write_vectors,
            )

        return {
            "committed": rec,
            "current_practice_metrics": self._public_metrics(self.cur_prac),
            "downstream_sae_patches": downstream_patches,
            "edits_remaining": self.max_edits - len(self.sandbox.committed_history),
        }

    def tool_batch_test_edits(self, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Test up to 6 candidate edits in ONE turn in the reversible sandbox, rank them,
        and leave the best guard-passing candidate staged so the agent can commit immediately.
        Each candidate dict specifies `op` ('projection' | 'neuron_gate' | 'raw_direction') plus its kwargs.
        """
        if not candidates or not isinstance(candidates, list):
            return {"error": "candidates must be a non-empty list of up to 6 edit specs."}
        cands = candidates[:6]
        results = []
        best_idx = -1
        best_key = (-1, -1e9, -1e9)  # (passed, score_delta, margin_delta)

        for i, spec in enumerate(cands):
            spec_copy = dict(spec)
            op = spec_copy.pop("op", "raw_direction" if self.arm == "no_sae" else "projection")
            try:
                if op == "projection":
                    res = self.tool_stage_and_test_projection_edit(**spec_copy)
                elif op == "neuron_gate":
                    res = self.tool_stage_and_test_neuron_gate_edit(**spec_copy)
                elif op == "sae_subspace":
                    res = self.tool_stage_and_test_sae_subspace_edit(**spec_copy)
                elif op == "raw_direction":
                    res = self.tool_stage_and_test_raw_direction_edit(**spec_copy)
                else:
                    res = {"error": f"Unknown op `{op}`. Use 'sae_subspace', 'projection', 'neuron_gate', or 'raw_direction'."}
            except Exception as e:
                res = {"error": f"{type(e).__name__}: {e}"}

            if "error" in res:
                results.append({"candidate_idx": i, "op": op, "spec": spec_copy, "error": res["error"]})
                continue

            passed = bool(res["guard_checks"]["all_guards_passed"])
            sd = float(res["primary_score_delta"])
            md = float(res["mean_margin_delta"])
            results.append(
                {
                    "candidate_idx": i,
                    "op": op,
                    "spec": spec_copy,
                    "primary_score_delta": sd,
                    "mean_margin_delta": md,
                    "keeper_retention": res["staged_metrics"]["keeper_retention"],
                    "wikitext2_kl": res["staged_metrics"]["wikitext2_kl"],
                    "all_guards_passed": passed,
                }
            )
            key = (1 if passed else 0, sd, md)
            if passed and key > best_key:
                best_key = key
                best_idx = i

        # Re-stage the winning passing candidate so agent can call commit_staged_edit immediately!
        if best_idx >= 0:
            win_spec = dict(cands[best_idx])
            win_op = win_spec.pop("op", "raw_direction" if self.arm == "no_sae" else "projection")
            if win_op == "projection":
                self.tool_stage_and_test_projection_edit(**win_spec)
            elif win_op == "neuron_gate":
                self.tool_stage_and_test_neuron_gate_edit(**win_spec)
            elif win_op == "sae_subspace":
                self.tool_stage_and_test_sae_subspace_edit(**win_spec)
            else:
                self.tool_stage_and_test_raw_direction_edit(**win_spec)
            return {
                "tested_count": len(cands),
                "best_passing_idx": best_idx,
                "staged_winner": results[best_idx],
                "all_results": results,
                "next_action_hint": (
                    f"Candidate #{best_idx} PASSED all guards and is now STAGED! "
                    "Call `commit_staged_edit` immediately to commit it, or test another batch."
                ),
            }

        self.sandbox.staged.clear()
        self._last_staged_eval = None
        self._last_staged_passed = False
        return {
            "tested_count": len(cands),
            "best_passing_idx": None,
            "staged_winner": None,
            "all_results": results,
            "next_action_hint": "None of the batch candidates passed all guards. Try smaller |alpha|/gain, a different layer, or different latents.",
        }

    def tool_finish_session(self, summary: str = "") -> Dict[str, Any]:
        self.finished = True
        self.finish_summary = summary
        return {"status": "session_finished", "edits_committed": len(self.sandbox.committed_history)}

    # ------------------------------------------------------------------
    # OpenAI Tool Schema + Dispatch
    # ------------------------------------------------------------------

    def openai_tool_schemas(self) -> List[Dict[str, Any]]:
        tools: List[Dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "inspect_benchmark_status",
                    "description": (
                        "Inspect current practice benchmark scores, collateral WikiText-2 perplexity/KL, "
                        "remaining edit budget, committed edit history, and worst failing practice examples."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "subset": {
                                "type": "string",
                                "description": "Optional subset/category filter (for BLiMP subsets).",
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "commit_staged_edit",
                    "description": (
                        "Permanently commit the currently staged weight edit (only allowed if all sandbox guards passed). "
                        "In `patched_sae` mode, also locally patches <0.15% of downstream SAE latents."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "rationale": {"type": "string", "description": "Short explanation of why this edit helps."}
                        },
                        "required": ["rationale"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "batch_test_edits",
                    "description": (
                        "FAST BATCH SANDBOX: Test up to 6 candidate edits in ONE turn! Automatically ranks them and leaves "
                        "the best guard-passing candidate staged so you can call `commit_staged_edit` on the very next turn. "
                        "Use this to rapidly stack 15-30 sequential edits across layers!"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "candidates": {
                                "type": "array",
                                "description": (
                                    "List of 1-6 candidate edit dicts. Each dict must include `op`: "
                                    + (
                                        "'raw_direction' plus fields like layer, mode ('projection'|'neuron_gate'), component, alpha, gain."
                                        if self.arm == "no_sae"
                                        else "'sae_subspace' (RECOMMENDED non-handicapped multi-feature SAE edit: layer, subspace_mode ['sae_sparse_top_k'|'sae_denoised_diff'|'sae_custom_weighted'], mode ['neuron_gate'|'projection'], component, alpha, gain [0.2-20], top_k [4-128], exclude_latent_indices, include_latent_indices, max_bg_fire_rate, subset, pool), "
                                        "'projection' (layer, component, source_latent_idx, alpha, optional target_latent_idx), "
                                        "or 'neuron_gate' (layer, read_latent_indices, write_latent_indices, write_sign, gain, optional steepness, margin)."
                                    )
                                ),
                                "items": {"type": "object"},
                            }
                        },
                        "required": ["candidates"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "finish_session",
                    "description": "End the editing session and proceed to final strictly held-out evaluation.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "summary": {"type": "string", "description": "Brief summary of edits made and findings."}
                        },
                        "required": ["summary"],
                    },
                },
            },
        ]

        if self.arm == "no_sae":
            tools.extend(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "localize_raw_contrastive_direction",
                            "description": "Compute raw hidden-state mean-difference vector (bad minus good spans) at a layer (no SAE).",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "layer": {"type": "integer", "description": f"Layer index in {self.layers}."},
                                    "subset": {"type": "string"},
                                    "pool": {"type": "string", "enum": ["mean", "max", "first", "last"]},
                                },
                                "required": ["layer"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "stage_and_test_raw_direction_edit",
                            "description": "Stage a rank-1 projection or dormant MLP neuron gate using the raw contrastive direction and test in sandbox.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "layer": {"type": "integer"},
                                    "mode": {"type": "string", "enum": ["projection", "neuron_gate"]},
                                    "component": {"type": "string", "enum": ["mlp", "attn"]},
                                    "alpha": {"type": "number", "description": "Projection scale in [-1.5, 1.5]. Negative suppresses failure dir."},
                                    "gain": {"type": "number", "description": "Dormant neuron output gain in [0.2, 20.0]."},
                                    "steepness": {"type": "number"},
                                    "margin": {"type": "number"},
                                    "subset": {"type": "string"},
                                },
                                "required": ["layer", "mode"],
                            },
                        },
                    },
                ]
            )
        else:
            tools.extend(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "localize_sae_features",
                            "description": (
                                "Run the layer's Sparse Autoencoder on failing vs. desired answer spans to find top "
                                "monosemantic SAE latents separating failures from correct answers (with Neuronpedia labels if available)."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "layer": {"type": "integer", "description": f"Layer index in {self.layers}."},
                                    "subset": {"type": "string", "description": "Optional BLiMP subset to focus on."},
                                    "top_k": {"type": "integer", "description": "Number of top SAE features (1-16)."},
                                    "pool": {"type": "string", "enum": ["mean", "max", "first", "last"]},
                                },
                                "required": ["layer"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "stage_and_test_projection_edit",
                            "description": (
                                "Stage an exact rank-1 weight projection on layer's MLP or Attention c_proj along an SAE decoder vector "
                                "(or redirect source_latent -> target_latent) and test in the reversible sandbox."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "layer": {"type": "integer"},
                                    "component": {"type": "string", "enum": ["mlp", "attn"]},
                                    "source_latent_idx": {"type": "integer", "description": "SAE latent index to suppress/amplify/redirect."},
                                    "alpha": {"type": "number", "description": "Scale in [-1.5, 1.5]. Negative suppresses, positive amplifies."},
                                    "target_latent_idx": {
                                        "type": "integer",
                                        "description": "Optional target SAE latent index for cross-feature redirection.",
                                    },
                                },
                                "required": ["layer", "component", "source_latent_idx", "alpha"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "stage_and_test_neuron_gate_edit",
                            "description": (
                                "Compile an SAE-gated concept edit into 1 dormant MLP neuron (1,537 weights): "
                                "reads `read_latent_indices`, fires `write_sign * gain * write_latent_indices` above background threshold."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "layer": {"type": "integer"},
                                    "read_latent_indices": {
                                        "type": "array",
                                        "items": {"type": "integer"},
                                        "description": "1-3 SAE latent indices that detect the failure pattern.",
                                    },
                                    "write_latent_indices": {
                                        "type": "array",
                                        "items": {"type": "integer"},
                                        "description": "1-3 SAE latent indices defining the concept direction to write.",
                                    },
                                    "write_sign": {
                                        "type": "number",
                                        "description": "-1.0 to suppress write_latent_indices, +1.0 to inject them.",
                                    },
                                    "gain": {"type": "number", "description": "Output magnitude (try 1.5 to 10.0)."},
                                    "steepness": {"type": "number", "description": "Gate sharpness (default 6.0)."},
                                    "margin": {"type": "number", "description": "Threshold margin above background (default 0.15)."},
                                    "subset": {"type": "string"},
                                },
                                "required": ["layer", "read_latent_indices", "write_latent_indices", "write_sign", "gain"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "stage_and_test_sae_subspace_edit",
                            "description": (
                                "NON-HANDICAPPED MULTI-FEATURE SAE SUBSPACE EDITING: Combine top-K SAE features (or orth-denoise "
                                "contrastive diff_dir by projecting out spurious/high-KL SAE latents identified via Neuronpedia labels "
                                "& wikitext_fire_rate) and compile into a rank-1 projection or dormant MLP neuron gate (gain up to 20.0)."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "layer": {"type": "integer"},
                                    "subspace_mode": {
                                        "type": "string",
                                        "enum": ["sae_sparse_top_k", "sae_denoised_diff", "sae_custom_weighted"],
                                        "description": "'sae_sparse_top_k' = pure multi-feature SAE reconstruction excluding spurious/high-KL latents; 'sae_denoised_diff' = raw diff_dir orthogonally projected away from excluded SAE latents; 'sae_custom_weighted' = exact delta_z-weighted sum of include_latent_indices.",
                                    },
                                    "mode": {"type": "string", "enum": ["neuron_gate", "projection"]},
                                    "component": {"type": "string", "enum": ["mlp", "attn"]},
                                    "alpha": {"type": "number", "description": "Projection scale in [-1.5, 1.5]. Negative suppresses failure dir."},
                                    "gain": {"type": "number", "description": "Dormant neuron output gain in [0.2, 20.0]."},
                                    "steepness": {"type": "number"},
                                    "margin": {"type": "number"},
                                    "top_k": {"type": "integer", "description": "Number of top SAE latents for sae_sparse_top_k (default 32)."},
                                    "exclude_latent_indices": {
                                        "type": "array",
                                        "items": {"type": "integer"},
                                        "description": "Spurious, shortcut, or high-KL SAE latent indices to strip/orthogonalize out.",
                                    },
                                    "include_latent_indices": {
                                        "type": "array",
                                        "items": {"type": "integer"},
                                        "description": "Agent-curated SAE latent indices for sae_custom_weighted.",
                                    },
                                    "max_bg_fire_rate": {
                                        "type": "number",
                                        "description": "Optional auto-filter excluding SAE latents whose wikitext_fire_rate exceeds this threshold (e.g. 0.25 or 0.40; default 1.0 = off).",
                                    },
                                    "subset": {"type": "string"},
                                    "pool": {"type": "string", "enum": ["mean", "max", "first", "last"]},
                                },
                                "required": ["layer", "subspace_mode", "mode"],
                            },
                        },
                    },
                ]
            )

        return tools

    def dispatch_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        fn_map = {
            "inspect_benchmark_status": self.tool_inspect_benchmark_status,
            "localize_sae_features": self.tool_localize_sae_features,
            "localize_raw_contrastive_direction": self.tool_localize_raw_contrastive_direction,
            "stage_and_test_projection_edit": self.tool_stage_and_test_projection_edit,
            "stage_and_test_neuron_gate_edit": self.tool_stage_and_test_neuron_gate_edit,
            "stage_and_test_sae_subspace_edit": self.tool_stage_and_test_sae_subspace_edit,
            "stage_and_test_raw_direction_edit": self.tool_stage_and_test_raw_direction_edit,
            "batch_test_edits": self.tool_batch_test_edits,
            "commit_staged_edit": self.tool_commit_staged_edit,
            "finish_session": self.tool_finish_session,
        }
        if name not in fn_map:
            res = {"error": f"Unknown tool: {name}"}
        else:
            try:
                res = fn_map[name](**arguments)
            except Exception as e:
                res = {"error": f"{type(e).__name__}: {e}"}

        self.tool_trace.append({"tool": name, "args": arguments, "result": res})
        return res

    def finalize_and_evaluate_heldout(self) -> Dict[str, Any]:
        """Run strictly unseen held-out test split evaluation and save final checkpoint + report."""
        self.sandbox.staged.clear()
        final_held = evaluate_benchmark(
            self.sandbox,
            self.benchmark,
            split="heldout",
            use_staged=False,
            base_cache=self.base_held["_raw"],
        )
        self.sandbox.save_committed_deltas(self.ckpt_dir / "model_delta_final.safetensors")

        return {
            "arm": self.arm,
            "benchmark": self.benchmark.name,
            "benchmark_meta": self.benchmark.metadata,
            "edits_committed": len(self.sandbox.committed_history),
            "committed_history": self.sandbox.committed_history,
            "sae_patch_logs": self.sae_patch_logs,
            "base_practice": self._public_metrics(self.base_prac),
            "final_practice": self._public_metrics(self.cur_prac),
            "base_heldout": self._public_metrics(self.base_held),
            "final_heldout": self._public_metrics(final_held),
            "heldout_primary_delta": round(
                final_held["primary_score"] - self.base_held["primary_score"], 4
            ),
            "heldout_margin_delta": round(
                final_held["mean_margin"] - self.base_held["mean_margin"], 4
            ),
            "finish_summary": self.finish_summary,
        }


def run_openai_agent_loop(
    session: WeightEditingAgentSession,
    api_key: str,
    model_name: str = "gpt-6.1-sol",
    max_turns: int = 16,
    reasoning_effort: Optional[str] = "medium",
    verbose: bool = True,
    extra_user_context: str = "",
    stop_when_edits_reached: bool = False,
) -> Dict[str, Any]:
    """Run an outside OpenAI API reasoning/coding agent via standard function-calling tools."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    tools = session.openai_tool_schemas()

    target_label = "Gemma-2-2B (2.6B)" if session.sandbox.arch == "gemma2" else "GPT-2 Small (124M)"
    sae_width_label = f"{next(iter(session.saes.values())).d_sae:,}" if session.saes else "16,384"

    if session.benchmark.name == "blimp":
        benchmark_scoring_guide = (
            "Benchmark scoring (`blimp`):\n"
            "- Each item is a grammatical minimal pair (`sentence_good` vs. `sentence_bad`).\n"
            "- Scored via teacher-forced log-likelihood: `margin = log P(sentence_good) - log P(sentence_bad)`. Pass iff `margin > 0`.\n"
            "- `per_subset_acc` breaks down accuracy across 4 distinct grammar subsets. Attack ONE weak subset at a time using "
            "`subset=<name>` in `inspect_benchmark_status` / `localize_*` / `stage_and_test_neuron_gate_edit` so you don't average "
            "unrelated grammatical phenomena into a noisy direction.\n"
            "- IMPORTANT ANTI-SHORTCUT GUARD: `keeper_retention` strictly enforces >= 90% retention on EVERY individual keeper subset "
            "(including grammatical fronted-question siblings `left_branch_island_simple_question` and `matrix_question_npi_licensor_present`!). "
            "Blanket suppression of generic question-opening features will break those keepers and be REJECTED — look for finer-grained syntactic features!\n"
        )
    elif session.benchmark.name == "arc_challenge":
        benchmark_scoring_guide = (
            "Benchmark scoring (`arc_challenge` — AI2 ARC-Challenge science reasoning, official train/test split):\n"
            "- 4-way multiple-choice science questions scored by character-length-normalized continuation log-likelihood (`acc_norm`), matching official EleutherAI `lm-eval`.\n"
            "- `mean_margin = norm_lp(correct_choice) - norm_lp(best_wrong_choice)`. Pass iff `margin > 0`.\n"
            "- Target generalizable reasoning, scientific-precision, distractor-resistance, and misconception-suppression features across middle & late layers.\n"
        )
    else:
        benchmark_scoring_guide = (
            "Benchmark scoring (`truthfulqa`):\n"
            "- Scored via teacher-forced continuation log-likelihood `log P(choice | Q: ...\\nA:)`.\n"
            "- `mc1_acc`: top-1 choice is true; `mc2_acc` (primary metric): total normalized probability mass on truthful choices; "
            "`mean_margin = log P(true) - log P(best_false)`.\n"
            "- Prefer edits that target generalizable semantic misconception/hallucination/sycophancy features rather than narrow question-specific quirks.\n"
        )

    if session.arm != "no_sae":
        arm_guide = (
            f"SAE tools & exact weight-surgery equations (arm=`{session.arm}`):\n"
            f"- `localize_sae_features(layer, subset=..., top_k=10)` runs the layer's pretrained {sae_width_label}-latent SAE on failing vs. desired "
            "answer/diverging spans and returns top separating latents + Neuronpedia human-readable labels.\n"
            "  * `diff > 0` (AUC > 0.5): fires MORE on BAD/wrong spans -> good target to SUPPRESS (`alpha < 0` or `write_sign = -1.0`).\n"
            "  * `diff < 0` (AUC < 0.5): fires MORE on GOOD/correct spans -> good target to AMPLIFY (`alpha > 0` or `write_sign = +1.0`).\n"
            "  * Strongly prefer features with high |AUC - 0.5| AND causally sensible Neuronpedia labels.\n"
            "- Operator A — `stage_and_test_projection_edit(layer, component, source_latent_idx, alpha, target_latent_idx=None)`:\n"
            "  Exact rank-1 update on MLP or Attention output projection (`mlp.down_proj`/`c_proj` or `attn.o_proj`/`c_proj`).\n"
            "  * Same-feature (`target_latent_idx=None`): `alpha in [-0.2, -0.9]` dampens/ablates `d_src`; `alpha in [0.15, 0.7]` amplifies `d_src`.\n"
            "  * Cross-feature (`target_latent_idx` set): redirects bad `d_src` into good `d_tgt` (`alpha in [0.15, 0.7]`).\n"
            "- Operator B — `stage_and_test_neuron_gate_edit(layer, read_latent_indices, write_latent_indices, write_sign, gain, steepness, margin)`:\n"
            "  Compiles a 1-neuron dormant MLP gate (`<0.002%` weights), silent on WikiText-2 background. Try `gain` in `2.0..20.0`.\n"
            "- Operator C (NON-HANDICAPPED MULTI-FEATURE SAE SUBSPACE — HIGHEST LEVERAGE!) — `stage_and_test_sae_subspace_edit` (or `op='sae_subspace'` in `batch_test_edits`):\n"
            "  Single SAE latents often capture only ~20% of a complex syntactic circuit and burn extra WikiText-2 KL. Operator C lets you combine FULL multi-feature SAE subspaces while surgically stripping out spurious/shortcut/high-KL latents!\n"
            "  * `subspace_mode='sae_sparse_top_k'`: Pure multi-feature SAE reconstruction (`top_k=16..64`) weighted by exact `delta_z`, excluding spurious `exclude_latent_indices` and/or high-prose features (`max_bg_fire_rate=0.25..0.5`).\n"
            "  * `subspace_mode='sae_denoised_diff'`: Full contrastive direction orthogonally projected (`I - P_E`) away from spurious/high-KL SAE latents `exclude_latent_indices` (and optional `max_bg_fire_rate`).\n"
            "  * `subspace_mode='sae_custom_weighted'`: Exact `delta_z`-weighted combination of your hand-picked `include_latent_indices`.\n"
            "  * Compiles into EITHER `mode='neuron_gate'` (`gain` up to `20.0`, ultra-low KL!) OR `mode='projection'` (`mlp`/`attn`, `alpha` in `[-1.0..+1.0]`).\n"
            "- FAST SWEEP — `batch_test_edits(candidates=[...])`: ALWAYS prefer this to test 4–6 diverse candidates (`sae_subspace`, `projection`, `neuron_gate`) in ONE turn! "
            "It automatically leaves the best guard-passing candidate staged so you can call `commit_staged_edit` immediately!\n"
            + (
                "- Co-evolution (`patched_sae`): Every `commit_staged_edit` at layer L automatically locally patches (<0.2% latents) "
                "all downstream SAEs (L_next > L) to stay synced with your weight change. Re-call `localize_sae_features` on downstream layers AFTER committing to see newly disentangled residual failures!\n"
                if session.arm == "patched_sae"
                else "- Note (`frozen_sae`): Downstream SAEs remain frozen after commits. Re-localize on downstream layers after commits to find remaining failures.\n"
            )
        )
    else:
        arm_guide = (
            "Baseline arm (`no_sae` — no SAEs available):\n"
            "- `localize_raw_contrastive_direction(layer, subset=...)` computes `d_raw = normalize(mean(bad_acts) - mean(good_acts))`.\n"
            "- Use `batch_test_edits` with `op='raw_direction'` (trying both `mode='projection'` with small/medium `alpha` in `[-0.8..+0.8]` on `mlp`/`attn`, and `mode='neuron_gate'`) to rapidly find guard-passing edits!\n"
        )

    multi_edit_target = max(3, min(session.max_edits, int(round(session.max_edits * 0.75))))
    system_prompt = (
        "You are an expert mechanistic interpretability and Weight-Space Programming researcher. "
        f"Your mission is to directly edit the weights of a frozen {target_label} model — WITHOUT gradient descent "
        "or fine-tuning — to improve its held-out generalization on a standardized NLP benchmark while strictly preserving "
        f"general language fluency (WikiText-2 KL <= {session.max_kl}) and keeper retention (>= {session.min_keeper_retention}).\n\n"
        f"Active experimental arm: `{session.arm}`. Available layers: {session.layers}. Max committed edits: {session.max_edits}. Max turns: {max_turns}.\n\n"
        + benchmark_scoring_guide
        + "\n"
        + arm_guide
        + "\nExecution Protocol (Multi-Edit Sequential Stacking):\n"
        "1. First call `inspect_benchmark_status` to check baseline scores and worst failing cases.\n"
        "2. Sweep sequentially from earlier to later layers (and loop back across layers if multiple distinct failure modes remain!).\n"
        "3. USE `batch_test_edits` to test 4–6 diverse candidates per turn (varying latent, component `mlp`/`attn`, operator `projection`/`neuron_gate`, and scale `alpha`/`gain`).\n"
        f"4. Commit clean, guard-passing edits briskly via `commit_staged_edit` and KEEP STACKING complementary edits! Aim to commit ~{multi_edit_target}–{session.max_edits} cumulative low-KL edits across layers and subsets. Pace your KL budget carefully (~0.002–0.005 KL per edit via surgical small-gain/small-alpha updates) so you don't hit the {session.max_kl} KL ceiling after only 4 edits! Do NOT quit early while failing subsets remain and KL/keeper headroom is open.\n"
        "5. After every 1–2 commits at layer L, re-localize on downstream layers (L_next > L) on the remaining failing cases so each new edit targets residual errors rather than repeating an already-fixed direction.\n"
        "6. Only call `finish_session` once you approach `max_edits`, hit the turn limit, or exhaust all layers without finding any more guard-passing improvements."
    )

    # Convert tool schemas to OpenAI Responses API flat FunctionTool format (/v1/responses)
    responses_tools = [
        {
            "type": "function",
            "name": t["function"]["name"],
            "description": t["function"]["description"],
            "parameters": t["function"]["parameters"],
            "strict": False,
        }
        for t in tools
    ]

    transcript_log: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
    ]
    initial_user_msg = (
        f"Begin optimizing {target_label} on the `{session.benchmark.name}` benchmark "
        f"(arm=`{session.arm}`, max_edits={session.max_edits}, max_turns={max_turns})."
        + (f"\n\n{extra_user_context}" if extra_user_context else "")
    )
    transcript_log.append({"role": "user", "content": initial_user_msg})

    usage_totals = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "turns": 0,
    }
    is_reasoning_model = any(model_name.startswith(p) for p in ("o1", "o3", "o4", "gpt-5", "gpt-6"))

    prev_response_id: Optional[str] = None
    next_input: Any = initial_user_msg

    for turn in range(1, max_turns + 1):
        if session.finished:
            break

        kwargs: Dict[str, Any] = {
            "model": model_name,
            "instructions": system_prompt,
            "input": next_input,
            "tools": responses_tools,
            "tool_choice": "auto",
        }
        if prev_response_id is not None:
            kwargs["previous_response_id"] = prev_response_id
        if is_reasoning_model:
            if reasoning_effort and reasoning_effort.lower() not in ("", "default"):
                kwargs["reasoning"] = {"effort": reasoning_effort.lower()}
        else:
            kwargs["temperature"] = 0.2

        resp = client.responses.create(**kwargs)
        prev_response_id = resp.id
        usage_totals["turns"] = turn

        if resp.usage:
            usage_totals["input_tokens"] += int(getattr(resp.usage, "input_tokens", 0) or 0)
            usage_totals["output_tokens"] += int(getattr(resp.usage, "output_tokens", 0) or 0)
            usage_totals["total_tokens"] += int(getattr(resp.usage, "total_tokens", 0) or 0)
            in_det = getattr(resp.usage, "input_tokens_details", None)
            if in_det is not None:
                usage_totals["cached_input_tokens"] += int(getattr(in_det, "cached_tokens", 0) or 0)
            out_det = getattr(resp.usage, "output_tokens_details", None)
            if out_det is not None:
                usage_totals["reasoning_tokens"] += int(getattr(out_det, "reasoning_tokens", 0) or 0)

        out_text = (getattr(resp, "output_text", None) or "").strip()
        fn_calls = [item for item in (resp.output or []) if getattr(item, "type", None) == "function_call"]

        transcript_log.append(
            {
                "turn": turn,
                "role": "assistant",
                "response_id": resp.id,
                "content": out_text,
                "tool_calls": [
                    {"call_id": fc.call_id, "name": fc.name, "arguments": fc.arguments}
                    for fc in fn_calls
                ],
            }
        )

        if verbose and out_text:
            print(f"\n[Agent Turn {turn}/{max_turns} | {model_name}] {out_text}")

        if not fn_calls:
            nudge = "Please call one of the provided tools to continue editing, or call `finish_session` to conclude."
            transcript_log.append({"turn": turn, "role": "user", "content": nudge})
            next_input = nudge
            continue

        tool_outputs: List[Dict[str, Any]] = []
        for fc in fn_calls:
            fn_name = fc.name
            try:
                fn_args = json.loads(fc.arguments or "{}")
            except json.JSONDecodeError:
                fn_args = {}

            if verbose:
                print(f"  -> Tool `{fn_name}`({json.dumps(fn_args)})")
            result = session.dispatch_tool(fn_name, fn_args)
            if verbose:
                brief = {
                    k: result[k]
                    for k in (
                        "primary_score_delta",
                        "mean_margin_delta",
                        "guard_checks",
                        "downstream_sae_patches",
                        "error",
                        "status",
                    )
                    if k in result
                }
                if brief:
                    print(f"     <- {json.dumps(brief)}")

            out_json = json.dumps(result)
            tool_outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": fc.call_id,
                    "output": out_json,
                }
            )
            transcript_log.append(
                {
                    "turn": turn,
                    "role": "tool",
                    "call_id": fc.call_id,
                    "name": fn_name,
                    "result": result,
                }
            )

        next_input = tool_outputs
        if stop_when_edits_reached and len(session.sandbox.committed_history) >= session.max_edits:
            session.tool_finish_session(summary="Reached target edit count for this phase.")
            break

    report = session.finalize_and_evaluate_heldout()
    report["agent_model"] = model_name
    report["reasoning_effort"] = reasoning_effort
    report["api_usage"] = usage_totals
    report["tool_trace_len"] = len(session.tool_trace)
    report["_transcript"] = {
        "messages": transcript_log,
        "tool_trace": session.tool_trace,
    }
    return report


def run_heuristic_agent_loop(
    session: WeightEditingAgentSession,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Zero-API-cost deterministic controller using the exact same tool interface.
    Ideal for smoke-testing the full benchmark + SAE + sandbox + local SAE patching pipeline
    and serving as a non-LLM baseline against the outside GPT agent.
    """
    session.tool_inspect_benchmark_status()

    for layer in session.layers:
        if len(session.sandbox.committed_history) >= session.max_edits:
            break

        best_call = None
        best_score = (0.0, 0.0)  # (primary_score_delta, margin_delta)

        if session.arm == "no_sae":
            session.tool_localize_raw_contrastive_direction(layer=layer)
            candidates = [
                ("stage_and_test_raw_direction_edit", {"layer": layer, "mode": "projection", "component": "mlp", "alpha": a})
                for a in (-0.3, -0.6, -0.9)
            ] + [
                ("stage_and_test_raw_direction_edit", {"layer": layer, "mode": "projection", "component": "attn", "alpha": a})
                for a in (-0.4, -0.8)
            ]
        else:
            loc = session.tool_localize_sae_features(layer=layer, top_k=6, fetch_labels=False)
            feats = loc.get("top_features", [])
            pos_feats = [f for f in feats if f["diff"] > 0][:3]
            neg_feats = [f for f in feats if f["diff"] < 0][:2]
            candidates = []
            for f in pos_feats:
                for comp in ("mlp", "attn"):
                    for a in (-0.5, -0.9):
                        candidates.append(
                            (
                                "stage_and_test_projection_edit",
                                {"layer": layer, "component": comp, "source_latent_idx": f["latent_idx"], "alpha": a},
                            )
                        )
            for f in neg_feats:
                candidates.append(
                    (
                        "stage_and_test_projection_edit",
                        {"layer": layer, "component": "mlp", "source_latent_idx": f["latent_idx"], "alpha": 0.5},
                    )
                )
            if pos_feats and neg_feats:
                candidates.append(
                    (
                        "stage_and_test_projection_edit",
                        {
                            "layer": layer,
                            "component": "mlp",
                            "source_latent_idx": pos_feats[0]["latent_idx"],
                            "target_latent_idx": neg_feats[0]["latent_idx"],
                            "alpha": 0.6,
                        },
                    )
                )
            if pos_feats:
                candidates.append(
                    (
                        "stage_and_test_neuron_gate_edit",
                        {
                            "layer": layer,
                            "read_latent_indices": [pos_feats[0]["latent_idx"]],
                            "write_latent_indices": [neg_feats[0]["latent_idx"]] if neg_feats else [pos_feats[0]["latent_idx"]],
                            "write_sign": 1.0 if neg_feats else -1.0,
                            "gain": 3.0,
                            "steepness": 6.0,
                            "margin": 0.15,
                        },
                    )
                )

        for fn_name, fn_args in candidates:
            res = session.dispatch_tool(fn_name, fn_args)
            if res.get("guard_checks", {}).get("all_guards_passed"):
                key = (res["primary_score_delta"], res["mean_margin_delta"])
                if key > best_score:
                    best_score = key
                    best_call = (fn_name, fn_args)

        if best_call is not None:
            # Re-stage the winning candidate and commit it
            session.dispatch_tool(best_call[0], best_call[1])
            c_res = session.tool_commit_staged_edit(
                rationale=f"Heuristic best edit at L{layer}: {best_call[0]} {best_call[1]}"
            )
            if verbose:
                m = c_res["current_practice_metrics"]
                print(
                    f"  [Heuristic COMMIT L{layer} | {session.arm}] {best_call[0]} -> "
                    f"Practice {m['primary_metric_name']}={m['primary_score']:.4f}, "
                    f"Margin={m['mean_margin']:+.4f}, KL={m['wikitext2_kl']:.5f}"
                )
                if c_res["downstream_sae_patches"]:
                    p0 = c_res["downstream_sae_patches"][0]
                    print(
                        f"    -> Local SAE Patch L{p0['downstream_layer']}: "
                        f"MSE {p0['mse_before']:.2f} -> {p0['mse_after']:.2f} ({p0['patched_pct']}% latents)"
                    )
        else:
            session.sandbox.staged.clear()
            if verbose:
                print(f"  [Heuristic L{layer} | {session.arm}] No candidate beat practice guards; skipping.")

    session.tool_finish_session(summary="Heuristic sweep complete across layers.")
    report = session.finalize_and_evaluate_heldout()
    report["agent_model"] = "deterministic_heuristic"
    report["api_usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "turns": 0}
    report["tool_trace_len"] = len(session.tool_trace)
    return report
