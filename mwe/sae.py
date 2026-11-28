"""Pretrained SAE loader (GPT-2 ReLU SAEs & Gemma-2-2B JumpReLU Gemma Scope SAEs), feature localizer, Neuronpedia label fetcher, and local dictionary patcher."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import re
import numpy as np
import torch

if ".dev" in torch.__version__:
    torch.__version__ = torch.__version__.split(".dev")[0]
import torch.nn as nn
import torch.nn.functional as F

CACHE_DIR = Path("/tmp/mwe_cache")


@dataclass
class FeatureHit:
    latent_idx: int
    auc: float
    pos_mean: float
    neg_mean: float
    diff: float
    fire_rate_pos: float
    fire_rate_neg: float
    label: str = ""


def fetch_neuronpedia_labels(
    layer: int,
    latent_indices: List[int],
    cache_dir: Optional[Path] = None,
    timeout: float = 2.5,
    model_family: str = "gpt2",
) -> Dict[int, str]:
    """
    Fetch and locally cache human-readable auto-interp descriptions from Neuronpedia:
      - `gpt2`:       gpt2-small / {layer}-res-jb
      - `gemma-2-2b`: gemma-2-2b / {layer}-gemmascope-res-16k
    Fails gracefully offline.
    """
    cdir = Path(cache_dir or CACHE_DIR)
    cdir.mkdir(parents=True, exist_ok=True)
    safe_fam = model_family.replace("/", "_")
    cache_path = cdir / f"neuronpedia_{safe_fam}_L{layer}.json"

    cached: Dict[str, str] = {}
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
        except Exception:
            cached = {}

    out: Dict[int, str] = {}
    missing = [idx for idx in latent_indices if str(idx) not in cached]

    if missing:
        try:
            import requests

            changed = False
            for idx in missing:
                if model_family == "gemma-2-2b":
                    url = f"https://www.neuronpedia.org/api/feature/gemma-2-2b/{layer}-gemmascope-res-16k/{idx}"
                else:
                    url = f"https://www.neuronpedia.org/api/feature/gpt2-small/{layer}-res-jb/{idx}"
                try:
                    resp = requests.get(url, timeout=timeout)
                    if resp.status_code == 200:
                        data = resp.json()
                        exps = data.get("explanations") or []
                        desc = exps[0].get("description", "").strip() if exps else ""
                        cached[str(idx)] = desc or "(no auto-interp label)"
                        changed = True
                    else:
                        cached[str(idx)] = "(label unavailable)"
                except Exception:
                    break
            if changed:
                cache_path.write_text(json.dumps(cached, indent=2))
        except Exception:
            pass

    for idx in latent_indices:
        out[idx] = cached.get(str(idx), "")
    return out


class SparseAutoencoder(nn.Module):
    """
    Pretrained Sparse Autoencoder supporting both:
      - Standard ReLU SAEs (GPT-2 `jbloom`, with pre-encoder b_dec centering)
      - JumpReLU SAEs (Gemma-2-2B `google/gemma-scope-2b-pt-res`, with learned threshold)
    plus local subspace-masked dictionary patching (<0.2% of latents).
    """

    def __init__(
        self,
        W_enc: torch.Tensor,
        b_enc: torch.Tensor,
        W_dec: torch.Tensor,
        b_dec: torch.Tensor,
        hook_point: str = "",
        layer: int = -1,
        threshold: Optional[torch.Tensor] = None,
        use_pre_enc_bias: bool = True,
        model_family: str = "gpt2",
        hook_site: str = "resid_pre",
    ):
        super().__init__()
        # Convention: W_enc: [d_in, d_sae], b_enc: [d_sae], W_dec: [d_sae, d_in], b_dec: [d_in]
        if W_enc.shape[0] > W_enc.shape[1]:
            W_enc = W_enc.T.contiguous()
        if W_dec.shape[0] < W_dec.shape[1]:
            W_dec = W_dec.T.contiguous()
        self.d_in, self.d_sae = W_enc.shape
        self.hook_point = hook_point
        self.layer = layer
        self.use_pre_enc_bias = use_pre_enc_bias
        self.model_family = model_family
        self.hook_site = hook_site

        self.W_enc = nn.Parameter(W_enc.float().clone())
        self.b_enc = nn.Parameter(b_enc.float().clone())
        self.W_dec = nn.Parameter(W_dec.float().clone())
        self.b_dec = nn.Parameter(b_dec.float().clone())
        if threshold is not None:
            self.threshold = nn.Parameter(threshold.float().clone(), requires_grad=False)
        else:
            self.threshold = None

    @classmethod
    def from_pretrained_gpt2(cls, layer: int = 6, cache_dir: Optional[Path] = None) -> "SparseAutoencoder":
        """Load a pretrained GPT-2 Small residual-stream SAE from jbloom/GPT2-Small-SAEs-Reformatted."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        cdir = Path(cache_dir or CACHE_DIR)
        cdir.mkdir(parents=True, exist_ok=True)
        hook = f"blocks.{layer}.hook_resid_pre"

        weights_path = None
        snap_root = cdir / "models--jbloom--GPT2-Small-SAEs-Reformatted" / "snapshots"
        if snap_root.exists():
            for snap in sorted(snap_root.iterdir()):
                cand = snap / hook / "sae_weights.safetensors"
                if cand.exists():
                    weights_path = str(cand)
                    break

        if weights_path is None:
            try:
                weights_path = hf_hub_download(
                    repo_id="jbloom/GPT2-Small-SAEs-Reformatted",
                    filename=f"{hook}/sae_weights.safetensors",
                    cache_dir=str(cdir),
                    local_files_only=True,
                )
            except Exception:
                weights_path = hf_hub_download(
                    repo_id="jbloom/GPT2-Small-SAEs-Reformatted",
                    filename=f"{hook}/sae_weights.safetensors",
                    cache_dir=str(cdir),
                )
        tensors = load_file(weights_path)
        return cls(
            W_enc=tensors["W_enc"],
            b_enc=tensors["b_enc"],
            W_dec=tensors["W_dec"],
            b_dec=tensors["b_dec"],
            hook_point=hook,
            layer=layer,
            threshold=None,
            use_pre_enc_bias=True,
            model_family="gpt2",
            hook_site="resid_pre",
        )

    @classmethod
    def from_pretrained_gemma2(
        cls,
        layer: int = 12,
        width: str = "16k",
        target_l0: int = 100,
        cache_dir: Optional[Path] = None,
        token: Optional[str] = None,
    ) -> "SparseAutoencoder":
        """
        Load a canonical pretrained Gemma-2-2B JumpReLU residual-stream SAE from
        `google/gemma-scope-2b-pt-res` (selecting the `average_l0_*` closest to `target_l0`).
        """
        from huggingface_hub import HfApi, hf_hub_download

        cdir = Path(cache_dir or CACHE_DIR)
        cdir.mkdir(parents=True, exist_ok=True)
        repo_id = "google/gemma-scope-2b-pt-res"
        prefix = f"layer_{layer}/width_{width}/"

        # Fast path: check local cached snapshots first
        npz_path = None
        snap_root = cdir / "models--google--gemma-scope-2b-pt-res" / "snapshots"
        if snap_root.exists():
            local_cands = []
            for snap in sorted(snap_root.iterdir()):
                w_dir = snap / f"layer_{layer}" / f"width_{width}"
                if w_dir.exists():
                    for sub in w_dir.iterdir():
                        cand = sub / "params.npz"
                        if cand.exists():
                            m = re.search(r"average_l0_(\d+)", sub.name)
                            l0_val = int(m.group(1)) if m else 9999
                            local_cands.append((abs(l0_val - target_l0), str(cand)))
            if local_cands:
                local_cands.sort(key=lambda x: x[0])
                npz_path = local_cands[0][1]

        if npz_path is None:
            # Query repo file list (cached in a tiny JSON manifest so we only call list_repo_files once!)
            manifest_path = cdir / "gemma_scope_2b_pt_res_files.json"
            if manifest_path.exists():
                all_files = json.loads(manifest_path.read_text())
            else:
                api = HfApi(token=token or None)
                all_files = [f for f in api.list_repo_files(repo_id) if f.endswith("params.npz")]
                manifest_path.write_text(json.dumps(all_files))

            cands = []
            for f in all_files:
                if f.startswith(prefix):
                    m = re.search(r"average_l0_(\d+)", f)
                    l0_val = int(m.group(1)) if m else 9999
                    cands.append((abs(l0_val - target_l0), f))
            if not cands:
                raise FileNotFoundError(f"No Gemma Scope SAE found for {prefix} in {repo_id}")
            cands.sort(key=lambda x: x[0])
            chosen_file = cands[0][1]
            npz_path = hf_hub_download(repo_id=repo_id, filename=chosen_file, cache_dir=str(cdir), token=token or None)

        npz = np.load(npz_path)
        return cls(
            W_enc=torch.from_numpy(npz["W_enc"]),
            b_enc=torch.from_numpy(npz["b_enc"]),
            W_dec=torch.from_numpy(npz["W_dec"]),
            b_dec=torch.from_numpy(npz["b_dec"]),
            threshold=torch.from_numpy(npz["threshold"]) if "threshold" in npz.files else None,
            hook_point=f"blocks.{layer}.hook_resid_post",
            layer=layer,
            use_pre_enc_bias=False,
            model_family="gemma-2-2b",
            hook_site="resid_post",
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., d_in] -> z: [..., d_sae] (ReLU or JumpReLU activations)."""
        x_in = (x.float() - self.b_dec) if self.use_pre_enc_bias else x.float()
        pre_acts = x_in @ self.W_enc + self.b_enc
        if self.threshold is not None:
            return F.relu(pre_acts) * (pre_acts > self.threshold).float()
        return F.relu(pre_acts)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: [..., d_sae] -> x_hat: [..., d_in]."""
        return z @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    @torch.no_grad()
    def reconstruction_metrics(self, x: torch.Tensor) -> Dict[str, float]:
        x_f = x.float()
        x_hat, z = self.forward(x_f)
        mse = F.mse_loss(x_hat, x_f).item()
        total_var = (x_f - x_f.mean(dim=0, keepdim=True)).pow(2).mean().item()
        fvu = mse / max(total_var, 1e-8)
        cos = F.cosine_similarity(x_hat, x_f, dim=-1).mean().item()
        l0 = (z > 0).float().sum(dim=-1).mean().item()
        return {
            "mse": round(mse, 6),
            "explained_variance": round(1.0 - fvu, 5),
            "cosine_sim": round(cos, 5),
            "mean_l0": round(l0, 2),
        }

    @torch.no_grad()
    def localize_features(
        self,
        pos_acts: torch.Tensor,
        neg_acts: torch.Tensor,
        top_k: int = 8,
        fetch_labels: bool = False,
        cache_dir: Optional[Path] = None,
    ) -> List[FeatureHit]:
        """Find the SAE latents that best separate failure/bad span activations from desired/good span activations."""
        z_pos = self.encode(pos_acts)
        z_neg = self.encode(neg_acts)

        pos_mean = z_pos.mean(dim=0)
        neg_mean = z_neg.mean(dim=0)
        diff = pos_mean - neg_mean

        cand_indices = torch.argsort(diff.abs(), descending=True)[:256].tolist()
        hits: List[FeatureHit] = []
        for idx in cand_indices:
            p = z_pos[:, idx]
            n = z_neg[:, idx]
            comp = (p[:, None] > n[None, :]).float() + 0.5 * (p[:, None] == n[None, :]).float()
            auc = comp.mean().item()
            hits.append(
                FeatureHit(
                    latent_idx=int(idx),
                    auc=round(auc, 4),
                    pos_mean=round(pos_mean[idx].item(), 4),
                    neg_mean=round(neg_mean[idx].item(), 4),
                    diff=round(diff[idx].item(), 4),
                    fire_rate_pos=round((p > 0).float().mean().item(), 4),
                    fire_rate_neg=round((n > 0).float().mean().item(), 4),
                )
            )
        hits.sort(key=lambda h: (abs(h.auc - 0.5), abs(h.diff)), reverse=True)
        top_hits = hits[:top_k]

        if fetch_labels and self.layer >= 0:
            labels = fetch_neuronpedia_labels(
                layer=self.layer,
                latent_indices=[h.latent_idx for h in top_hits],
                cache_dir=cache_dir,
                model_family=self.model_family,
            )
            for h in top_hits:
                h.label = labels.get(h.latent_idx, "")

        return top_hits

    def local_subspace_patch(
        self,
        pre_edit_acts: torch.Tensor,
        post_edit_acts: torch.Tensor,
        write_vectors: torch.Tensor,
        max_latents: int = 32,
        steps: int = 40,
        lr: float = 2e-2,
        l1_coeff: float = 1e-3,
    ) -> Dict[str, object]:
        """
        Locally patch ONLY the small subset of SAE latents affected by the model weight edit.
        99.8%+ of the dictionary remains strictly frozen. Works for both ReLU and JumpReLU SAEs.
        """
        with torch.no_grad():
            before_metrics = self.reconstruction_metrics(post_edit_acts)
            z_pre = self.encode(pre_edit_acts)
            z_post = self.encode(post_edit_acts)
            act_shift = (z_post - z_pre).abs().mean(dim=0)

            wv = write_vectors.float()
            if wv.dim() == 1:
                wv = wv.unsqueeze(0)
            wv_norm = F.normalize(wv, dim=-1)
            enc_norm = F.normalize(self.W_enc.T, dim=-1)
            dec_norm = F.normalize(self.W_dec, dim=-1)
            subspace_score = (
                (enc_norm @ wv_norm.T).abs().max(dim=-1).values
                + (dec_norm @ wv_norm.T).abs().max(dim=-1).values
            )

            x_hat_init, _ = self.forward(post_edit_acts.float())
            residual = post_edit_acts.float() - x_hat_init
            mean_res_dir = F.normalize(residual.mean(dim=0, keepdim=True), dim=-1)
            res_score = (dec_norm @ mean_res_dir.T).abs().squeeze(-1)

            combined = subspace_score + 0.5 * act_shift / (act_shift.max() + 1e-8) + res_score
            selected = torch.argsort(combined, descending=True)[:max_latents].sort().values

            sub_W_enc = self.W_enc[:, selected].clone().detach().requires_grad_(True)
            sub_b_enc = self.b_enc[selected].clone().detach().requires_grad_(True)
            sub_W_dec = self.W_dec[selected, :].clone().detach().requires_grad_(True)
            sub_thresh = self.threshold[selected].clone().detach() if self.threshold is not None else None

            frozen_mask = torch.ones(self.d_sae, dtype=torch.bool, device=self.W_enc.device)
            frozen_mask[selected] = False
            x_in = (post_edit_acts.float() - self.b_dec) if self.use_pre_enc_bias else post_edit_acts.float()
            pre_frozen = x_in @ self.W_enc[:, frozen_mask] + self.b_enc[frozen_mask]
            if self.threshold is not None:
                z_frozen = F.relu(pre_frozen) * (pre_frozen > self.threshold[frozen_mask]).float()
            else:
                z_frozen = F.relu(pre_frozen)
            x_hat_frozen = z_frozen @ self.W_dec[frozen_mask, :] + self.b_dec

        eff_lr = min(lr, 5e-3) if self.threshold is not None else min(lr, 1e-2)
        opt = torch.optim.Adam([sub_W_enc, sub_b_enc, sub_W_dec], lr=eff_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=eff_lr * 0.1)
        target_residual = (post_edit_acts.float() - x_hat_frozen).detach()

        # Strict monotonic MSE guard: track exact best post-normalization parameters and never worsen MSE!
        best_mse = float(before_metrics["mse"])
        best_state = (
            sub_W_enc.detach().clone(),
            sub_b_enc.detach().clone(),
            sub_W_dec.detach().clone(),
        )
        improved = False

        for _ in range(steps):
            opt.zero_grad()
            pre_sub = x_in.detach() @ sub_W_enc + sub_b_enc
            if sub_thresh is not None:
                # Straight-through JumpReLU mask so gradients flow smoothly while preserving sparsity
                z_sub = F.relu(pre_sub) * (pre_sub > sub_thresh).float()
                if (z_sub > 0).sum().item() == 0:
                    z_sub = F.relu(pre_sub)
            else:
                z_sub = F.relu(pre_sub)
            pred_res = z_sub @ sub_W_dec
            mse_loss = F.mse_loss(pred_res, target_residual)
            l1_loss = l1_coeff * z_sub.abs().mean()
            loss = mse_loss + l1_loss
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                sub_W_dec.data = F.normalize(sub_W_dec.data, dim=-1)
                pre_eval = x_in.detach() @ sub_W_enc + sub_b_enc
                if sub_thresh is not None:
                    z_eval = F.relu(pre_eval) * (pre_eval > sub_thresh).float()
                else:
                    z_eval = F.relu(pre_eval)
                eval_mse = float(F.mse_loss(z_eval @ sub_W_dec, target_residual).item())
                if eval_mse < best_mse:
                    best_mse = eval_mse
                    best_state = (
                        sub_W_enc.detach().clone(),
                        sub_b_enc.detach().clone(),
                        sub_W_dec.detach().clone(),
                    )
                    improved = True

        with torch.no_grad():
            if improved:
                self.W_enc[:, selected] = best_state[0]
                self.b_enc[selected] = best_state[1]
                self.W_dec[selected, :] = best_state[2]
            after_metrics = self.reconstruction_metrics(post_edit_acts)
            keeper_metrics = self.reconstruction_metrics(pre_edit_acts)

        self._last_patched_indices = selected.detach().cpu()

        return {
            "hook_point": self.hook_point,
            "total_latents": self.d_sae,
            "patched_latents_count": int(selected.numel()),
            "patched_fraction_pct": round(100.0 * selected.numel() / self.d_sae, 4),
            "patched_latent_indices": selected.tolist()[:12],
            "post_edit_before_sae_patch": before_metrics,
            "post_edit_after_sae_patch": after_metrics,
            "pre_edit_distribution_retention": keeper_metrics,
        }

    def save_patch_delta(self, path: Path) -> None:
        """Save only the locally patched SAE latents to disk as safetensors (leaving base SAE untouched)."""
        from safetensors.torch import save_file

        idx = getattr(self, "_last_patched_indices", torch.tensor([], dtype=torch.long))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {
                "patched_indices": idx,
                "W_enc_cols": self.W_enc[:, idx].detach().cpu().contiguous(),
                "b_enc_vals": self.b_enc[idx].detach().cpu().contiguous(),
                "W_dec_rows": self.W_dec[idx, :].detach().cpu().contiguous(),
            },
            str(path),
        )
