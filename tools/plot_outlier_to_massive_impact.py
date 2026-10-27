#!/usr/bin/env python
"""Zero one BOS o/down outlier at a time; plot impact on residual massive.

For each linear (o, down): one figure with two subplots.
  x = layer id
  subplot1 y = |Δ massive| on sticky residual channels (token 0)
  subplot2 y = that impact / |zeroed outlier|
One curve per outlier rank (1..K) on BOS by |activation|.

Ablation is local: only layer L's chosen linear, BOS, that one channel -> 0.
Impact is measured on residual entering layer L+1 (after L's full block).
For the last layer, use final hidden states.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = Path("/data/share/Llama-3.2-3B")
PROMPTS = [
    "The capital of France is Paris.",
    "Hello world",
    "1 + 1 = 2. Please solve this.",
    "A quick brown fox jumps over the lazy dog. Then it sleeps.",
]


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    sticky = [int(x) for x in args.sticky_channels.split(",") if x.strip()]
    ranks = list(range(1, args.top_k + 1))

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, add_bos_token=False, add_eos_token=False, use_fast=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    model.config.use_cache = False
    n_layers = len(model.model.layers)
    print(f"device={device} layers={n_layers} sticky={sticky} ranks={ranks}", flush=True)

    # ablation control: (site, layer, channel) or None
    abl: dict = {"spec": None}

    def make_lin_hook(site: str, layer_idx: int):
        def pre(_m, inputs):
            spec = abl["spec"]
            if spec is None:
                return
            if spec["site"] != site or spec["layer"] != layer_idx:
                return
            hidden = inputs[0]
            # BOS = token 0
            hidden[:, 0, spec["channel"]] = 0

        return pre

    residual_t0: dict[int, torch.Tensor] = {}
    final_t0: list[torch.Tensor | None] = [None]
    act_bos: dict[tuple[str, int], torch.Tensor] = {}

    def make_res_hook(layer_idx: int):
        def pre(_m, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            residual_t0[layer_idx] = h[0, 0].detach().float().cpu()

        return pre

    def make_act_hook(site: str, layer_idx: int):
        def pre(_m, inputs):
            # capture BOS vector before possible zeroing: register this BEFORE
            # ablation hook so it sees pre-edit values when both fire...
            # PyTorch pre-hooks run in order; we register capture first, then abl.
            act_bos[(site, layer_idx)] = inputs[0][0, 0].detach().float().cpu()

        return pre

    handles = []
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_pre_hook(make_res_hook(i), with_kwargs=True))
        # capture then ablate
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_act_hook("o", i)))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_lin_hook("o", i)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_act_hook("down", i)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_lin_hook("down", i)))

    def forward(ids: torch.Tensor) -> torch.Tensor:
        residual_t0.clear()
        act_bos.clear()
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        # last hidden state: after final layer (+ model final norm when present)
        final_t0[0] = out.hidden_states[-1][0, 0].detach().float().cpu()
        return final_t0[0]

    def sticky_vec_at(layer_after: int) -> torch.Tensor:
        """Residual sticky values just after ``layer_after`` has run.
        layer_after=-1 -> embedding/residual at L0 input (unused).
        layer_after=L -> residual at input of L+1, or final if L==n-1.
        """
        if layer_after >= n_layers - 1:
            return final_t0[0][sticky]
        return residual_t0[layer_after + 1][sticky]

    # accumulators: site -> [rank_idx, layer] sums
    impact_sum = {s: np.zeros((len(ranks), n_layers), dtype=np.float64) for s in ("o", "down")}
    norm_sum = {s: np.zeros((len(ranks), n_layers), dtype=np.float64) for s in ("o", "down")}
    count = 0

    for prompt in PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to(
            device
        )
        print(f"prompt={prompt[:40]!r}", flush=True)

        # baseline: residual sticky after each layer + BOS rank channels
        abl["spec"] = None
        forward(ids)
        base_sticky = {L: sticky_vec_at(L).clone() for L in range(n_layers)}
        rank_ch: dict[tuple[str, int, int], int] = {}
        outlier_val: dict[tuple[str, int, int], float] = {}
        for site in ("o", "down"):
            for L in range(n_layers):
                vec = act_bos[(site, L)]
                top = torch.topk(vec.abs(), k=args.top_k)
                for rank in ranks:
                    ch = int(top.indices[rank - 1].item())
                    rank_ch[(site, L, rank)] = ch
                    outlier_val[(site, L, rank)] = float(vec[ch].item())

        for site in ("o", "down"):
            for L in range(n_layers):
                for r_i, rank in enumerate(ranks):
                    ch = rank_ch[(site, L, rank)]
                    ov = outlier_val[(site, L, rank)]
                    abl["spec"] = {"site": site, "layer": L, "channel": ch}
                    forward(ids)
                    cur = sticky_vec_at(L)
                    # mean absolute change on sticky channels
                    delta = (cur - base_sticky[L]).abs().mean().item()
                    impact_sum[site][r_i, L] += delta
                    norm_sum[site][r_i, L] += delta / max(abs(ov), 1e-12)
                print(f"  {site} L{L:02d} done", flush=True)
        count += 1

    for h in handles:
        h.remove()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xs = np.arange(n_layers)

    for site in ("o", "down"):
        impact = impact_sum[site] / count
        normed = norm_sum[site] / count
        np.savez(
            out_dir / f"{site}_impact.npz",
            impact=impact,
            normalized=normed,
            ranks=np.asarray(ranks),
            sticky=np.asarray(sticky),
        )

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        cmap = plt.cm.viridis(np.linspace(0.05, 0.95, len(ranks)))
        for r_i, rank in enumerate(ranks):
            axes[0].plot(
                xs, impact[r_i], marker="o", markersize=3, linewidth=1.5,
                color=cmap[r_i], label=f"rank {rank}",
            )
            axes[1].plot(
                xs, normed[r_i], marker="o", markersize=3, linewidth=1.5,
                color=cmap[r_i], label=f"rank {rank}",
            )
        axes[0].set_ylabel(r"impact = mean $|\Delta$ sticky$|$")
        axes[0].set_title(
            f"{site}_proj: zero BOS |act|-rank-k at layer L → "
            f"change in residual sticky {sticky} after L"
        )
        axes[0].legend(ncol=4, fontsize=8, loc="upper right")
        axes[0].grid(True, alpha=0.3)
        axes[1].set_ylabel(r"impact / $|$outlier$|$")
        axes[1].set_xlabel("layer id")
        axes[1].legend(ncol=4, fontsize=8, loc="upper right")
        axes[1].grid(True, alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"{site}_outlier_to_massive_impact.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"wrote {path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    p.add_argument("--sticky-channels", default="588,1016")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/outlier_to_massive_impact"),
    )
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
