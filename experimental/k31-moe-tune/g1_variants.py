import argparse
import csv
import os
import statistics
import tempfile

import torch

import aiter.fused_moe as fm
import aiter.ops.flydsl.mxfp4_gemm1_kernels as g1_kernels
from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight
from aiter.test_common import run_perftest

E, HIDDEN, INTER, TOPK = 896, 3584, 3072, 16
G2_BY_BM = {
    128: "flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x128_reduce_sbm128",
    64: "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x256_atomic_nt_sbm64",
}

_launched = {}
_launch = g1_kernels.flydsl_mxfp4_gemm1


def _recording_launch(**kwargs):
    _launched.update({k: kwargs.get(k) for k in ("pad_skip", "a_depth", "k_stages")})
    return _launch(**kwargs)


g1_kernels.flydsl_mxfp4_gemm1 = _recording_launch


def make_case(tokens: int, seed: int, skew: float) -> dict:
    g = torch.Generator(device="cuda").manual_seed(seed)

    def mx(rows: int, cols: int, gate_up: bool):
        q = torch.randint(
            0, 256, (E, rows, cols // 2), generator=g, device="cuda", dtype=torch.uint8
        )
        # E8M0 scales 2^-9 .. 2^-5 keep the GEMM outputs finite.
        s = torch.randint(
            118, 123, (E * rows, cols // 32), generator=g, device="cuda", dtype=torch.uint8
        )
        w = moe_shuffle_weight(q.view(dtypes.fp4x2), experts_cnt=E, gate_up=gate_up)
        w.is_shuffled = True
        return w, moe_shuffle_scale(s, E, gate_up=gate_up)

    w1, w1_scale = mx(2 * INTER, HIDDEN, True)
    w2, w2_scale = mx(HIDDEN, INTER, False)
    x = torch.randn(tokens, HIDDEN, generator=g, device="cuda").to(dtypes.bf16)
    logits = torch.randn(tokens, E, generator=g, device="cuda")
    logits += skew * torch.randn(E, generator=g, device="cuda")
    topk_weights, topk_ids = torch.softmax(logits, -1).topk(TOPK, -1)
    return {
        "hidden_states": x,
        "w1": w1,
        "w2": w2,
        "topk_weight": topk_weights,
        "topk_ids": topk_ids.to(torch.int32),
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
    }


def select_row(csv_dir: str, tokens: int, kn1: str) -> None:
    block_m = int(kn1.split("_a4w4_")[1].split("x")[0])
    row = {
        "gfx": get_gfx_runtime(),
        "cu_num": get_cu_num(),
        # aiter looks a call up under its power-of-two token bucket.
        "token": 1 << (tokens - 1).bit_length(),
        "model_dim": HIDDEN,
        "inter_dim": INTER,
        "expert": E,
        "topk": TOPK,
        "act_type": ActivationType.Situv2,
        "dtype": dtypes.bf16,
        "q_dtype_a": dtypes.fp4x2,
        "q_dtype_w": dtypes.fp4x2,
        "q_type": QuantType.per_1x32,
        "use_g1u1": 1,
        "doweight_stage1": 0,
        "block_m": block_m,
        "ksplit": 0,
        "kernelName1": kn1,
        "kernelName2": G2_BY_BM[block_m],
        "us": 1.0,
        "run_1stage": 0,
    }
    path = f"{csv_dir}/{kn1}_{tokens}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    os.environ["AITER_CONFIG_FMOE"] = path
    fm.cfg_2stages = None
    # With AITER_FLYDSL_STAGE2_FP8=1 a row of the stage-2 FP8 table would replace this one.
    if hasattr(fm, "cfg_2stages_stage2_fp8"):
        fm.cfg_2stages_stage2_fp8 = ({}, {})
    fm.AITER_CONFIGS.get_config_file.cache_clear()
    fm.get_2stage_cfgs.cache_clear()


def prepare(case: dict):
    return fm.fused_moe_prepare_stage2(
        **case, activation=ActivationType.Situv2, quant_type=QuantType.per_1x32
    )


def unshuffle(scale: torch.Tensor) -> torch.Tensor:
    r, c = scale.shape
    return scale.view(r // 32, c // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(r, c)


def gemm2_input(case: dict) -> dict:
    inputs = prepare(case)
    tokens = case["hidden_states"].shape[0]
    # _args = (w1, w2, sorted_ids, sorted_expert_ids, num_valid_ids, moe_out, topk)
    num_valid = int(inputs._args[4][0])
    ids = inputs._args[2][:num_valid].long()
    live = ((ids & 0xFFFFFF) < tokens) & ((ids >> 24) < TOPK)
    codes = inputs.a2.view(torch.uint8).clone()
    scales = inputs.a2_scale.view(torch.uint8).clone()
    return {
        "live_codes": codes.view(-1, codes.shape[-1])[:num_valid][live],
        "live_scales": unshuffle(scales)[:num_valid][live][:, : INTER // 32],
        "moe_out": fm.fused_moe(
            **case, activation=ActivationType.Situv2, quant_type=QuantType.per_1x32
        ).clone(),
        "rows": num_valid,
        "live_rows": int(live.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--skew", type=float, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as csv_dir:
        for tokens in args.tokens:
            case = make_case(tokens, args.seed, args.skew)
            ref = None
            for kn1 in args.names:
                select_row(csv_dir, tokens, kn1)
                _launched.clear()
                got = gemm2_input(case)
                if ref is None:
                    ref = got
                    print(
                        f"tokens {tokens} seed {args.seed} skew {args.skew}: "
                        f"{got['rows']} sorted rows, {got['live_rows']} live "
                        f"({1 - got['live_rows'] / got['rows']:.1%} padding)",
                        flush=True,
                    )
                # Padding rows hold whatever the buffer held; other block sizes sort differently.
                same_sort = got["rows"] == ref["rows"]
                diffs = {
                    k: int((got[k] != ref[k]).sum())
                    for k in ("live_codes", "live_scales", "moe_out")
                    if same_sort or k == "moe_out"
                }
                print(f"  equal-check {kn1}: launched {_launched} byte diffs {diffs}", flush=True)
            times = {kn1: [] for kn1 in args.names}
            for _ in range(args.rounds):
                for kn1 in args.names:
                    select_row(csv_dir, tokens, kn1)
                    _, us = run_perftest(
                        prepare, case, num_iters=20, num_warmup=3, num_rotate_args=1
                    )
                    times[kn1].append(us)
            base = statistics.median(times[args.names[0]])
            for kn1, us in times.items():
                med = statistics.median(us)
                print(
                    f"  us tokens {tokens} {kn1}: median {med:.1f} min {min(us):.1f} "
                    f"max {max(us):.1f} ({med / base - 1:+.1%} vs first)",
                    flush=True,
                )
            del case
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
