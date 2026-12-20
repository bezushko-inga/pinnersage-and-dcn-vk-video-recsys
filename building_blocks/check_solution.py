"""Локальная проверка solution.py на публичных кейсах (public_cases.pt)."""
from pathlib import Path
import sys

import torch

import solution

ATOL = 1e-5
RTOL = 1e-4
BLOCKS = (
    "pinnersage_medoid",
    "pinnersage_cluster_importance",
    "dcn_cross_layer",
    "dcn_v2_cross_layer",
)


def _close(a, b) -> bool:
    return isinstance(a, torch.Tensor) and a.shape == b.shape and bool(torch.isfinite(a).all()) and bool(
        torch.allclose(a.to(torch.float64), b.to(torch.float64), atol=ATOL, rtol=RTOL)
    )


def eval_case(fn, kwargs, meta, check_grad):
    prepped, diff_keys = {}, []
    for k, v in kwargs.items():
        if check_grad and isinstance(v, torch.Tensor) and v.is_floating_point():
            t = v.detach().clone().requires_grad_(True)
            prepped[k] = t
            diff_keys.append(k)
        elif isinstance(v, torch.Tensor):
            prepped[k] = v.detach().clone()
        else:
            prepped[k] = v
    out = fn(**prepped)
    probe = meta["probe"].to(dtype=out.dtype, device=out.device)
    if diff_keys:
        (out * probe).sum().backward()
    grads = {
        k: (torch.zeros_like(prepped[k]) if prepped[k].grad is None else prepped[k].grad.detach().clone())
        for k in diff_keys
    }
    return {"out": out.detach().clone(), "grads": grads}


def main():
    cases = torch.load(Path(__file__).resolve().parent / "public_cases.pt", map_location="cpu", weights_only=True)
    errors = {b: [] for b in BLOCKS}
    for item in cases:
        fn_name, cname, ref = item["fn_name"], item["case_name"], item["ref"]
        fn = getattr(solution, fn_name, None)
        if not callable(fn):
            errors[fn_name].append(f"{cname}: функция не найдена")
            continue
        try:
            got = eval_case(fn, item["kwargs"], item["meta"], check_grad=bool(ref["grads"]))
            if not _close(got["out"], ref["out"]):
                errors[fn_name].append(f"{cname}: выход не совпал")
                continue
            for k, g_ref in ref["grads"].items():
                if not _close(got["grads"].get(k), g_ref):
                    errors[fn_name].append(f"{cname}: не совпал градиент по {k}")
                    break
        except Exception as exc:
            errors[fn_name].append(f"{cname}: {type(exc).__name__}: {exc}")

    ok = 0
    for b in BLOCKS:
        if not errors[b]:
            print(f"[OK]   {b}")
            ok += 1
        else:
            print(f"[FAIL] {b}: {'; '.join(errors[b])}")
    print(f"\nВерно: {ok} из {len(BLOCKS)}")
    sys.exit(0 if ok == len(BLOCKS) else 1)


if __name__ == "__main__":
    main()
