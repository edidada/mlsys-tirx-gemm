import json
import os
import sys
import traceback
import tvm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import gemm_kernels


STEPS = [
    (1, gemm_kernels.hgemm_v1, (128, 128, 64)),
    (2, gemm_kernels.hgemm_v2, (128, 128, 512)),
    (3, gemm_kernels.hgemm_v3, (512, 512, 512)),
    (4, gemm_kernels.hgemm_v4, (512, 512, 512)),
    (5, gemm_kernels.hgemm_v5, (1024, 1024, 1024)),
    (6, gemm_kernels.hgemm_v6, (1024, 1024, 1024)),
    (7, gemm_kernels.hgemm_v7, (1024, 1024, 1024)),
    (8, gemm_kernels.hgemm_v8, (1024, 1024, 1024)),
    (9, gemm_kernels.hgemm_v9, (1024, 1024, 1024)),
    (10, gemm_kernels.hgemm_v10, (1024, 1024, 1024)),
]


def main():
    os.makedirs("results/cuda_src", exist_ok=True)
    target = tvm.target.Target("cuda -arch=sm_100a")
    summary = {"target": str(target), "tvm_version": tvm.__version__, "steps": {}}
    failed = []

    for step, fn, (M, N, K) in STEPS:
        info = {"shape": [M, N, K], "status": "unknown"}
        try:
            kernel = fn(M, N, K)
            step_target = tvm.target.Target("cuda -arch=sm_100a")
            with step_target:
                mod = tvm.IRModule({"main": kernel})
                lib = tvm.compile(mod, target=step_target, tir_pipeline="tirx")
                imports = getattr(lib, "imports", None)
                if not imports and hasattr(lib, "mod"):
                    imports = getattr(lib.mod, "imports", None)
                if imports:
                    src = imports[0].inspect_source()
                    ptx = imports[0].inspect_source("ptx") if hasattr(imports[0], "inspect_source") else ""
                else:
                    src = str(lib)
                    ptx = ""
                compile_mode = "tvm.compile(target='cuda -arch=sm_100a', tir_pipeline='tirx')"
            out_path = f"results/cuda_src/step{step:02d}.cu"
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(src)
            if ptx:
                with open(f"results/cuda_src/step{step:02d}.ptx", "w", encoding="utf-8") as f:
                    f.write(ptx)
            combined = src + "\n" + ptx
            info.update({
                "status": "ok",
                "compile_mode": compile_mode,
                "src_bytes": len(src),
                "ptx_bytes": len(ptx),
                "has_tcgen05": "tcgen05" in combined,
                "has_mbarrier": "mbarrier" in combined,
                "has_tma": ("bulk_tensor" in combined or "tma" in combined.lower() or "tensormap" in combined.lower()),
                "has_cluster": ("cluster" in combined.lower()),
            })
            print(f"[STEP {step:02d}] OK ({compile_mode}, cu={len(src)}B, ptx={len(ptx)}B)")
        except Exception as e:
            tb = traceback.format_exc()
            info.update({"status": "error", "error": str(e), "traceback": tb})
            failed.append(step)
            print(f"[STEP {step:02d}] FAILED: {e}\n{tb}")
        summary["steps"][f"step{step:02d}"] = info

    with open("results/compile-summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "traceback"} for k, v in summary["steps"].items()}, indent=2))
    if failed:
        sys.exit(1)
    print("TIRX_ALL_10_STEPS_COMPILED")


if __name__ == "__main__":
    main()
