"""Generate cuda/gpumode/problems.js from a local clone of gpu-mode/reference-kernels.

Usage:
  python tools/build_gpumode_problems.py <reference-kernels clone> <leaderboard-summaries.json> cuda/gpumode/problems.js

- Problem descriptions, test counts and benchmark shapes are copied from each problem's
  task.yml (June 9 Researcher Reciprocity License; attribution and license link are
  rendered next to every excerpt on the page).
- Leaderboard ids, GPU lists and deadlines come from https://www.gpumode.com/api/leaderboard-summaries
  (only those fields are kept; no scores or user data).
- `concepts` and `skills` below are my own study annotations, not upstream data.
  Upstream publishes no difficulty ratings, so none are stored here.
"""
import json
import subprocess
import sys
from pathlib import Path

import yaml

# competition key -> (yaml file, display name)
COMPETITIONS = {
    "pmpp_v3": ("pmpp_v3.yaml", "PMPP v3 practice problems"),
    "linalg": ("linalg.yaml", "Linear Algebra"),
    "bioml": ("bioml.yaml", "BioML Kernels"),
    "helion": ("helion.yaml", "Helion Kernel Challenge"),
    "nvidia": ("nvidia.yaml", "NVIDIA Blackwell NVFP4 Kernel Hackathon"),
    "amd": ("amd.yaml", "AMD Developer Challenge 2025"),
    "amd_distributed": ("amd_distributed.yaml", "AMD Developer Challenge 2025: Distributed"),
    "amd_202602": ("amd_202602.yaml", "AMD Developer Challenge February 2026"),
}
# leaderboards left out: superseded copies (PMPP v1/v2 -> v3), a harness smoke test
# (amd-identity), a Modal-hosted duplicate (modal_nvfp4_dual_gemm) and a university class set.
SKIP = {"amd-identity", "modal_nvfp4_dual_gemm"}

# my annotations: topic ids (see topics.js) and short skill tags
NOTES = {
    "vectoradd_v3": (["cuda-basics", "coalescing", "roofline"], ["Kernel launch", "Coalesced loads", "Vectorized fp16 access"]),
    "grayscale_v3": (["cuda-basics", "coalescing", "mem-hierarchy"], ["2D indexing", "Coalescing", "Memory-bound kernels"]),
    "vectorsum_v3": (["reductions", "divergence-occupancy", "precision"], ["Warp shuffles", "Grid-stride loops", "Accumulation precision"]),
    "histogram_v3": (["smem-banks", "reductions", "divergence-occupancy"], ["Atomics", "Privatized shared-memory bins", "Contention"]),
    "prefixsum_v3": (["reductions", "smem-banks", "precision"], ["Scan (prefix sum)", "Multi-block decoupled passes", "Numerical tolerance"]),
    "sort_v3": (["reductions", "smem-banks", "mem-hierarchy"], ["Radix / merge sort", "Scan-based partitioning", "Memory traffic"]),
    "matmul_v3": (["matmul-tiling", "tensor-cores", "smem-banks"], ["Tiling", "Tensor Cores", "Shared-memory layouts"]),
    "conv2d_v3": (["matmul-tiling", "smem-banks", "roofline"], ["Halo tiles", "im2col / implicit GEMM", "Data reuse"]),
    "qr": (["matmul-tiling", "precision", "divergence-occupancy"], ["Householder / blocked QR", "Batched small matrices", "FP32 numerics"]),
    "qr_v2": (["matmul-tiling", "precision", "divergence-occupancy"], ["Blocked QR", "Batched factorization", "FP32 numerics"]),
    "eigh": (["matmul-tiling", "precision", "reductions"], ["Symmetric eigensolvers", "Batched small matrices", "Orthogonality checks"]),
    "cholesky": (["matmul-tiling", "precision", "divergence-occupancy"], ["Blocked Cholesky", "Batch parallelism", "Triangular solves"]),
    "trimul": (["matmul-tiling", "fusion", "precision"], ["Batched GEMM", "LayerNorm + gating fusion", "Mixed precision"]),
    "causal_conv1d": (["triton", "fusion", "coalescing"], ["Triton", "Sliding-window reuse", "Memory-bound fusion"]),
    "fp8_quant": (["precision", "reductions", "triton"], ["Per-group absmax", "FP8 E4M3", "Triton"]),
    "gated_deltanet_chunk_fwd_h": (["triton", "matmul-tiling", "fusion"], ["Chunked linear attention", "Recurrent state", "Triton"]),
    "gated_deltanet_chunk_fwd_o": (["triton", "matmul-tiling", "fusion"], ["Chunked linear attention", "Output projection", "Triton"]),
    "gated_deltanet_recompute_w_u": (["triton", "matmul-tiling", "fusion"], ["Chunked linear attention", "Recomputation", "Triton"]),
    "nvfp4_gemv": (["precision", "roofline", "hopper-blackwell"], ["NVFP4 block scaling", "Memory-bound GEMV", "Blackwell"]),
    "nvfp4_gemm": (["precision", "tensor-cores", "hopper-blackwell"], ["Block-scaled MMA", "TMA pipelines", "CuTe / CUTLASS"]),
    "nvfp4_dual_gemm": (["precision", "tensor-cores", "fusion"], ["Two GEMMs + fused epilogue", "Block-scaled MMA", "Blackwell"]),
    "nvfp4_group_gemm": (["precision", "tensor-cores", "hopper-blackwell"], ["Grouped GEMM scheduling", "Block-scaled MMA", "Blackwell"]),
    "amd-fp8-mm": (["precision", "tensor-cores", "matmul-tiling"], ["FP8 block-scaled GEMM", "Matrix cores", "HIP / Triton"]),
    "amd-mixture-of-experts": (["matmul-tiling", "fusion", "precision"], ["MoE routing", "Grouped GEMM", "Matrix cores"]),
    "amd-mla-decode": (["flashattention", "precision", "roofline"], ["MLA decode", "KV-cache bandwidth", "Online softmax"]),
    "amd-all2all": (["multi-gpu", "fusion"], ["All-to-all dispatch / combine", "Intra-node communication", "MoE expert parallelism"]),
    "amd-gemm-rs": (["multi-gpu", "matmul-tiling", "fusion"], ["GEMM + reduce-scatter", "Compute/communication overlap"]),
    "amd-ag-gemm": (["multi-gpu", "matmul-tiling", "fusion"], ["All-gather + GEMM", "Compute/communication overlap"]),
    "amd-mxfp4-mm": (["precision", "tensor-cores", "matmul-tiling"], ["MXFP4 block scaling", "Matrix cores", "Quantized GEMM"]),
    "amd-moe-mxfp4": (["precision", "matmul-tiling", "fusion"], ["MoE", "MXFP4", "Grouped GEMM"]),
    "amd-mixed-mla": (["flashattention", "precision", "roofline"], ["MLA decode", "FP8 / MXFP4 KV cache", "Variable-length batching"]),
}

ARCH = {
    "L4": "NVIDIA Ada", "T4": "NVIDIA Turing", "A100": "NVIDIA Ampere", "H100": "NVIDIA Hopper",
    "B200": "NVIDIA Blackwell", "B200_Nebius": "NVIDIA Blackwell", "NVIDIA": "NVIDIA Blackwell",
    "MI300": "AMD CDNA 3", "MI300x8": "AMD CDNA 3", "MI355X": "AMD CDNA 4",
}


def main(repo: str, summaries: str, out: str) -> None:
    root = Path(repo)
    sha = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    boards = {b["name"]: b for b in json.load(open(summaries))["data"]["leaderboards"]}
    problems = []
    for key, (yml, comp_name) in COMPETITIONS.items():
        comp = yaml.safe_load((root / "problems" / yml).read_text())
        for p in comp["problems"]:
            name = p["name"]
            if name in SKIP:
                continue
            task = yaml.safe_load((root / "problems" / p["directory"] / "task.yml").read_text())
            board = boards.get(name)
            gpus = board["gpu_types"] if board else p.get("gpus", [])
            benches = [{k: v for k, v in b.items() if k != "seed"} for b in task.get("benchmarks", [])]
            concepts, skills = NOTES[name]
            problems.append({
                "id": name,
                "competition": comp_name,
                "comp": key,
                "dir": p["directory"],
                "gpus": gpus,
                "arch": sorted({ARCH.get(g, g) for g in gpus}),
                "deadline": (board or {}).get("deadline", "")[:10],
                "board": (board or {}).get("id"),
                "description": (task.get("description") or "").strip(),
                "tests": len(task.get("tests", [])),
                "benchmarks": benches,
                "ranking": task.get("ranking_by", ""),
                "multiGpu": bool(task.get("multi_gpu")),
                "concepts": concepts,
                "skills": skills,
                "ai": "tutor",
            })
    missing = set(NOTES) - {p["id"] for p in problems}
    assert not missing, missing
    meta = {"sha": sha, "count": len(problems)}
    Path(out).write_text(
        "// Generated by tools/build_gpumode_problems.py. Do not edit by hand.\n"
        "// Descriptions and shapes: gpu-mode/reference-kernels (June 9 Researcher Reciprocity License),\n"
        "// excerpted and reformatted. concepts/skills are personal annotations.\n"
        f"window.GM_META = {json.dumps(meta)};\n"
        f"window.GM_PROBLEMS = {json.dumps(problems, ensure_ascii=False, indent=1)};\n"
    )
    print(f"{len(problems)} problems from {sha[:7]}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
