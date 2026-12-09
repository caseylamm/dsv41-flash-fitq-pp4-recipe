#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the FITQ CUDA/C++ extension vllm._fitq_C without rebuilding vLLM.

Modeled on /opt/vllm-src/csrc/exl3/build_standalone.py. Requires CUDA-enabled
PyTorch, a matching CUDA toolkit, a C++20 compiler, and Ninja. No visible GPU
is needed (forces CUDA_VISIBLE_DEVICES=""). Produces _fitq_C.abi3.so in --out.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

NAME = "_fitq_C"
DEFAULT_SRC = Path("/opt/vllm-src/csrc/fitq")
DEFAULT_OUT = Path("/opt/vllm-src/vllm")
MAX_JOBS_CAP = 4


def _discover_sources(src_dir: Path) -> list[Path]:
    if not src_dir.is_dir():
        return []
    return sorted(
        p
        for p in src_dir.rglob("*")
        if p.is_file() and p.suffix in {".cu", ".cpp"}
    )


def _clamp_jobs(requested: int) -> int:
    if requested < 1:
        return 1
    if requested > MAX_JOBS_CAP:
        print(
            f"[fitq-build] Capping max_jobs from {requested} to {MAX_JOBS_CAP}",
            file=sys.stderr,
        )
        return MAX_JOBS_CAP
    return requested


def build(
    src_dir: Path,
    out_dir: Path,
    arch_list: str,
    max_jobs: int,
    build_dir: Path,
    allow_empty: bool,
    verbose: bool,
) -> int:
    sources = _discover_sources(src_dir)
    if not sources:
        if allow_empty:
            print(
                f"[fitq-build] No .cu/.cpp sources found in {src_dir}; "
                f"skipping {NAME} build (--allow-empty)."
            )
            return 0
        print(
            f"[fitq-build] ERROR: No .cu/.cpp sources found in {src_dir}",
            file=sys.stderr,
        )
        return 1

    effective_jobs = _clamp_jobs(max_jobs)

    # Never infer architectures from visible devices or initialize CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
    os.environ["MAX_JOBS"] = str(effective_jobs)
    nvcc_append = os.environ.get("NVCC_APPEND_FLAGS", "").strip()
    if "-objtemp" not in nvcc_append.split():
        os.environ["NVCC_APPEND_FLAGS"] = f"{nvcc_append} -objtemp".strip()
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    )

    import torch
    from torch.utils import cpp_extension

    if torch.version.cuda is None or cpp_extension.CUDA_HOME is None:
        raise RuntimeError(
            "A CUDA-enabled PyTorch and matching CUDA toolkit are required"
        )

    build_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    csrc_dir = src_dir.parent
    root_dir = csrc_dir.parent

    # Keep compiler diagnostics and __FILE__ strings relocatable.
    prefix_maps = [
        f"-ffile-prefix-map={root_dir}=vllm",
        f"-ffile-prefix-map={build_dir}=build",
        f"-ffile-prefix-map={Path.home()}=source",
        f"-ffile-prefix-map={Path(torch.__file__).resolve().parent}=torch",
    ]

    defines = ["-DNDEBUG", "-DUSE_CUDA", "-DPy_LIMITED_API=3"]
    extra_cflags = ["-O3", "-std=gnu++20", *defines, *prefix_maps]
    extra_cuda_cflags = [
        "-O3",
        "-std=c++20",
        *defines,
        "-DENABLE_FP8",
        "-DENABLE_SCALED_MM_C2X=1",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--compress-mode=size",
        # torch.utils.cpp_extension defines these; Morrowmake CMake/EXL3 undefs them.
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        *[f"-Xcompiler={flag}" for flag in prefix_maps],
    ]

    include_paths = [str(src_dir)]
    if str(csrc_dir) not in include_paths:
        include_paths.append(str(csrc_dir))

    print(
        f"[fitq-build] Building {NAME} from {len(sources)} source(s) in {src_dir} "
        f"(TORCH_CUDA_ARCH_LIST={arch_list}, MAX_JOBS={effective_jobs})"
    )

    cpp_extension.load(
        name=NAME,
        sources=[str(p) for p in sources],
        extra_include_paths=include_paths,
        extra_cuda_cflags=extra_cuda_cflags,
        extra_cflags=extra_cflags,
        build_directory=str(build_dir),
        is_python_module=False,
        verbose=verbose,
    )

    source_so = build_dir / f"{NAME}.so"
    if not source_so.is_file():
        raise FileNotFoundError(f"Expected compiled module at {source_so}")

    destination = out_dir / f"{NAME}.abi3.so"
    with tempfile.NamedTemporaryFile(
        dir=out_dir, prefix=NAME, suffix=".tmp", delete=False
    ) as f:
        temporary = Path(f.name)
    try:
        shutil.copy2(source_so, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

    for suffix in EXTENSION_SUFFIXES:
        obsolete = out_dir / (NAME + suffix)
        if obsolete != destination:
            obsolete.unlink(missing_ok=True)

    print(f"{destination} ({destination.stat().st_size} bytes)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_jobs = _clamp_jobs(int(os.environ.get("MAX_JOBS") or MAX_JOBS_CAP))
    default_arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "8.0")
    parser = argparse.ArgumentParser(
        description="Build the standalone vllm._fitq_C.abi3.so CUDA/C++ extension."
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=DEFAULT_SRC,
        help=f"FITQ C++/CUDA source directory (default: {DEFAULT_SRC})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output directory for _fitq_C.abi3.so (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--arch-list",
        default=default_arch,
        help=f"TORCH_CUDA_ARCH_LIST value (default: {default_arch})",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=default_jobs,
        help=f"Ninja parallel jobs, capped at {MAX_JOBS_CAP} (default: {default_jobs})",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Optional persistent build directory (default: temporary directory)",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Exit 0 with a message if --src is missing or contains no .cu/.cpp files",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    src_dir = args.src.resolve()
    out_dir = args.out.resolve()
    if args.build_dir is None:
        with tempfile.TemporaryDirectory(prefix="fitq_build_") as directory:
            return build(
                src_dir=src_dir,
                out_dir=out_dir,
                arch_list=args.arch_list,
                max_jobs=args.max_jobs,
                build_dir=Path(directory),
                allow_empty=args.allow_empty,
                verbose=args.verbose,
            )
    return build(
        src_dir=src_dir,
        out_dir=out_dir,
        arch_list=args.arch_list,
        max_jobs=args.max_jobs,
        build_dir=args.build_dir.resolve(),
        allow_empty=args.allow_empty,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    sys.exit(main())
