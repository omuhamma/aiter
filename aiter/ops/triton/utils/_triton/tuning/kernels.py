# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""One function per tunable kernel, registered with @kernel(...), which only carries metadata.

The tuning scripts only make, prune and select configs. Everything about running and timing a
kernel (inputs, the launch with a config, derived keys) is in its benchmark,
op_tests/op_benchmarks/triton/bench_<op>.py, as make_bench_case(). Every kernel function has the
same layout: shape values -> make_case -> optional should_skip -> return (make_case, should_skip).

  make_case(bencher)     the benchmark's make_bench_case for this shape and backend, with the
                         RotatingBufferBench of the worker. It returns (launch, rot_bufs, flops,
                         mem); harness.py times launch(config, **bufs) over rot_bufs.
  should_skip(config)    True for a candidate the kernel would reject: its own asserts, or a
                         buffer count its wrapper clamps so the candidate only repeats another
                         one. None when the kernel has no rule of its own.

K is the logical element count everywhere, as the input generators take it: fp4 tensors hold
K // 2 bytes and the config files of fp4 families are named by the logical K.
torch / aiter / op_tests are imported inside the functions only.

To add a kernel, give its benchmark a make_bench_case (see bench_gemm_a16w16.py), copy the
nearest function below, and register it with its config family and where its gluon path exists:

    @kernel("GEMM-FOO", gluon_archs=("gfx1250", "gfx1250-strict",), gluon_default_archs=("gfx1250", "gfx1250-strict",))
    def gemm_foo(shape, backend):
        M, N, K = shape["M"], shape["N"], shape["K"]
        make_case = bench_case("bench_gemm_foo", M, N, K, "TN", backend)

        def should_skip(config):
            return config["BLOCK_SIZE_K"] % 64 != 0  # whatever the kernel asserts

        return make_case, should_skip
"""

import argparse
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

from _utils import cdiv, next_pow2, specialized_filename

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 6)))
KERNELS = {}


@dataclass(frozen=True)
class KernelSpec:
    name: str
    # the kernel function: (shape, backend) -> (make_case, should_skip)
    setup: Callable
    # the config family, exactly as the kernel's _get_config passes it
    config_name: str
    # ("B", "M", "N", "K") for batched kernels
    dims: tuple = ("M", "N", "K")
    # bits per element of A and B as they sit in LDS (scales not counted)
    bits: tuple = (16, 16)
    # archs where backend="gluon" can run at all
    gluon_archs: tuple = ()
    # archs where the wrapper picks gluon when no backend is given
    gluon_default_archs: tuple = ()
    # False: the wrapper takes no backend= and picks by arch
    backend_kwarg: bool = True
    # M bounds the kernel's _get_config passes (None: the file's M_BOUNDS or the standard list)
    bounds: tuple | None = None
    # DEFAULT.json keys the gluon wrapper never reads
    gluon_ignored_keys: tuple = ()
    # gluon-only candidate lists, for keys that mean something else there
    gluon_candidates: dict = field(default_factory=dict)
    # (config) -> (ctas_m, ctas_n): how the kernel splits BLOCK_SIZE_M/N over a CTA cluster
    cta_split: Callable | None = None
    # True: a path without tl.dot takes BLOCK_SIZE_M/N below space.MIN_DOT_TILE
    vector_tiles: bool = False
    # bits per element of A, B and C in HBM, for space.bound_class (None: bits and a 16-bit C)
    hbm_bits: tuple | None = None
    # (config, shape, backend) -> the K splits that do work in the wrapper, for space.num_tiles
    # (None: NUM_KSPLIT as given)
    split_count: Callable | None = None
    # gluon: (candidate lists) -> the candidate lists of each kernel_type, with the keys it does not read pinned
    gluon_subspaces: Callable | None = None

    def default_backend(self, arch):
        return "gluon" if arch in self.gluon_default_archs else "triton"

    def supports(self, arch, backend):
        if not self.backend_kwarg:
            return backend == self.default_backend(arch)
        return backend == "triton" or arch in self.gluon_archs


def kernel(config_name, **metadata):
    """Register the decorated kernel function under its own name."""

    def register(setup):
        KERNELS[setup.__name__] = KernelSpec(
            setup.__name__, setup, config_name, **metadata
        )
        return setup

    return register


def get_spec(name):
    if name not in KERNELS:
        raise argparse.ArgumentTypeError(
            f"Unknown kernel {name!r}; choose from {list(KERNELS)}"
        )
    return KERNELS[name]


def ensure_repo_on_path():  # op_tests is not an installed package
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)


def check_backend(spec, arch, backend):
    if not spec.supports(arch, backend):
        raise SystemExit(f"{spec.name}: backend '{backend}' is not available on {arch}")


# resolve_installed(cu_num=_DEVICE_CU): what the wrapper's config=None path reads on this device
_DEVICE_CU = object()


def resolve_installed(spec, shape, backend, cu_num=_DEVICE_CU):
    """The installed config for this shape (raw JSON bucket) and is_tuned, through the real loader.

    cu_num is the tree: by default what the wrapper's config=None path reads on this device;
    None the default tree; a CU count its <cu_num>cu/ tree (the --cu-dir install scope).
    """
    from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

    scope = {} if cu_num is _DEVICE_CU else {"cu_num": cu_num}
    return get_gemm_config(
        spec.config_name,
        shape["M"],
        shape["N"],
        shape["K"],
        bounds=spec.bounds,
        backend=backend,
        B=shape.get("B"),
        **scope,
    )


def installed_baseline(spec, shape, backend, keys, cu_num=None):
    """The installed config of the tree a sweep installs into (cu_num as in resolve_installed)
    -> (config with only the family's keys, is_tuned, dropped keys, explicit). explicit: the
    launch must pass this config, because the wrapper's config=None path reads another tree on
    this device, or keys had to be dropped."""
    installed, is_tuned = resolve_installed(spec, shape, backend, cu_num=cu_num)
    config = {k: v for k, v in installed.items() if k in keys}
    dropped = sorted(k for k in installed if k not in keys)
    explicit = bool(dropped) or installed != resolve_installed(spec, shape, backend)[0]
    return config, is_tuned, dropped, explicit


def seed_table(spec, backend, shape_nk, cu_num=None):
    """(path, table) to install into: this shape's own file, else a new DEFAULT_FALLBACK table,
    both in the tree cu_num picks (space.config_tree): nothing is read from another tree.
    """
    from space import config_tree

    from aiter.ops.triton.utils.config_utils import load_config_json

    config_dir = config_tree(spec, backend, cu_num)
    path = f"{config_dir}/{specialized_filename(spec.config_name, shape_nk)}"
    table = load_config_json(path, required=False)
    if table is not None:
        return path, table
    default_path = f"{config_dir}/DEFAULT.json"
    default = load_config_json(default_path, required=False)
    if default is None:
        raise SystemExit(f"Required config file doesn't exist: {default_path}")
    return default_path, {
        "DEFAULT_FALLBACK": True,
        **{k: v for k, v in default.items() if k == "M_BOUNDS"},
    }


def family_bounds(spec, backend, shape_nk, cu_num=None):
    """The M bounds the loader walks for this shape: the kernel's explicit bounds, else the
    served file's M_BOUNDS (in the tree cu_num picks), else the standard list."""
    from aiter.ops.triton.utils.gemm_config_utils import STANDARD_M_BOUNDS

    if spec.bounds:
        return tuple(spec.bounds)
    return tuple(
        seed_table(spec, backend, shape_nk, cu_num)[1].get("M_BOUNDS")
        or STANDARD_M_BOUNDS
    )


def bench_case(bench, *args, **kwargs):
    """make_case of a kernel: make_bench_case of op_tests/op_benchmarks/triton/<bench>.py."""

    def make_case(bencher):
        import importlib

        module = importlib.import_module(f"op_tests.op_benchmarks.triton.{bench}")
        return module.make_bench_case(bencher, *args, **kwargs)

    return make_case


def fp4_split_count(config, shape, backend):
    """The K splits that do work in the fp4 wrappers: one when BLOCK_SIZE_K covers K. Triton
    lowers NUM_KSPLIT with get_splitk (on the K bytes). Gluon rounds the split size up to a
    BLOCK_SIZE_K multiple and launches NUM_KSPLIT splits, so the last ones can get no K.
    """
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import get_splitk

    split_k = config.get("NUM_KSPLIT", 1)
    block_k = config["BLOCK_SIZE_K"]
    k_bytes = shape["K"] // 2
    if split_k == 1 or block_k >= 2 * k_bytes:
        return 1
    if backend == "triton":
        return get_splitk(k_bytes, block_k, split_k)[2]
    splitk_block = cdiv(2 * cdiv(k_bytes, split_k), block_k) * block_k
    return cdiv(2 * k_bytes, splitk_block)


def splitk_params_count(config, shape, backend):
    """NUM_KSPLIT after compute_splitk_params, which lowers it until BLOCK_SIZE_K fits a split."""
    from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params

    return compute_splitk_params(dict(config), shape["K"])["NUM_KSPLIT"]


def a16w16_persistent_split_count(config, shape, backend):
    """The persistent wrapper runs one split on triton. On gluon it lowers NUM_KSPLIT as
    compute_splitk_params does, with BLOCK_K."""
    if backend == "triton":
        return 1
    split_config = {
        "NUM_KSPLIT": config.get("NUM_KSPLIT", 1),
        "BLOCK_SIZE_K": config["BLOCK_K"],
    }
    return splitk_params_count(split_config, shape, backend)


def a32_w1x32_split_count(config, shape, backend):
    """The wrapper rounds the split size up to whole K tiles; only the splits that get K run."""
    from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import _split_k_partition

    split_k = config.get("NUM_KSPLIT", 1)
    return _split_k_partition(shape["K"], split_k, config["BLOCK_SIZE_K"])[1]


def triton_splitk_params_count(config, shape, backend):
    """splitk_params_count on the triton path, the only one that calls compute_splitk_params."""
    if backend != "triton":
        return config.get("NUM_KSPLIT", 1)
    return splitk_params_count(config, shape, backend)


@kernel(
    "BATCHED_GEMM-A16W16",
    dims=("B", "M", "N", "K"),
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    # the gluon kernel takes cache_modifier but never reads it
    gluon_ignored_keys=("GROUP_SIZE_M", "matrix_instr_nonkdim", "cache_modifier"),
    # bandwidth_bound runs NUM_BUFFERS=1: the only depth of a single K tile (K=128 at BLOCK_K=128)
    gluon_candidates={"NUM_BUFFERS": [1, 2, 3, 4, 5, 6, 7, 8]},
)
def batched_gemm_bf16(shape, backend):
    B, M, N, K = shape["B"], shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_batched_gemm_bf16", B, M, N, K, "TN", backend)

    def should_skip(config):
        if backend != "gluon":
            return False
        block_k = config["BLOCK_SIZE_K"]
        num_buffers = config.get("NUM_BUFFERS", 2)
        k_tiles = cdiv(cdiv(K, config.get("NUM_KSPLIT", 1)), block_k)
        if block_k % 32:
            return True  # 16x16x32 instructions
        if config.get("kernel_type") == "compute_bound":
            if num_buffers < 2 or k_tiles < 4:
                return True  # compute_bound needs a 2-deep pipeline and 4 K tiles
            return num_buffers > k_tiles - 2  # the wrapper clamps it there anyway
        return num_buffers > k_tiles  # the wrapper clamps it there anyway

    return make_case, should_skip


@kernel(
    "FUSED-BF16-BMM-CAT-QUANT-PAD-MLA",
    dims=("B", "M", "N", "K"),
    backend_kwarg=False,
)
def fused_bf16_bmm_cat_quant_pad_mla(shape, backend):
    """B: query heads per rank, N: kv_lora_rank, K: qk_nope_head_dim."""
    B, M, N, K = shape["B"], shape["M"], shape["N"], shape["K"]
    # a multiple of 16 heads for the asm MLA decode, and of B for the wrapper
    make_case = bench_case(
        "bench_fused_bf16_bmm_cat_quant_pad_mla",
        M,
        B,
        math.lcm(B, 16),
        N,
        K,
        False,
        False,
    )

    def should_skip(config):
        block_sizes = (config[f"BLOCK_SIZE_{d}"] for d in "MNK")
        return min(block_sizes) < 16  # tl.dot needs 16-wide tiles

    return make_case, should_skip


@kernel(
    "FUSED-BF16-BMM-ROPE-CAT-QUANT-PAD-CACHE-MLA",
    dims=("B", "M", "N", "K"),
    backend_kwarg=False,
)
def fused_bf16_bmm_rope_cat_quant_pad_cache_mla(shape, backend):
    """B: query heads per rank, N: kv_lora_rank, K: qk_nope_head_dim. GPT-J
    RoPE, as Kimi-K2."""
    B, M, N, K = shape["B"], shape["M"], shape["N"], shape["K"]
    # a multiple of 16 heads for the asm MLA decode, and of B for the wrapper; GPT-J RoPE
    make_case = bench_case(
        "bench_fused_bf16_bmm_cat_quant_pad_mla",
        M,
        B,
        math.lcm(B, 16),
        N,
        K,
        True,
        False,
    )

    def should_skip(config):
        block_sizes = (config[f"BLOCK_SIZE_{d}"] for d in "MNK")
        return min(block_sizes) < 16  # tl.dot needs 16-wide tiles

    return make_case, should_skip


def cluster_cta_split(config):
    """num_ctas makes BLOCK_SIZE_M/N (or BLOCK_M/N) a cluster tile; each CTA computes its share of it."""
    if config.get("num_ctas", 1) == 1:
        return 1, 1
    from aiter.ops.triton._gluon_kernels.common.utils import cluster_shape

    return cluster_shape(
        config["num_ctas"],
        config.get("BLOCK_SIZE_M", config.get("BLOCK_M")),
        config.get("BLOCK_SIZE_N", config.get("BLOCK_N")),
    )


def a16w16_subspaces(lists):
    """One product per kernel_type of the gfx1250 gluon gemm_a16w16, without the keys it ignores."""
    pin = lambda **kw: {k: kw.get(k, v) for k, v in lists.items()}  # noqa: E731
    kernel_types = lists.get("kernel_type", [])
    shallow = [v for v in lists.get("NUM_BUFFERS", []) if v <= 8]
    spaces = []
    if "bandwidth_bound" in kernel_types:
        spaces.append(
            pin(
                kernel_type=["bandwidth_bound"],
                NUM_BUFFERS=shallow,
                REGISTER_STORE=[0],
                SLICED_K=[0],
                SPLIT_TAIL=[0],
                CLUSTER_M=[1],
                CLUSTER_N=[1],
            )
        )
    if "compute_bound" in kernel_types:
        spaces.append(
            pin(
                kernel_type=["compute_bound"],
                NUM_BUFFERS=shallow,
                TDM_STORE=[0],
                CLUSTER_M=[1],
                CLUSTER_N=[1],
            )
        )
    if "compute_bound_cluster" in kernel_types:
        spaces.append(
            pin(
                kernel_type=["compute_bound_cluster"],
                NUM_BUFFERS=[v for v in lists["NUM_BUFFERS"] if v >= 5],
                num_ctas=[1],
                B2B_WMMA=[0],
                TDM_STORE=[0],
                SLICED_K=[0],
                REGISTER_STORE=[0],
                SPLIT_TAIL=[0],
                GROUP_SIZE_M=lists["GROUP_SIZE_M"][:1],
            )
        )
    return [{k: v for k, v in sp.items() if k in lists} for sp in spaces if all(sp.values())]


@kernel(
    "GEMM-A16W16",
    gluon_subspaces=a16w16_subspaces,
    cta_split=cluster_cta_split,
    # compute_bound_cluster (gluon only) needs NUM_BUFFERS >= 5 and takes deeper rings
    gluon_candidates={
        "kernel_type": ["bandwidth_bound", "compute_bound", "compute_bound_cluster"],
        "NUM_BUFFERS": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    },
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_ignored_keys=("persistent",),
)
def gemm_a16w16(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a16w16", M, N, K, "TN", backend)

    def should_skip(config):
        if backend != "gluon":
            return False
        from space import MAX_ACC_PER_THREAD, SEARCH_SPACE

        from aiter.ops.triton.utils._triton.arch_info import _LDS_CAP_BYTES

        block_k = config["BLOCK_K"]
        num_buffers = config.get("NUM_BUFFERS", 2)
        k_tiles = cdiv(K, block_k)
        compute_bound = config.get("kernel_type") == "compute_bound"
        num_ctas = config.get("num_ctas", 1)
        sliced_k = config.get("SLICED_K", 0)
        ctas_m, ctas_n = cluster_cta_split(config)
        cta_m, cta_n = config["BLOCK_M"] // ctas_m, config["BLOCK_N"] // ctas_n
        if block_k % 32:
            return True  # 16x16x32 instructions
        if config.get("kernel_type") == "compute_bound_cluster":
            block_m, block_n = config["BLOCK_M"], config["BLOCK_N"]
            cluster_m, cluster_n = config.get("CLUSTER_M", 1), config.get("CLUSTER_N", 1)
            num_warps = config["num_warps"]
            if num_ctas > 1 or sliced_k or config.get("SPLIT_TAIL", 0):
                return True  # the wrapper rejects num_ctas; it always slices K and never splits the tail
            if config.get("B2B_WMMA", 0) or config.get("TDM_STORE", 0):
                return True  # the cluster kernel reads neither: the same kernel as 0
            if config.get("GROUP_SIZE_M", 1) > 1 or config.get("REGISTER_STORE", 0):
                return True  # the cluster kernel reads neither: the same kernel as the default
            if block_k % (32 * num_warps):
                return True  # each wave takes BLOCK_K / num_warps of every stage, one WMMA deep at least
            if block_m * block_n // 32 > MAX_ACC_PER_THREAD["gfx1250"]:
                return True  # every wave holds the whole CTA tile in fp32
            if num_warps * block_m * block_n * 4 > _LDS_CAP_BYTES["gfx1250"]:
                return True  # the K-slice sum keeps num_warps fp32 copies of the CTA tile in LDS
            if (cluster_m > 1 and block_m * cluster_m > next_pow2(M)) or (
                cluster_n > 1 and block_n * cluster_n > next_pow2(N)
            ):
                return True  # the cluster tile passes the matrix: some CTAs only load zeros
            if num_buffers < 5:
                return True  # the cluster kernel needs NUM_BUFFERS >= 5
            return num_buffers > max(5, k_tiles + 1)  # the wrapper clamps it there anyway
        if config.get("CLUSTER_M", 1) > 1 or config.get("CLUSTER_N", 1) > 1:
            return True  # only compute_bound_cluster reads CLUSTER_M/N
        if num_buffers > 8:
            return True  # deeper rings are swept for compute_bound_cluster only
        if config.get("SPLIT_TAIL", 0):
            from aiter.ops.triton.gemm.basic.gemm_a16w16 import _split_tail_plan
            from aiter.ops.triton.utils.device_info import get_num_sms

            tiles = cdiv(M, config["BLOCK_M"]) * cdiv(N, config["BLOCK_N"])
            if (
                not compute_bound
                or num_ctas > 1
                or sliced_k
                or _split_tail_plan(
                    tiles, get_num_sms(), config["BLOCK_M"], config["BLOCK_N"]
                )
                is None
            ):
                return True  # the wrapper splits no tail here: the same kernel as SPLIT_TAIL=0
        if num_ctas > 1 and (cta_m < 16 or cta_n < 16):
            return True  # a cluster share below one 16x16 WMMA tile per CTA is untested
        if sliced_k and (not compute_bound or block_k % (32 * config["num_warps"])):
            return True  # the wrapper takes SLICED_K on compute_bound only, one WMMA deep per wave
        if sliced_k and cta_m * cta_n // 32 > MAX_ACC_PER_THREAD["gfx1250"]:
            return True  # with SLICED_K every wave holds the whole CTA tile in fp32
        if (
            sliced_k
            and config["num_warps"] * cta_m * cta_n * 4 > _LDS_CAP_BYTES["gfx1250"]
        ):
            return True  # the K-slice sum keeps num_warps fp32 copies of the CTA tile in LDS
        if compute_bound and config.get("TDM_STORE", 0):
            return True  # compute_bound always stores C with TDM: the same kernel as TDM_STORE=0
        if not compute_bound and config.get("REGISTER_STORE", 0):
            return True  # bandwidth_bound ignores REGISTER_STORE: the same kernel as REGISTER_STORE=0
        if num_ctas > 1 and config.get("REGISTER_STORE", 0) == 2:
            return True  # compute_bound rejects it: STORE_LAYOUT spans one CTA's tile
        group_size_m = config.get("GROUP_SIZE_M", 1)
        tiles_m, tiles_n = cdiv(M, config["BLOCK_M"]), cdiv(N, config["BLOCK_N"])
        if group_size_m > 1 and (
            tiles_n == 1
            or any(tiles_m <= g < group_size_m for g in SEARCH_SPACE["GROUP_SIZE_M"])
        ):
            # From the tile-row count up every GROUP_SIZE_M walks the tiles M-first, and with one
            # tile column every value gives the same order: keep only the smallest such value.
            return True
        if compute_bound:
            if num_buffers < 2 or k_tiles < 4:
                return True  # compute_bound needs a 2-deep pipeline and 4 K tiles
            return num_buffers > k_tiles - 2  # the wrapper clamps it there anyway
        return num_buffers > k_tiles  # the wrapper clamps it there anyway

    return make_case, should_skip


@kernel(
    "GEMM-A16W16-PERSISTENT",
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    split_count=a16w16_persistent_split_count,
)
def gemm_a16w16_persistent(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a16w16", M, N, K, "TN", backend, persistent=True)

    def should_skip(config):
        if backend == "triton":
            return config.get("NUM_KSPLIT", 1) != 1  # the wrapper forces NUM_KSPLIT=1
        block_k = config["BLOCK_K"]
        num_buffers = config.get("NUM_BUFFERS", 2)
        k_tiles = cdiv(cdiv(K, config.get("NUM_KSPLIT", 1)), block_k)
        if block_k % 32:
            return True  # 16x16x32 instructions
        if num_buffers < 2:
            return True  # the wrapper raises it to 2 anyway
        return num_buffers > k_tiles + 1  # the wrapper clamps it there anyway

    return make_case, should_skip


@kernel("GEMM-A16W16-ATOMIC", backend_kwarg=False)
def gemm_a16w16_atomic(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a16w16", M, N, K, "TN", backend, atomic=True)
    return make_case, None


@kernel(
    "GEMM-A16W32",
    bits=(16, 48),
    hbm_bits=(16, 32, 16),
    backend_kwarg=False,
    vector_tiles=True,
)
def gemm_a16w32(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    # w_split: the call gives the bf16 terms too; kernel_type None: every weight rotates
    make_case = bench_case("bench_gemm_a16w32", M, N, K, True, None)

    def should_skip(config):
        if config.get("kernel_type") != "bandwidth_bound":
            # tl.dot in the bf16x3 kernel needs blocks of 16 or more in each dimension.
            return min(config[f"BLOCK_SIZE_{d}"] for d in "MNK") < 16
        # The fp32 FMA kernel computes one row of W in each program (BLOCK_SIZE_N 1),
        # with no split-K and no tile swizzle. It keeps a BLOCK_SIZE_M x BLOCK_SIZE_K
        # fp32 sum: at most 256 values per thread of a wave64, as exceeds_registers.
        return (
            config["BLOCK_SIZE_N"] != 1
            or config.get("NUM_KSPLIT", 1) != 1
            or config.get("GROUP_SIZE_M", 1) != 1
            or config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            > 256 * 64 * config["num_warps"]
        )

    return make_case, should_skip


@kernel("GEMM-A16W16-gated", backend_kwarg=False, bounds=(64, 128, 256, 512, 2048))
def gemm_a16w16_gated(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a16w16_gated", M, N, K, "TN")
    return make_case, None


@kernel(
    "GEMM-A16W8_BLOCKSCALE",
    bits=(16, 8),
    backend_kwarg=False,
    split_count=splitk_params_count,
)
def gemm_a16w8_blockscale(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a16w8_blockscale", M, N, K, "TN")

    def should_skip(config):
        return config["BLOCK_SIZE_K"] != 128  # the scale block is 128 wide

    return make_case, should_skip


@kernel(
    "GEMM-A16W8_BLOCKSCALE_PRESHUFFLED",
    bits=(16, 8),
    backend_kwarg=False,
    split_count=splitk_params_count,
)
def gemm_a16w8_blockscale_preshuffle(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case(
        "bench_gemm_a16w8_blockscale", M, N, K, "TN", preshuffle=True
    )

    def should_skip(config):
        return config["BLOCK_SIZE_K"] != 128  # the scale block is 128 wide

    return make_case, should_skip


@kernel("GEMM-A16WFP4", bits=(16, 4), backend_kwarg=False, split_count=fp4_split_count)
def gemm_a16wfp4(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a16wfp4", M, N, K, "TN", False)
    return make_case, None


# The kernel dequantizes the int4 weight tile to 16 bits before it goes to LDS.
@kernel(
    "GEMM-A16W4",
    bits=(16, 16),
    hbm_bits=(16, 4, 16),
    backend_kwarg=False,
    split_count=splitk_params_count,
)
def gemm_a16w4(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]

    def make_case(bencher):
        import torch

        from op_tests.op_benchmarks.triton.bench_gemm_a16w4 import make_bench_case

        # Group 128; a K that is not a multiple of 128 gets per-channel scales.
        return make_bench_case(bencher, M, N, K, torch.bfloat16, 128)

    def should_skip(config):
        # tl.dot needs blocks of 16 or more in each dimension.
        block = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K")
        return min(config[key] for key in block) < 16

    return make_case, should_skip


@kernel(
    "GEMM-A8W8",
    bits=(8, 8),
    gluon_archs=("gfx950",),
    split_count=triton_splitk_params_count,
)
def gemm_a8w8(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a8w8", M, N, K, "TN", False, backend)
    return make_case, None


@kernel("GEMM-A8W8_PRESHUFFLED", bits=(8, 8), split_count=splitk_params_count)
def gemm_a8w8_preshuffle(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a8w8", M, N, K, "TN", True, backend)

    def should_skip(config):
        return config["BLOCK_SIZE_N"] % 16 != 0 or config["BLOCK_SIZE_K"] % 32 != 0

    return make_case, should_skip


@kernel(
    "GEMM-A8W8_BLOCKSCALE",
    bits=(8, 8),
    gluon_archs=("gfx950", "gfx1250", "gfx1250-strict"),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_candidates={
        "num_stages": [2, 3, 4, 6]
    },  # gfx950 gluon reads it as NUM_STAGES, at least 2
    split_count=splitk_params_count,
)
def gemm_a8w8_blockscale(shape, backend):
    from aiter.ops.triton.utils._triton import arch_info

    arch = arch_info.get_arch()
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a8w8_blockscale", M, N, K, "TN", False, backend)

    def should_skip(config):
        if config["BLOCK_SIZE_K"] != 128:
            return True  # the scale block is 128 wide
        if (
            backend == "gluon" and arch == "gfx950"
        ):  # that kernel has three fixed tiles, 4 warps
            tile = (config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"])
            return (
                tile not in {(64, 128), (128, 128), (128, 256)}
                or config["num_warps"] != 4
            )
        return False

    return make_case, should_skip


@kernel(
    "GEMM-A8W8_BLOCKSCALE_PRESHUFFLED",
    bits=(8, 8),
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    split_count=splitk_params_count,
)
def gemm_a8w8_blockscale_preshuffle(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a8w8_blockscale", M, N, K, "TN", True, backend)

    def should_skip(config):
        return config["BLOCK_SIZE_K"] != 128  # the scale block is 128 wide

    return make_case, should_skip


@kernel("GEMM-A8W8_PER_TOKEN_SCALE", bits=(8, 8), backend_kwarg=False)
def gemm_a8w8_per_token_scale(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a8w8_per_token_scale", M, N, K, "TN")
    return make_case, None


def ptpc_cta_split(config):
    """The PTPC wrapper takes CTAS_M CTAs along M, or (CTAS_M=0) the cluster_shape split."""
    if config.get("CTAS_M", 0):
        # should_skip rejects a CTAS_M that does not divide num_ctas
        return config["CTAS_M"], max(config["num_ctas"] // config["CTAS_M"], 1)
    return cluster_cta_split(config)


def a8w8_ptpc_subspaces(lists):
    """One product per kernel_type and cluster use of the gfx1250 gluon PTPC GEMM, without the keys it ignores."""
    pin = lambda **kw: {k: kw.get(k, v) for k, v in lists.items()}  # noqa: E731
    single, cluster = [v for v in lists["num_ctas"] if v == 1], [v for v in lists["num_ctas"] if v > 1]
    # every kernel_type but bandwidth_bound reads B2B_WMMA; only compute_bound_persistent reads PARTIAL_M and SKIP_IDLE
    only_persistent = {"PARTIAL_M": [0], "SKIP_IDLE": [0]}
    spaces = []
    for kernel_type in lists["kernel_type"]:
        # XCD_REMAP and SPLIT_TAIL run on single CTAs only, CTAS_M on clusters only
        single_pins = dict(num_ctas=single, CTAS_M=[0])
        cluster_pins = dict(num_ctas=cluster, XCD_REMAP=[0], SPLIT_TAIL=[0])
        if kernel_type == "bandwidth_bound":
            pins = dict(only_persistent, B2B_WMMA=[0], SPLIT_TAIL=[0], XCD_REMAP=[0])
        elif kernel_type == "compute_bound":
            pins = dict(only_persistent)
        elif kernel_type == "sliced_k":
            # sliced_k splits K over the warps (no WARPS_N) and forces NUM_KSUB=1
            pins = dict(only_persistent, SPLIT_TAIL=[0], NUM_KSUB=[1], WARPS_N=lists["WARPS_N"][:1])
        else:
            # compute_bound_persistent: a cluster and two K sub-steps; its own FUSED_LOAD and store defaults
            pins = dict(NUM_KSUB=[2], FUSED_LOAD=[1], REGISTER_STORE=[2])
            single_pins = None
        for extra in (single_pins, cluster_pins):
            if extra is not None:
                spaces.append(pin(kernel_type=[kernel_type], **{**pins, **extra}))
    return [{k: v for k, v in sp.items() if k in lists} for sp in spaces if all(sp.values())]


@kernel(
    "GEMM-A8W8-PTPC",
    bits=(8, 8),
    cta_split=ptpc_cta_split,
    gluon_subspaces=a8w8_ptpc_subspaces,
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    # vLLM passes w_k_tail_negated=True: the wrapper then never splits K and never pre-negates x
    gluon_ignored_keys=("NUM_KSPLIT", "PRE_NEG"),
    # The decode sweep (M <= 1024) leaves out what no shipped PTPC config up to M=1024 picks: waves_per_eu,
    # GROUP_SIZE_M and SCALE_TDM stay at 0, 0, 1; no 1- or 8-warp, BLOCK_K=128, BLOCK_N>1024 or TDM-store (0) configs.
    gluon_candidates={
        "kernel_type": [
            "bandwidth_bound",
            "compute_bound",
            "sliced_k",
            "compute_bound_persistent",
        ],
        "BLOCK_N": [16, 32, 64, 128, 256, 512, 1024],
        "BLOCK_K": [256, 512, 1024],
        "num_warps": [2, 4],
        "NUM_BUFFERS": [1, 2, 3, 4, 6, 8],
        "REGISTER_STORE": [1, 2, 3],
        "CTAS_M": [0, 1, 2, 4],
        "waves_per_eu": [0],
        "GROUP_SIZE_M": [0],
        "SCALE_TDM": [1],
    },
)
def gemm_a8w8_ptpc(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case(
        "bench_gemm_a8w8", M, N, K, "TN", False, backend, w_k_tail_negated=True
    )

    from space import bound_class

    bound = bound_class(KERNELS["gemm_a8w8_ptpc"], shape, "gfx1250")

    def should_skip(config):
        from space import MAX_ACC_PER_THREAD

        from aiter.ops.triton._gluon_kernels.common.utils import cluster_shape
        from aiter.ops.triton.gemm.basic.gemm_a8w8 import (
            _split_tail_plan,
            gemm_a8w8_neg_k_start,
        )
        from aiter.ops.triton.utils._triton.arch_info import _LDS_CAP_BYTES
        from aiter.ops.triton.utils.device_info import get_num_sms

        kernel_type = config["kernel_type"]
        bandwidth, sliced = kernel_type == "bandwidth_bound", kernel_type == "sliced_k"
        persistent = kernel_type == "compute_bound_persistent"
        block_m, block_n, block_k = config["BLOCK_M"], config["BLOCK_N"], config["BLOCK_K"]
        num_warps, warps_n = config["num_warps"], config["WARPS_N"]
        num_ctas, ctas_m_cfg = config["num_ctas"], config["CTAS_M"]
        num_buffers, num_ksub = config["NUM_BUFFERS"], config["NUM_KSUB"]
        if persistent and bound != "compute":
            return True  # the shipped files pick the persistent kernel from M=2048 on only
        if bandwidth and bound != "memory":
            return True  # no shipped file picks bandwidth_bound outside the weight-streaming M range
        if bound != "compute" and config.get("B2B_WMMA", 0):
            return True  # back-to-back WMMA issue: picked by a compute-bound bucket only (M=1024)
        if bound == "memory" and config["FUSED_LOAD"]:
            return True  # no weight-streaming (memory-bound) shipped bucket picks FUSED_LOAD
        if bound is None and block_m < 64:
            return True  # every M tile row reads the whole weight; shipped mid-M buckets pick 64 rows or more
        if bound != "memory" and num_buffers > 4:
            return True  # deeper rings are picked by weight-streaming (memory-bound) buckets only
        if block_k % 128 or gemm_a8w8_neg_k_start(K) % block_k:
            return True  # 16x16x128 WMMA; the wrapper asserts BLOCK_K divides the sign change column
        if block_m < 16 or block_n < 16:
            return True  # below one 16x16 WMMA tile
        if ctas_m_cfg and (num_ctas % ctas_m_cfg or ctas_m_cfg == cluster_shape(num_ctas, block_m, block_n)[0]):
            return True  # the wrapper asserts CTAS_M divides num_ctas; the auto split is CTAS_M=0
        ctas_m, ctas_n = ptpc_cta_split(config)
        cta_m, cta_n = block_m // ctas_m, block_n // ctas_n
        if cta_m < 16 or cta_n < 16:
            return True  # a CTA share below one 16x16 WMMA tile
        if not sliced and (warps_n > num_warps or cta_n < 16 * warps_n or cta_m < 16 * (num_warps // warps_n)):
            return True  # the wrapper caps WARPS_N at num_warps; smaller shares repeat the WMMA of other warps
        if num_ksub == 2 and block_k % 256:
            return True  # each K sub-step must be a multiple of 128
        k_stages = cdiv(K, block_k)
        in_flight = k_stages - gemm_a8w8_neg_k_start(K) // block_k + bandwidth
        if num_buffers > min(k_stages, in_flight):
            return True  # the wrapper clamps it there anyway
        if num_buffers < 2 and (not bandwidth or num_ctas > 1):
            return True  # the wrapper falls back to bandwidth_bound; a bandwidth_bound cluster needs 2
        if sliced and config["REGISTER_STORE"] in (2, 3):
            return True  # the wrapper runs register store 1 for sliced_k
        if sliced and (block_k % (128 * num_warps) or cta_m * cta_n // 32 > MAX_ACC_PER_THREAD["gfx1250"]):
            return True  # each wave takes one 128-deep K slice and holds the whole CTA tile in fp32
        if sliced and num_warps * cta_m * cta_n * 4 > _LDS_CAP_BYTES["gfx1250"]:
            return True  # the K-slice sum keeps num_warps fp32 copies of the CTA tile in LDS
        if config.get("SPLIT_TAIL", 0) and _split_tail_plan(
            cdiv(M, block_m) * cdiv(N, block_n), get_num_sms(), block_m, block_n
        ) is None:
            return True  # the wrapper splits no tail here: the same kernel as SPLIT_TAIL=0
        if config.get("XCD_REMAP", 0) and cdiv(M, block_m) * cdiv(N, block_n) <= config["XCD_REMAP"]:
            return True  # at most one tile per XCD: the remap gives every tile its own XCD anyway
        if persistent:
            partial = M % block_m
            if config.get("PARTIAL_M", 0) != bool(partial) or (partial and partial % cta_m):
                return True  # the wrapper runs compute_bound, or PARTIAL_M changes nothing
            rem_n = N - (cdiv(N, block_n) - 1) * block_n
            idle = (partial and cdiv(partial, cta_m) < ctas_m) or cdiv(rem_n, cta_n) < ctas_n
            return bool(config.get("SKIP_IDLE", 0)) and not idle  # no CTA is idle: SKIP_IDLE changes nothing
        return False

    return make_case, should_skip


@kernel("GEMM-A8WFP4", bits=(8, 4), backend_kwarg=False)
def gemm_a8wfp4(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a8wfp4", M, N, K, "TN")

    def should_skip(config):
        if config.get("NUM_KSPLIT", 1) == 1:
            return False
        if M > 128:
            return True  # the wrapper asserts one split
        return M < config["BLOCK_SIZE_M"]  # the wrapper sets one split

    return make_case, should_skip


@kernel(
    "GEMM-AFP4WFP4",
    bits=(4, 4),
    gluon_archs=("gfx950",),
    split_count=fp4_split_count,
)
def gemm_afp4wfp4(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_afp4wfp4", M, N, K, "TN", False, backend)

    def should_skip(config):
        if backend == "gluon":
            # the gluon wrapper launches every split, also the ones that get no K
            return fp4_split_count(config, shape, backend) < config["NUM_KSPLIT"]
        return (
            config["BLOCK_SIZE_K"] < 128
        )  # the triton wrapper raises it to 128 anyway

    return make_case, should_skip


@kernel(
    "GEMM-A16WFP4",
    bits=(16, 4),
    hbm_bits=(16, 4, 32),
    backend_kwarg=False,
)
def gemm_afp4wfp4_pre_quant_atomic(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    make_case = bench_case("bench_gemm_a16wfp4", M, N, K, "TN", True)

    def should_skip(config):
        # the atomic path gives every split the whole K, so only the first split does work
        return config.get("NUM_KSPLIT", 1) > 1

    return make_case, should_skip


@kernel(
    "GEMM-AFP4WFP4_PRESHUFFLED",
    bits=(4, 4),
    cta_split=cluster_cta_split,
    split_count=fp4_split_count,
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    backend_kwarg=False,
    bounds=(4, 8, 16, 31, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192),
)
def gemm_afp4wfp4_preshuffle(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]
    # the preshuffle wrapper takes no backend: it picks it by arch
    make_case = bench_case("bench_gemm_afp4wfp4", M, N, K, "TN", True, None)

    def should_skip(config):
        block_m, block_n, block_k = (
            config["BLOCK_SIZE_M"],
            config["BLOCK_SIZE_N"],
            config["BLOCK_SIZE_K"],
        )
        ctas_m, ctas_n = cluster_cta_split(config)
        cta_m, cta_n = (
            block_m // ctas_m,
            block_n // ctas_n,
        )  # one CTA's share of the tile
        if (M < 32) != (block_m <= 16):
            return True  # x_scales are un-shuffled below M=32: BLOCK_SIZE_M <= 16 there, >= 32 above
        if M >= 32 and (cta_m < 32 or cta_m % 32):
            return True  # preshuffled scales come in 32-row stripes per CTA
        if cta_n % 32:
            return True  # w_scales come in 32-row stripes per CTA
        if backend == "triton":
            return block_k < 128  # the triton wrapper raises it to 128 anyway
        if block_k % 256 or K % block_k:
            return True  # the TDM kernel needs 256-wide K tiles that divide K
        if config["num_warps"] not in (2, 4, 8):
            return True  # the only warp layouts the kernel has
        k_tiles = K // block_k
        return config["NUM_BUFFERS"] > k_tiles  # the wrapper clamps it there anyway

    return make_case, should_skip


@kernel(
    "GEMM-AFP8WFP8_PRESHUFFLED",
    bits=(8, 8),
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    split_count=triton_splitk_params_count,
)
def gemm_afp8wfp8_preshuffle(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]

    def make_case(bencher):
        import torch

        from op_tests.op_benchmarks.triton.bench_gemm_afp8wfp8 import make_bench_case

        # 1x128 x scales, transposed as per_group_quant_hip(transpose_scale=True) makes them
        return make_bench_case(
            bencher, M, N, K, torch.bfloat16, True, backend, 128, True
        )

    def should_skip(config):
        if backend != "gluon":
            return False
        block_k = config["BLOCK_SIZE_K"]
        num_buffers = config["NUM_BUFFERS"]
        k_tiles = cdiv(cdiv(K, config.get("NUM_KSPLIT", 1)), block_k)
        if block_k % 128:
            return True  # 128-wide K tiles
        if config["BLOCK_SIZE_N"] % 16:
            return True  # the preshuffled B descriptor is indexed in N // 16
        if num_buffers < 2:
            return True  # the wrapper raises it to 2 anyway
        if num_buffers > k_tiles + 1:
            return True  # the wrapper clamps it there anyway
        clusters = config.get("CTAS_M", 1) * config.get("CTAS_N", 1) > 1
        return (
            clusters and config.get("kernel_type") != "bandwidth_bound"
        )  # clusters only there

    return make_case, should_skip


@kernel(
    "GEMM-AFP8WFP8_A32_W1X32",
    bits=(8, 8),
    backend_kwarg=False,
    split_count=a32_w1x32_split_count,
)
def gemm_afp8wfp8_a32_w1x32(shape, backend):
    M, N, K = shape["M"], shape["N"], shape["K"]

    def make_case(bencher):
        import torch

        from op_tests.op_benchmarks.triton.bench_gemm_afp8wfp8 import make_bench_case

        # MXFP8: 1x32 E8M0 x scales (not transposed) and 1x32 weight scales
        return make_bench_case(
            bencher, M, N, K, torch.bfloat16, False, None, 32, False, (1, 32)
        )

    def should_skip(config):
        if config["BLOCK_SIZE_K"] < 64:
            return True  # the kernel asserts BLOCK_SIZE_K >= 64
        if config["NUM_KSPLIT"] == 1:
            # the split-K reduce keys are unused without split-K
            return config["FUSED_SPLITK"] or config["REDUCE_BLOCK_SIZE_M"] != 32
        return False

    return make_case, should_skip
