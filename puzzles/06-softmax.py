"""
Puzzle 06: Softmax
==============
Softmax is the first fundermental NN operator we learn in this tutorial.

Category: ["official"]
Difficulty: ["medium"]
"""

import tilelang
import tilelang.language as T
import torch

from common.utils import bench_puzzle, test_puzzle

r"""
Softmax operator goes a little beyond the reduce sum. We also need to use serial loop to
accumulate the summation. And we need to perform an element-wise exp operation on each element
at the same time.

Note that softmax needs to be computed in numerically stable form as in Python. To achieve this,
we need to subtract the maximum value of each row from all elements in that row
before applying the exponential function.

HINT:
1. Use `T.fill` to set the initial value of the buffer. `T.clear` sets all elements to zero by
default, which may not be what you want.

3.We recommend not using `T.exp` but instead using `T.exp2`. You need the identity

.. math::
    \exp(x) = 2^{\log_2(e) x}

The constant log2_e is provided.

BONUS: Use "Online Softmax" algorithm to implement optimized softmax. This is also a core idea of
FlashAttention algorithm. Through this, we can implement softmax with only two passes / loops.

06-1: Softmax.

Inputs:
    A: Tensor([N, M], float32)  # input tensor
    N: int   # size of the tensor. 1 <= N <= 4096
    M: int   # size of the tensor. 1 <= M <= 16384

Output:
    B: Tensor([N, M], float32)  # output tensor

Intermediates:
    MAX: float32  # max value of each row
    SUM: float32  # summation of each row

Definition:
    for i in range(N):
        SUM = 0
        MAX = -inf
        for j in range(M):
            MAX = max(A[i, j], MAX)
        for j in range(M):
            B[i, j] = exp(A[i, j] - MAX)
            SUM += B[i, j]
        for j in range(M):
            B[i, j] /= SUM
"""


def ref_softmax(A: torch.Tensor):
    assert len(A.shape) == 2
    assert A.dtype == torch.float32
    return torch.softmax(A, dim=1)

# NOTE: My notes of online softmax located in docs/zh/6.softmax/3.my-notes.md.

@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    },
)
def tl_softmax_naive(A, BLOCK_N: int, BLOCK_M: int):
    """ "Naive implementation of softmax by using 3 passes."""

    log2_e = 1.44269504
    N, M = T.const("N, M")
    dtype = T.float32
    A: T.Tensor((N, M), dtype)
    B = T.empty((N, M), dtype)

    # TODO: Implement this function
    with T.Kernel(N // BLOCK_N, threads=256) as bx:
        A_local = T.alloc_fragment((BLOCK_N, BLOCK_M), dtype=dtype)
        B_local = T.alloc_fragment((BLOCK_N, BLOCK_M), dtype=dtype)
        MAX_ = T.alloc_fragment((BLOCK_N,), dtype=dtype)
        T.fill(MAX_, -T.infinity(dtype))

        # Pass1: 求每一行的最大值
        for i in T.Serial(M // BLOCK_M):
            T.copy(A[bx * BLOCK_N, i * BLOCK_M], A_local)
            T.reduce_max(A_local, MAX_, dim=1, clear=False)

        # Pass2: 求每一行的和
        SUM = T.alloc_fragment((BLOCK_N,), dtype=dtype)
        T.clear(SUM)

        for i in T.Serial(M // BLOCK_M):
            T.copy(A[bx * BLOCK_N, i * BLOCK_M], A_local)
            for bn, bm in T.Parallel(BLOCK_N, BLOCK_M):
                B_local[bn, bm] = T.exp2(log2_e * (A_local[bn, bm] - MAX_[bn]))
            T.reduce_sum(B_local, SUM, dim=1, clear=False)

        # Pass3: 归一化写出
        for i in T.Serial(M // BLOCK_M):
            T.copy(A[bx * BLOCK_N, i * BLOCK_M], A_local)
            for bn, bm in T.Parallel(BLOCK_N, BLOCK_M):
                B_local[bn, bm] = T.exp2(log2_e * (A_local[bn, bm] - MAX_[bn])) / SUM[bn]
            T.copy(B_local, B[bx * BLOCK_N, i * BLOCK_M])

    return B


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    },
)
def tl_softmax_online(A, BLOCK_N: int, BLOCK_M: int):
    """Online softmax by using 2 passes."""

    log2_e = 1.44269504
    N, M = T.const("N, M")
    dtype = T.float32
    A: T.Tensor((N, M), dtype)
    B = T.empty((N, M), dtype)

    # TODO: Implement this function
    with T.Kernel(N // BLOCK_N, threads=256) as bx:
        A_local = T.alloc_fragment((BLOCK_N, BLOCK_M), dtype=dtype)
        B_local = T.alloc_fragment((BLOCK_N, BLOCK_M), dtype=dtype)

        # 之前的block + 当前block 中A的max (global running max)
        cur_A_max = T.alloc_fragment((BLOCK_N,), dtype=dtype)
        # 当前block 自己的max
        cur_block_max = T.alloc_fragment((BLOCK_N,), dtype=dtype)
        cur_A_exp = T.alloc_fragment((BLOCK_N, BLOCK_M), dtype=dtype)
        cur_A_exp_sum = T.alloc_fragment((BLOCK_N,), dtype=dtype)

        # SUM = \sum(exp(xi - cur_A_max))
        SUM = T.alloc_fragment((BLOCK_N,), dtype=dtype)

        T.fill(cur_A_max, -T.infinity(dtype))
        T.clear(SUM)
        # T.clear(B_local) # 这个T.clear没必要，因为在读B_local之前，就会写一遍B_local

        for i in T.Serial(M // BLOCK_M):
            T.copy(A[bx * BLOCK_N, i * BLOCK_M], A_local)

            # current block的max
            T.reduce_max(A_local, cur_block_max, dim=1, clear=True)  # clear=True, 每次迭代都清零

            # FlashAttention 风格在线更新：先缩放旧的 SUM，再更新 running max
            for j in T.Parallel(BLOCK_N):
                # 保存之前的block的max value, cur_A_max将会被刷新
                m_prev = cur_A_max[j]
                # update the max value
                cur_A_max[j] = T.max(m_prev, cur_block_max[j])
                # Update/Scale the sum of previous blocks
                # S = S_old * exp(m - m_cur)
                SUM[j] = SUM[j] * T.exp2(log2_e * (m_prev - cur_A_max[j]))

            # 对当前block的每一个元素做指数运算：exp(A - max) = exp2(log2_e * (A-max))
            for bn, bm in T.Parallel(BLOCK_N, BLOCK_M):
                cur_A_exp[bn, bm] = T.exp2(log2_e * (A_local[bn, bm] - cur_A_max[bn]))

            T.reduce_sum(cur_A_exp, cur_A_exp_sum, dim=1, clear=True)

            for j in T.Parallel(BLOCK_N):
                SUM[j] += cur_A_exp_sum[j]

        for i in T.Serial(M // BLOCK_M):
            T.copy(A[bx * BLOCK_N, i * BLOCK_M], A_local)
            for bn, bm in T.Parallel(BLOCK_N, BLOCK_M):
                B_local[bn, bm] = T.exp2(log2_e * (A_local[bn, bm] - cur_A_max[bn])) / SUM[bn]

            T.copy(B_local, B[bx * BLOCK_N, i * BLOCK_M])

    return B


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    },
)
def tl_softmax_online_lse(A, BLOCK_N: int, BLOCK_M: int):
    """Online softmax with LSE by using 2 passes."""
    log2_e = 1.44269504
    N, M = T.const("N, M")
    dtype = T.float32
    A: T.Tensor((N, M), dtype)
    B = T.empty((N, M), dtype)

    with T.Kernel(N // BLOCK_N, threads=256) as bx:
        A_local = T.alloc_fragment((BLOCK_N, BLOCK_M), dtype=dtype)
        # 截止到目前block(包括当前block)每一行的最大值
        m_cur = T.alloc_fragment((BLOCK_N,), dtype=dtype)

        # 当前block的元素指数化
        # exp_local = exp(x_i - m_cur)
        exp_local = T.alloc_fragment((BLOCK_N, BLOCK_M), dtype=dtype)

        # 当前block的指数和(已减去m_cur)
        # $S_cur = \sum_{exp_local}$
        S_cur = T.alloc_fragment((BLOCK_N,), dtype=dtype)
        L = T.alloc_fragment((BLOCK_N,), dtype=dtype)

        T.fill(m_cur, -T.infinity(dtype))
        T.fill(L, -T.infinity(dtype))

        for i in T.Serial(M // BLOCK_M):
            T.copy(A[bx * BLOCK_N, i * BLOCK_M], A_local)
            T.reduce_max(A_local, m_cur, dim=1, clear=False)

            for j in T.Parallel(BLOCK_N):
                for k in T.Parallel(BLOCK_M):
                    exp_local[j, k] = T.exp2(log2_e * (A_local[j, k] - m_cur[j]))

            T.reduce_sum(exp_local, S_cur, dim=1, clear=True)

            for j in T.Parallel(BLOCK_N):
                # L'_{new} = log_2e \cdot m_{cur} +
                # log_2(2^{L'_{prev}-log_2e \cdot m_{cur}} + S_{cur})
                L[j] = log2_e * m_cur[j] + T.log2(T.exp2(L[j] - log2_e * m_cur[j]) + S_cur[j])

        B_local = T.alloc_fragment((BLOCK_N, BLOCK_M), dtype=dtype)
        for i in T.Serial(M // BLOCK_M):
            T.copy(A[bx * BLOCK_N, i * BLOCK_M], A_local)

            for j, k in T.Parallel(BLOCK_N, BLOCK_M):
                B_local[j, k] = T.exp2(log2_e * A_local[j, k] - L[j])
            T.copy(B_local, B[bx * BLOCK_N, i * BLOCK_M])

    return B


def run_softmax():
    N = 4096
    M = 16384
    BLOCK_N = 16
    BLOCK_M = 256

    print("\n=== Naive Softmax(3 passes) ===\n")
    test_puzzle(
        tl_softmax_naive,
        ref_softmax,
        {"N": N, "M": M, "BLOCK_N": BLOCK_N, "BLOCK_M": BLOCK_M},
    )
    bench_puzzle(
        tl_softmax_naive,
        ref_softmax,
        {"N": N, "M": M, "BLOCK_N": BLOCK_N, "BLOCK_M": BLOCK_M},
        bench_torch=True,
    )

    print("\n=== Online Softmax(2 passes) ===\n")
    test_puzzle(
        tl_softmax_online,
        ref_softmax,
        {"N": N, "M": M, "BLOCK_N": BLOCK_N, "BLOCK_M": BLOCK_M},
    )
    bench_puzzle(
        tl_softmax_online,
        ref_softmax,
        {"N": N, "M": M, "BLOCK_N": BLOCK_N, "BLOCK_M": BLOCK_M},
        bench_torch=True,
    )

    print("\n=== Online Softmax with LSE (2 passes) ===\n")
    test_puzzle(
        tl_softmax_online_lse,
        ref_softmax,
        {"N": N, "M": M, "BLOCK_N": BLOCK_N, "BLOCK_M": BLOCK_M},
    )
    bench_puzzle(
        tl_softmax_online_lse,
        ref_softmax,
        {"N": N, "M": M, "BLOCK_N": BLOCK_N, "BLOCK_M": BLOCK_M},
        bench_torch=True,
    )


if __name__ == "__main__":
    run_softmax()
