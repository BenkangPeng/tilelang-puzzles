import torch

import tilelang
import tilelang.language as T
from tilelang.env import env

from common.utils import rand_torch_tensor


tilelang.disable_cache()


def run_gemm():
    @tilelang.jit
    def gemm(
        A,
        B,
        block_M: int = 128,
        block_N: int = 128,
        block_K: int = 32,
    ):
        M, N, K = T.const("M, N, K")

        A: T.Tensor[[M, K], T.float16]
        B: T.Tensor[[K, N], T.float16]

        C = T.empty((M, N), T.float16)

        # grid.x = M // block_M; grid.y = N // block_N
        # bx对应threadblock.x, by对应threadblock.y
        with T.Kernel(T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=128) as (
            bx,
            by,
        ):
            A_shared = T.alloc_shared((block_M, block_K), A.dtype)
            B_shared = T.alloc_shared((block_K, block_N), B.dtype)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                # 以下为简写，完整的写法(可替换运行):
                # T.copy(A[bx * block_M : bx * block_M + block_M, k * block_K : k * block_K + block_K], A_shared)
                # 表示将A矩阵的, row bx * block_M to row bx * block_M + block_M , column k * block_K to column k * block_K + block_K
                # 中的元素，copy to A_shared
                # 因为拷贝的范围可由A_shared size推导，因此可简写成:
                T.copy(A[bx * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, by * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[bx * block_M, by * block_N])
        return C

    A = rand_torch_tensor((2048, 4096), torch.float16)
    B = rand_torch_tensor((4096, 2048), torch.float16)
    C = gemm(A, B)
    C_torch = torch.matmul(A, B)
    print("Check GEMM result: ", torch.allclose(C, C_torch, atol=1e-3))
    print(C.shape)
    print(C_torch.shape)


if __name__ == "__main__":
    print("Installed TileLang version: ", tilelang.__version__)
    print("Installed TileLang Python path: ", tilelang.__path__)
    print("Current CUDA Path: ", env.CUDA_HOME)

    print("*************")
    print("Start torch.utils.collect_env ...")
    torch.utils.collect_env.main()

    print("*************")
    print("Start compiling & running a simple GEMM kernel")
    run_gemm()
