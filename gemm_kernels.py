import tvm
from tvm.script import tirx as Tx

from tvm.tirx.op_schedule.cuda.common import tma_shared_layout, SwizzleMode
from tvm.tir.layout import TileLayout, S, TLane, TCol, tid_in_wg as axis_tid_in_wg
from tvm.tirx.tile_scheduler import ClusterPersistentScheduler2D
from tvm.tirx.pipeline import PipelineState, MBarrier, TMABar, TCGen05Bar

SM_COUNT = 148  # B200
F16_SIZE = 2


# ======================================================================
# Step 1: Single-tile synchronous GEMM
#   M=128, N=128, K=64 — exactly one tile, no loops.
#   All threads sync-load GMEM->SMEM, one MMA, sync writeback.
# ======================================================================

def hgemm_v1(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @Tx.prim_func(tirx=True)
    def kernel(
        A: Tx.Buffer((M, K), a_type),
        B: Tx.Buffer((N, K), b_type),
        D: Tx.Buffer((M, N), d_type),
    ):
        # fmt: off
        with Tx.kernel():
            bx, by = Tx.cta_id([M // BLK_M, N // BLK_N], parent="kernel")
            wg_id = Tx.warpgroup_id([1], parent="cta")
            warp_id = Tx.warp_id([4], parent="warpgroup")
            lane_id = Tx.thread_id([32], parent="warp")

            pool = Tx.PoolAllocator()
            tmem_addr = pool.alloc((1,), "uint32")
            mma_bar = pool.alloc((1,), "uint64", align=8)
            pool.move_base_to(1024)
            Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
            Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
            pool.commit()

            if warp_id == 0:
                if lane_id == 0:
                    Tx.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
                Tx.ptx.tcgen05.alloc(Tx.address_of(tmem_addr), n_cols=512, cta_group=1)

            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.ptx.fence.mbarrier_init()
            Tx.cuda.cta_sync()

            tmem = Tx.decl_buffer((128, 512), "float32", scope="tmem", allocated_addr=0,
                                  layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

            m_st = Tx.meta_var(bx * BLK_M)
            n_st = Tx.meta_var(by * BLK_N)

            phase_mma: Tx.int32
            phase_mma = 0

            with Tx.cta():
                Tx.copy(Asmem[:, :], A[m_st : m_st + BLK_M, 0:BLK_K])
                Tx.copy(Bsmem[:, :], B[n_st : n_st + BLK_N, 0:BLK_K])
            Tx.cuda.cta_sync()
            Tx.ptx.tcgen05.fence.after_thread_sync()

            if warp_id == 0:
                with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                    Tx.gemm_async(
                        tmem[:, 0:BLK_N], Asmem[:, :], Bsmem[:, :],
                        accum=False, dispatch="tcgen05", cta_group=1
                    )
                    Tx.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1, cta_mask=1)

            Tx.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
            Tx.ptx.tcgen05.fence.after_thread_sync()

            Dreg_32b = Tx.alloc_local((BLK_N,), acc_type)
            Dreg_16b = Tx.alloc_local((BLK_N,), d_type)
            Dreg_wg = Dreg_32b.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@axis_tid_in_wg, 1)]))
            with Tx.warpgroup():
                Tx.copy(Dreg_wg[:, :], tmem[:, 0:BLK_N])
            with Tx.thread():
                Tx.cast(Dreg_16b[:], Dreg_32b[:])
                row = Tx.meta_var(m_st + warp_id * 32 + lane_id)
                Tx.copy(D[row, n_st : n_st + BLK_N], Dreg_16b[:])

            Tx.cuda.cta_sync()
            if warp_id == 0:
                Tx.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
                Tx.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel


# ======================================================================
# Step 2: K-loop — accumulate in TMEM
#   M=128, N=128, K=any multiple of 64.
# ======================================================================

def hgemm_v2(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @Tx.prim_func(tirx=True)
    def kernel(
        A: Tx.Buffer((M, K), a_type),
        B: Tx.Buffer((N, K), b_type),
        D: Tx.Buffer((M, N), d_type),
    ):
        # fmt: off
        with Tx.kernel():
            bx, by = Tx.cta_id([1, 1], parent="kernel")
            wg_id = Tx.warpgroup_id([1], parent="cta")
            warp_id = Tx.warp_id([4], parent="warpgroup")
            lane_id = Tx.thread_id([32], parent="warp")

            pool = Tx.PoolAllocator()
            tmem_addr = pool.alloc((1,), "uint32")
            mma_bar = pool.alloc((1,), "uint64", align=8)
            pool.move_base_to(1024)
            Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
            Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
            pool.commit()

            if warp_id == 0:
                if lane_id == 0:
                    Tx.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
                Tx.ptx.tcgen05.alloc(Tx.address_of(tmem_addr), n_cols=512, cta_group=1)

            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.ptx.fence.mbarrier_init()
            Tx.cuda.cta_sync()

            tmem = Tx.decl_buffer((128, 512), "float32", scope="tmem", allocated_addr=0,
                                  layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

            phase_mma: Tx.int32
            phase_mma = 0

            for k in Tx.serial(K_TILES):
                k_st = Tx.meta_var(k * BLK_K)
                with Tx.cta():
                    Tx.copy(Asmem[:, :], A[0:BLK_M, k_st : k_st + BLK_K])
                    Tx.copy(Bsmem[:, :], B[0:BLK_N, k_st : k_st + BLK_K])
                Tx.cuda.cta_sync()
                Tx.ptx.tcgen05.fence.after_thread_sync()

                if warp_id == 0:
                    with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                        Tx.gemm_async(
                            tmem[:, 0:BLK_N], Asmem[:, :], Bsmem[:, :],
                            accum=(k != 0), dispatch="tcgen05", cta_group=1
                        )
                        Tx.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1, cta_mask=1)

                Tx.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
                phase_mma = phase_mma ^ 1
                Tx.cuda.cta_sync()

            Tx.ptx.tcgen05.fence.after_thread_sync()
            Dreg_32b = Tx.alloc_local((BLK_N,), acc_type)
            Dreg_16b = Tx.alloc_local((BLK_N,), d_type)
            Dreg_wg = Dreg_32b.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@axis_tid_in_wg, 1)]))
            with Tx.warpgroup():
                Tx.copy(Dreg_wg[:, :], tmem[:, 0:BLK_N])
            with Tx.thread():
                Tx.cast(Dreg_16b[:], Dreg_32b[:])
                row = Tx.meta_var(warp_id * 32 + lane_id)
                Tx.copy(D[row, 0:BLK_N], Dreg_16b[:])

            Tx.cuda.cta_sync()
            if warp_id == 0:
                Tx.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
                Tx.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel


# ======================================================================
# Step 3: Spatial tiling — multi-CTA
#   M, N any multiples of 128, K any multiple of 64.
# ======================================================================

def hgemm_v3(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @Tx.prim_func(tirx=True)
    def kernel(
        A: Tx.Buffer((M, K), a_type),
        B: Tx.Buffer((N, K), b_type),
        D: Tx.Buffer((M, N), d_type),
    ):
        # fmt: off
        with Tx.kernel():
            bx, by = Tx.cta_id([M // BLK_M, N // BLK_N], parent="kernel")
            wg_id = Tx.warpgroup_id([1], parent="cta")
            warp_id = Tx.warp_id([4], parent="warpgroup")
            lane_id = Tx.thread_id([32], parent="warp")

            pool = Tx.PoolAllocator()
            tmem_addr = pool.alloc((1,), "uint32")
            mma_bar = pool.alloc((1,), "uint64", align=8)
            pool.move_base_to(1024)
            Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
            Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
            pool.commit()

            if warp_id == 0:
                if lane_id == 0:
                    Tx.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
                Tx.ptx.tcgen05.alloc(Tx.address_of(tmem_addr), n_cols=512, cta_group=1)

            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.ptx.fence.mbarrier_init()
            Tx.cuda.cta_sync()

            tmem = Tx.decl_buffer((128, 512), "float32", scope="tmem", allocated_addr=0,
                                  layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

            m_st = Tx.meta_var(bx * BLK_M)
            n_st = Tx.meta_var(by * BLK_N)

            phase_mma: Tx.int32
            phase_mma = 0

            for k in Tx.serial(K_TILES):
                k_st = Tx.meta_var(k * BLK_K)
                with Tx.cta():
                    Tx.copy(Asmem[:, :], A[m_st : m_st + BLK_M, k_st : k_st + BLK_K])
                    Tx.copy(Bsmem[:, :], B[n_st : n_st + BLK_N, k_st : k_st + BLK_K])
                Tx.cuda.cta_sync()
                Tx.ptx.tcgen05.fence.after_thread_sync()

                if warp_id == 0:
                    with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                        Tx.gemm_async(
                            tmem[:, 0:BLK_N], Asmem[:, :], Bsmem[:, :],
                            accum=(k != 0), dispatch="tcgen05", cta_group=1
                        )
                        Tx.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1, cta_mask=1)

                Tx.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
                phase_mma = phase_mma ^ 1
                Tx.cuda.cta_sync()

            Tx.ptx.tcgen05.fence.after_thread_sync()
            Dreg_32b = Tx.alloc_local((BLK_N,), acc_type)
            Dreg_16b = Tx.alloc_local((BLK_N,), d_type)
            Dreg_wg = Dreg_32b.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@axis_tid_in_wg, 1)]))
            with Tx.warpgroup():
                Tx.copy(Dreg_wg[:, :], tmem[:, 0:BLK_N])
            with Tx.thread():
                Tx.cast(Dreg_16b[:], Dreg_32b[:])
                row = Tx.meta_var(m_st + warp_id * 32 + lane_id)
                Tx.copy(D[row, n_st : n_st + BLK_N], Dreg_16b[:])

            Tx.cuda.cta_sync()
            if warp_id == 0:
                Tx.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
                Tx.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel


# ======================================================================
# Step 4: TMA async load + TMA store
# ======================================================================

def hgemm_v4(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K
    TMA_BYTES = (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_N))

    @Tx.prim_func(tirx=True)
    def kernel(
        A: Tx.Buffer((M, K), a_type),
        B: Tx.Buffer((N, K), b_type),
        D: Tx.Buffer((M, N), d_type),
    ):
        # fmt: off
        with Tx.kernel():
            bx, by = Tx.cta_id([M // BLK_M, N // BLK_N], parent="kernel")
            wg_id = Tx.warpgroup_id([1], parent="cta")
            warp_id = Tx.warp_id([4], parent="warpgroup")
            lane_id = Tx.thread_id([32], parent="warp")

            pool = Tx.PoolAllocator()
            tmem_addr = pool.alloc((1,), "uint32")
            tma_bar = pool.alloc((1,), "uint64", align=8)
            mma_bar = pool.alloc((1,), "uint64", align=8)
            pool.move_base_to(1024)
            Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
            Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
            pool.move_base_to(1024)
            Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout)
            pool.commit()

            if warp_id == 0:
                if lane_id == 0:
                    Tx.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
                    Tx.ptx.mbarrier.init(tma_bar.ptr_to([0]), 1)
                Tx.ptx.tcgen05.alloc(Tx.address_of(tmem_addr), n_cols=512, cta_group=1)

            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.ptx.fence.mbarrier_init()
            Tx.cuda.cta_sync()

            tmem = Tx.decl_buffer((128, 512), "float32", scope="tmem", allocated_addr=0,
                                  layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

            m_st = Tx.meta_var(bx * BLK_M)
            n_st = Tx.meta_var(by * BLK_N)

            phase_tma: Tx.int32
            phase_mma: Tx.int32
            phase_tma = 0
            phase_mma = 0

            @Tx.inline
            def tma_load(k_st):
                Tx.copy_async(
                    Asmem[:, :], A[m_st : m_st + BLK_M, k_st : k_st + BLK_K],
                    dispatch="tma", cta_group=1, mbar=tma_bar.ptr_to([0])
                )
                Tx.copy_async(
                    Bsmem[:, :], B[n_st : n_st + BLK_N, k_st : k_st + BLK_K],
                    dispatch="tma", cta_group=1, mbar=tma_bar.ptr_to([0])
                )
                Tx.ptx.mbarrier.arrive.expect_tx(tma_bar.ptr_to([0]), TMA_BYTES)

            @Tx.inline
            def mma(accum):
                Tx.ptx.mbarrier.try_wait(tma_bar.ptr_to([0]), phase_tma)
                Tx.ptx.tcgen05.fence.after_thread_sync()
                Tx.gemm_async(
                    tmem[:, 0:BLK_N], Asmem[:, :], Bsmem[:, :],
                    accum=accum, dispatch="tcgen05", cta_group=1
                )
                Tx.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1, cta_mask=1)
                Tx.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)

            if warp_id == 0:
                with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                    for k in Tx.serial(K_TILES):
                        k_st = Tx.meta_var(k * BLK_K)
                        tma_load(k_st)
                        mma(k != 0)
                        phase_tma = phase_tma ^ 1
                        phase_mma = phase_mma ^ 1

            Tx.cuda.cta_sync()
            Tx.ptx.tcgen05.fence.after_thread_sync()

            Dreg_32b = Tx.alloc_local((BLK_N,), acc_type)
            Dreg_16b = Tx.alloc_local((BLK_N,), d_type)
            Dreg_wg = Dreg_32b.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@axis_tid_in_wg, 1)]))
            Dreg_16b_wg = Dreg_16b.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@axis_tid_in_wg, 1)]))
            with Tx.warpgroup():
                Tx.copy(Dreg_wg[:, :], tmem[:, 0:BLK_N])
            with Tx.thread():
                Tx.cast(Dreg_16b[:], Dreg_32b[:])
            with Tx.warpgroup():
                Tx.copy(Dsmem[:, :], Dreg_16b_wg[:, :])
            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.cuda.cta_sync()
            if warp_id == 0:
                with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                    Tx.copy_async(D[m_st : m_st + BLK_M, n_st : n_st + BLK_N], Dsmem[:, :], dispatch="tma")
                    Tx.ptx.cp_async.bulk.commit_group()
                    Tx.ptx.cp_async.bulk.wait_group(0)

            Tx.cuda.cta_sync()
            if warp_id == 0:
                Tx.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
                Tx.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel


# ======================================================================
# Step 5: Software pipeline (PIPE_DEPTH=2)
# ======================================================================

def hgemm_v5(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K
    PIPE_DEPTH = 2
    PRE_NUM = min(PIPE_DEPTH, K_TILES)
    TMA_BYTES = (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_N))

    @Tx.prim_func(tirx=True)
    def kernel(
        A: Tx.Buffer((M, K), a_type),
        B: Tx.Buffer((N, K), b_type),
        D: Tx.Buffer((M, N), d_type),
    ):
        # fmt: off
        with Tx.kernel():
            bx, by = Tx.cta_id([M // BLK_M, N // BLK_N], parent="kernel")
            wg_id = Tx.warpgroup_id([1], parent="cta")
            warp_id = Tx.warp_id([4], parent="warpgroup")
            lane_id = Tx.thread_id([32], parent="warp")

            pool = Tx.PoolAllocator()
            tmem_addr = pool.alloc((1,), "uint32")
            tma_bar = pool.alloc((PIPE_DEPTH,), "uint64", align=8)
            mma_bar = pool.alloc((1,), "uint64", align=8)
            pool.move_base_to(1024)
            Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout)
            Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
            pool.move_base_to(1024)
            Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout)
            pool.commit()

            if warp_id == 0:
                if lane_id == 0:
                    Tx.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
                    for s in Tx.unroll(PIPE_DEPTH):
                        Tx.ptx.mbarrier.init(tma_bar.ptr_to([s]), 1)
                Tx.ptx.tcgen05.alloc(Tx.address_of(tmem_addr), n_cols=512, cta_group=1)

            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.ptx.fence.mbarrier_init()
            Tx.cuda.cta_sync()

            tmem = Tx.decl_buffer((128, 512), "float32", scope="tmem", allocated_addr=0,
                                  layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

            m_st = Tx.meta_var(bx * BLK_M)
            n_st = Tx.meta_var(by * BLK_N)

            phase_tma = Tx.alloc_local((PIPE_DEPTH,), "int32")
            for s in Tx.unroll(PIPE_DEPTH):
                phase_tma[s] = 0
            phase_mma: Tx.int32
            phase_mma = 0

            @Tx.inline
            def tma_load(stage, k_st):
                Tx.copy_async(
                    Asmem[stage, :, :], A[m_st : m_st + BLK_M, k_st : k_st + BLK_K],
                    dispatch="tma", cta_group=1, mbar=tma_bar.ptr_to([stage])
                )
                Tx.copy_async(
                    Bsmem[stage, :, :], B[n_st : n_st + BLK_N, k_st : k_st + BLK_K],
                    dispatch="tma", cta_group=1, mbar=tma_bar.ptr_to([stage])
                )
                Tx.ptx.mbarrier.arrive.expect_tx(tma_bar.ptr_to([stage]), TMA_BYTES)

            if warp_id == 0:
                with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                    for p in Tx.unroll(PRE_NUM):
                        tma_load(p, p * BLK_K)
                    for k in Tx.serial(K_TILES):
                        stage = Tx.meta_var(k % PIPE_DEPTH)
                        Tx.ptx.mbarrier.try_wait(tma_bar.ptr_to([stage]), phase_tma[stage])
                        phase_tma[stage] = phase_tma[stage] ^ 1
                        Tx.ptx.tcgen05.fence.after_thread_sync()
                        Tx.gemm_async(
                            tmem[:, 0:BLK_N], Asmem[stage, :, :], Bsmem[stage, :, :],
                            accum=(k != 0), dispatch="tcgen05", cta_group=1
                        )
                        Tx.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1, cta_mask=1)
                        Tx.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
                        phase_mma = phase_mma ^ 1
                        if k + PRE_NUM < K_TILES:
                            tma_load(stage, (k + PRE_NUM) * BLK_K)

            Tx.cuda.cta_sync()
            Tx.ptx.tcgen05.fence.after_thread_sync()

            Dreg_32b = Tx.alloc_local((BLK_N,), acc_type)
            Dreg_16b = Tx.alloc_local((BLK_N,), d_type)
            Dreg_wg = Dreg_32b.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@axis_tid_in_wg, 1)]))
            Dreg_16b_wg = Dreg_16b.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@axis_tid_in_wg, 1)]))
            with Tx.warpgroup():
                Tx.copy(Dreg_wg[:, :], tmem[:, 0:BLK_N])
            with Tx.thread():
                Tx.cast(Dreg_16b[:], Dreg_32b[:])
            with Tx.warpgroup():
                Tx.copy(Dsmem[:, :], Dreg_16b_wg[:, :])
            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.cuda.cta_sync()
            if warp_id == 0:
                with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                    Tx.copy_async(D[m_st : m_st + BLK_M, n_st : n_st + BLK_N], Dsmem[:, :], dispatch="tma")
                    Tx.ptx.cp_async.bulk.commit_group()
                    Tx.ptx.cp_async.bulk.wait_group(0)

            Tx.cuda.cta_sync()
            if warp_id == 0:
                Tx.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
                Tx.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel


# ======================================================================
# Step 6: Persistent kernel + tile scheduler
# ======================================================================

def hgemm_v6(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K
    PIPE_DEPTH = 2
    PRE_NUM = min(PIPE_DEPTH, K_TILES)
    TMA_BYTES = (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_N))

    @Tx.prim_func(tirx=True)
    def kernel(
        A: Tx.Buffer((M, K), a_type),
        B: Tx.Buffer((N, K), b_type),
        D: Tx.Buffer((M, N), d_type),
    ):
        # fmt: off
        with Tx.kernel():
            bx = Tx.cta_id([SM_COUNT], parent="kernel")
            wg_id = Tx.warpgroup_id([1], parent="cta")
            warp_id = Tx.warp_id([4], parent="warpgroup")
            lane_id = Tx.thread_id([32], parent="warp")

            pool = Tx.PoolAllocator()
            tmem_addr = pool.alloc((1,), "uint32")
            tma_bar = pool.alloc((PIPE_DEPTH,), "uint64", align=8)
            mma_bar = pool.alloc((1,), "uint64", align=8)
            pool.move_base_to(1024)
            Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout)
            Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
            pool.move_base_to(1024)
            Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout)
            pool.commit()

            if warp_id == 0:
                if lane_id == 0:
                    Tx.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
                    for s in Tx.unroll(PIPE_DEPTH):
                        Tx.ptx.mbarrier.init(tma_bar.ptr_to([s]), 1)
                Tx.ptx.tcgen05.alloc(Tx.address_of(tmem_addr), n_cols=512, cta_group=1)

            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.ptx.fence.mbarrier_init()
            Tx.cuda.cta_sync()

            tmem = Tx.decl_buffer((128, 512), "float32", scope="tmem", allocated_addr=0,
                                  layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

            phase_tma = Tx.alloc_local((PIPE_DEPTH,), "int32")
            for s in Tx.unroll(PIPE_DEPTH):
                phase_tma[s] = 0
            phase_mma: Tx.int32
            phase_mma = 0

            Dreg_32b = Tx.alloc_local((BLK_N,), acc_type)
            Dreg_16b = Tx.alloc_local((BLK_N,), d_type)
            Dreg_wg = Dreg_32b.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@axis_tid_in_wg, 1)]))
            Dreg_16b_wg = Dreg_16b.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@axis_tid_in_wg, 1)]))

            tile_scheduler = ClusterPersistentScheduler2D(
                "ts", num_m_tiles=M // BLK_M, num_n_tiles=N // BLK_N,
                l2_group_size=8, num_clusters=SM_COUNT
            )
            tile_scheduler.init(bx)
            while tile_scheduler.valid():
                m_st = Tx.meta_var(tile_scheduler.m_idx * BLK_M)
                n_st = Tx.meta_var(tile_scheduler.n_idx * BLK_N)

                @Tx.inline
                def tma_load(stage, k_st):
                    Tx.copy_async(
                        Asmem[stage, :, :], A[m_st : m_st + BLK_M, k_st : k_st + BLK_K],
                        dispatch="tma", cta_group=1, mbar=tma_bar.ptr_to([stage])
                    )
                    Tx.copy_async(
                        Bsmem[stage, :, :], B[n_st : n_st + BLK_N, k_st : k_st + BLK_K],
                        dispatch="tma", cta_group=1, mbar=tma_bar.ptr_to([stage])
                    )
                    Tx.ptx.mbarrier.arrive.expect_tx(tma_bar.ptr_to([stage]), TMA_BYTES)

                if warp_id == 0:
                    with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                        for p in Tx.unroll(PRE_NUM):
                            tma_load(p, p * BLK_K)
                        for k in Tx.serial(K_TILES):
                            stage = Tx.meta_var(k % PIPE_DEPTH)
                            Tx.ptx.mbarrier.try_wait(tma_bar.ptr_to([stage]), phase_tma[stage])
                            phase_tma[stage] = phase_tma[stage] ^ 1
                            Tx.ptx.tcgen05.fence.after_thread_sync()
                            Tx.gemm_async(
                                tmem[:, 0:BLK_N], Asmem[stage, :, :], Bsmem[stage, :, :],
                                accum=(k != 0), dispatch="tcgen05", cta_group=1
                            )
                            Tx.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1, cta_mask=1)
                            Tx.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
                            phase_mma = phase_mma ^ 1
                            if k + PRE_NUM < K_TILES:
                                tma_load(stage, (k + PRE_NUM) * BLK_K)

                Tx.cuda.cta_sync()
                Tx.ptx.tcgen05.fence.after_thread_sync()
                with Tx.warpgroup():
                    Tx.copy(Dreg_wg[:, :], tmem[:, 0:BLK_N])
                with Tx.thread():
                    Tx.cast(Dreg_16b[:], Dreg_32b[:])
                with Tx.warpgroup():
                    Tx.copy(Dsmem[:, :], Dreg_16b_wg[:, :])
                Tx.ptx.fence.proxy_async("shared::cta")
                Tx.cuda.cta_sync()
                if warp_id == 0:
                    with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                        Tx.copy_async(D[m_st : m_st + BLK_M, n_st : n_st + BLK_N], Dsmem[:, :], dispatch="tma")
                        Tx.ptx.cp_async.bulk.commit_group()
                        Tx.ptx.cp_async.bulk.wait_group(0)
                Tx.cuda.cta_sync()
                tile_scheduler.next_tile()

            if warp_id == 0:
                Tx.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
                Tx.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel


# ======================================================================
# Shared helper for Steps 7 and 8 (Warp Specialization, 1-CTA)
# ======================================================================

def _hgemm_warp_spec_single_cta(M, N, K, PIPE_DEPTH):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    MMA_N = BLK_N
    K_TILES = K // BLK_K
    EPI_N = 64
    TMEM_LD_N = 8
    WG_NUMBER = 2
    TMA_BYTES = (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, EPI_N))

    @Tx.prim_func(tirx=True)
    def kernel(
        A: Tx.Buffer((M, K), a_type),
        B: Tx.Buffer((N, K), b_type),
        D: Tx.Buffer((M, N), d_type),
    ):
        # fmt: off
        with Tx.kernel():
            bx = Tx.cta_id([SM_COUNT], parent="kernel")
            wg_id = Tx.warpgroup_id([WG_NUMBER], parent="cta")
            warp_id = Tx.warp_id([4], parent="warpgroup")
            lane_id = Tx.thread_id([32], parent="warp")

            pool = Tx.PoolAllocator()
            tmem_addr = pool.alloc((1,), "uint32")
            tma2mma = TMABar(pool, PIPE_DEPTH, "tma2mma")
            mma2tma = TCGen05Bar(pool, PIPE_DEPTH, "mma2tma")
            mma2ld = TCGen05Bar(pool, 1, "mma2ld")
            ld2mma = MBarrier(pool, 1, "ld2mma")
            pool.move_base_to(1024)
            Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout)
            Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
            Dsmem = pool.alloc((BLK_M, EPI_N), d_type, layout=D_layout)
            pool.commit()

            tma2mma.init(1)
            mma2tma.init(1)
            mma2ld.init(1)
            ld2mma.init(128)

            if wg_id == 0:
                if warp_id == 0:
                    Tx.ptx.tcgen05.alloc(Tx.address_of(tmem_addr), n_cols=512, cta_group=1)

            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.ptx.fence.mbarrier_init()
            Tx.cuda.cta_sync()

            tmem = Tx.decl_buffer((128, 512), "float32", scope="tmem", allocated_addr=0,
                                  layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

            tma_phase = PipelineState("tma", PIPE_DEPTH)
            mma_phase = PipelineState("mma", PIPE_DEPTH)
            ld_phase = PipelineState("ld", 1)
            wb_phase = PipelineState("wb", 1)
            tma_phase.init(is_producer=True)
            mma_phase.init(is_producer=False)
            ld_phase.init(is_producer=True)
            wb_phase.init(is_producer=False)

            tile_scheduler = ClusterPersistentScheduler2D(
                "ts", num_m_tiles=M // BLK_M, num_n_tiles=N // BLK_N,
                l2_group_size=8, num_clusters=SM_COUNT
            )
            tile_scheduler.init(bx)

            if wg_id == 1:
                if warp_id == 3:
                    with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                        while tile_scheduler.valid():
                            m_st = Tx.meta_var(tile_scheduler.m_idx * BLK_M)
                            n_st = Tx.meta_var(tile_scheduler.n_idx * BLK_N)
                            for k in Tx.serial(K_TILES):
                                k_st = Tx.meta_var(k * BLK_K)
                                stg = Tx.meta_var(tma_phase.stage)
                                mma2tma.wait(stg, tma_phase.phase)
                                Tx.copy_async(
                                    Asmem[stg, :, :], A[m_st : m_st + BLK_M, k_st : k_st + BLK_K],
                                    dispatch="tma", cta_group=1, mbar=tma2mma.ptr_to([stg])
                                )
                                Tx.copy_async(
                                    Bsmem[stg, :, :], B[n_st : n_st + BLK_N, k_st : k_st + BLK_K],
                                    dispatch="tma", cta_group=1, mbar=tma2mma.ptr_to([stg])
                                )
                                tma2mma.arrive(stg, TMA_BYTES)
                                tma_phase.move_to_next_stage()
                            tile_scheduler.next_tile()
                elif warp_id == 0:
                    with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                        while tile_scheduler.valid():
                            ld2mma.wait(0, ld_phase.phase)
                            ld_phase.move_to_next_stage()
                            for k in Tx.serial(K_TILES):
                                stg = Tx.meta_var(mma_phase.stage)
                                tma2mma.wait(stg, mma_phase.phase)
                                Tx.ptx.tcgen05.fence.after_thread_sync()
                                Tx.gemm_async(
                                    tmem[:, 0:MMA_N], Asmem[stg, :, :], Bsmem[stg, :, :],
                                    accum=(k != 0), dispatch="tcgen05", cta_group=1
                                )
                                mma2tma.arrive(stg, cta_group=1, cta_mask=1)
                                mma_phase.move_to_next_stage()
                            mma2ld.arrive(0, cta_group=1, cta_mask=1)
                            tile_scheduler.next_tile()
            else:
                Dreg_32b = Tx.alloc_local((TMEM_LD_N,), acc_type)
                Dreg_16b = Tx.alloc_local((EPI_N,), d_type)
                Dreg_32b_wg = Dreg_32b.view(128, TMEM_LD_N, layout=TileLayout(S[(128, TMEM_LD_N) : (1@axis_tid_in_wg, 1)]))
                Dreg_16b_wg = Dreg_16b.view(128, EPI_N, layout=TileLayout(S[(128, EPI_N) : (1@axis_tid_in_wg, 1)]))
                while tile_scheduler.valid():
                    m_st = Tx.meta_var(tile_scheduler.m_idx * BLK_M)
                    n_st = Tx.meta_var(tile_scheduler.n_idx * BLK_N)
                    mma2ld.wait(0, wb_phase.phase)
                    wb_phase.move_to_next_stage()
                    Tx.ptx.tcgen05.fence.after_thread_sync()

                    for epi in Tx.unroll(MMA_N // EPI_N):
                        epi_col = Tx.meta_var(epi * EPI_N)
                        for sub in Tx.unroll(EPI_N // TMEM_LD_N):
                            sub_col = Tx.meta_var(sub * TMEM_LD_N)
                            with Tx.warpgroup():
                                Tx.copy(Dreg_32b_wg[:, :], tmem[:, epi_col + sub_col : epi_col + sub_col + TMEM_LD_N])
                            with Tx.thread():
                                Tx.cast(Dreg_16b[sub_col : sub_col + TMEM_LD_N], Dreg_32b[:])
                        with Tx.warpgroup():
                            Tx.copy(Dsmem[:, :], Dreg_16b_wg[:, :])
                        Tx.ptx.fence.proxy_async("shared::cta")
                        Tx.cuda.warpgroup_sync(10)
                        if warp_id == 0:
                            with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                                Tx.copy_async(D[m_st : m_st + BLK_M, n_st + epi_col : n_st + epi_col + EPI_N], Dsmem[:, :], dispatch="tma")
                                Tx.ptx.cp_async.bulk.commit_group()
                                Tx.ptx.cp_async.bulk.wait_group(0)
                        Tx.cuda.warpgroup_sync(10)

                    ld2mma.arrive(0, cta_id=0, pred=True)
                    tile_scheduler.next_tile()

            Tx.cuda.cta_sync()
            if wg_id == 0:
                if warp_id == 0:
                    Tx.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
                    Tx.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel


def hgemm_v7(M, N, K):
    return _hgemm_warp_spec_single_cta(M, N, K, PIPE_DEPTH=2)


def hgemm_v8(M, N, K):
    return _hgemm_warp_spec_single_cta(M, N, K, PIPE_DEPTH=4)


# ======================================================================
# Step 9: Cluster — 2-CTA cooperation (CTA_GROUP=2, MMA_N=256)
# ======================================================================

def hgemm_v9(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    CTA_GROUP = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    MMA_M, MMA_N = 256, 256
    K_TILES = K // BLK_K
    PIPE_DEPTH = 4
    EPI_N = 64
    TMEM_LD_N = 8
    WG_NUMBER = 2
    DTYPE_SIZE = a_type.bits // 8
    TMA_BYTES = CTA_GROUP * (BLK_M * BLK_K + BLK_N * BLK_K) * DTYPE_SIZE

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, EPI_N))

    @Tx.prim_func(tirx=True)
    def kernel(
        A: Tx.Buffer((M, K), a_type),
        B: Tx.Buffer((N, K), b_type),
        D: Tx.Buffer((M, N), d_type),
    ):
        # fmt: off
        with Tx.kernel():
            bx = Tx.cta_id([SM_COUNT], parent="kernel")
            cbx, cby = Tx.cta_id([CTA_GROUP, 1], parent="cluster")
            wg_id = Tx.warpgroup_id([WG_NUMBER], parent="cta")
            warp_id = Tx.warp_id([4], parent="warpgroup")
            lane_id = Tx.thread_id([32], parent="warp")

            pool = Tx.PoolAllocator()
            tmem_addr = pool.alloc((1,), "uint32")
            tma2mma = TMABar(pool, PIPE_DEPTH, "tma2mma")
            mma2tma = TCGen05Bar(pool, PIPE_DEPTH, "mma2tma")
            mma2ld = TCGen05Bar(pool, 1, "mma2ld")
            ld2mma = MBarrier(pool, 1, "ld2mma")
            pool.move_base_to(1024)
            Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout)
            Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
            Dsmem = pool.alloc((BLK_M, EPI_N), d_type, layout=D_layout)
            pool.commit()

            tma2mma.init(1)
            mma2tma.init(1)
            mma2ld.init(1)
            ld2mma.init(128 * CTA_GROUP)

            tma2mma_cta0 = tma2mma.remote_view(0)

            if wg_id == 0:
                if warp_id == 0:
                    Tx.ptx.tcgen05.alloc(Tx.address_of(tmem_addr), n_cols=512, cta_group=CTA_GROUP)

            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.ptx.fence.mbarrier_init()
            Tx.cuda.cluster_sync()

            tmem = Tx.decl_buffer((128, 512), "float32", scope="tmem", allocated_addr=0,
                                  layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

            tma_phase = PipelineState("tma", PIPE_DEPTH)
            mma_phase = PipelineState("mma", PIPE_DEPTH)
            ld_phase = PipelineState("ld", 1)
            wb_phase = PipelineState("wb", 1)
            tma_phase.init(is_producer=True)
            mma_phase.init(is_producer=False)
            ld_phase.init(is_producer=True)
            wb_phase.init(is_producer=False)

            tile_scheduler = ClusterPersistentScheduler2D(
                "ts", num_m_tiles=M // MMA_M, num_n_tiles=N // MMA_N,
                l2_group_size=8, num_clusters=SM_COUNT // CTA_GROUP
            )
            tile_scheduler.init(bx // CTA_GROUP)

            if wg_id == 1:
                if warp_id == 3:
                    with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                        while tile_scheduler.valid():
                            m_st = Tx.meta_var(tile_scheduler.m_idx * MMA_M + cbx * BLK_M)
                            n_st = Tx.meta_var(tile_scheduler.n_idx * MMA_N + cbx * BLK_N)
                            for k in Tx.serial(K_TILES):
                                k_st = Tx.meta_var(k * BLK_K)
                                stg = Tx.meta_var(tma_phase.stage)
                                mma2tma.wait(stg, tma_phase.phase)
                                Tx.copy_async(
                                    Asmem[stg, :, :], A[m_st : m_st + BLK_M, k_st : k_st + BLK_K],
                                    dispatch="tma", cta_group=CTA_GROUP, mbar=tma2mma_cta0.ptr_to([stg])
                                )
                                Tx.copy_async(
                                    Bsmem[stg, :, :], B[n_st : n_st + BLK_N, k_st : k_st + BLK_K],
                                    dispatch="tma", cta_group=CTA_GROUP, mbar=tma2mma_cta0.ptr_to([stg])
                                )
                                if cbx == 0:
                                    tma2mma_cta0.arrive(stg, TMA_BYTES)
                                tma_phase.move_to_next_stage()
                            tile_scheduler.next_tile()
                elif warp_id == 0:
                    if cbx == 0:
                        with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                            while tile_scheduler.valid():
                                ld2mma.wait(0, ld_phase.phase)
                                ld_phase.move_to_next_stage()
                                for k in Tx.serial(K_TILES):
                                    stg = Tx.meta_var(mma_phase.stage)
                                    tma2mma.wait(stg, mma_phase.phase)
                                    Tx.ptx.tcgen05.fence.after_thread_sync()
                                    Tx.gemm_async(
                                        tmem[:, 0:MMA_N], Asmem[stg, :, :], Bsmem[stg, :, :],
                                        accum=(k != 0), dispatch="tcgen05", cta_group=CTA_GROUP
                                    )
                                    mma2tma.arrive(stg, cta_group=CTA_GROUP, cta_mask=3)
                                    mma_phase.move_to_next_stage()
                                mma2ld.arrive(0, cta_group=CTA_GROUP, cta_mask=3)
                                tile_scheduler.next_tile()
            else:
                Dreg_32b = Tx.alloc_local((TMEM_LD_N,), acc_type)
                Dreg_16b = Tx.alloc_local((EPI_N,), d_type)
                Dreg_32b_wg = Dreg_32b.view(128, TMEM_LD_N, layout=TileLayout(S[(128, TMEM_LD_N) : (1@axis_tid_in_wg, 1)]))
                Dreg_16b_wg = Dreg_16b.view(128, EPI_N, layout=TileLayout(S[(128, EPI_N) : (1@axis_tid_in_wg, 1)]))
                while tile_scheduler.valid():
                    m_st = Tx.meta_var(tile_scheduler.m_idx * MMA_M + cbx * BLK_M)
                    n_st = Tx.meta_var(tile_scheduler.n_idx * MMA_N)
                    mma2ld.wait(0, wb_phase.phase)
                    wb_phase.move_to_next_stage()
                    Tx.ptx.tcgen05.fence.after_thread_sync()

                    for epi in Tx.unroll(MMA_N // EPI_N):
                        epi_col = Tx.meta_var(epi * EPI_N)
                        for sub in Tx.unroll(EPI_N // TMEM_LD_N):
                            sub_col = Tx.meta_var(sub * TMEM_LD_N)
                            with Tx.warpgroup():
                                Tx.copy(Dreg_32b_wg[:, :], tmem[:, epi_col + sub_col : epi_col + sub_col + TMEM_LD_N])
                            with Tx.thread():
                                Tx.cast(Dreg_16b[sub_col : sub_col + TMEM_LD_N], Dreg_32b[:])
                        with Tx.warpgroup():
                            Tx.copy(Dsmem[:, :], Dreg_16b_wg[:, :])
                        Tx.ptx.fence.proxy_async("shared::cta")
                        Tx.cuda.warpgroup_sync(10)
                        if warp_id == 0:
                            with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                                Tx.copy_async(D[m_st : m_st + BLK_M, n_st + epi_col : n_st + epi_col + EPI_N], Dsmem[:, :], dispatch="tma")
                                Tx.ptx.cp_async.bulk.commit_group()
                                Tx.ptx.cp_async.bulk.wait_group(0)
                        Tx.cuda.warpgroup_sync(10)

                    ld2mma.arrive(0, cta_id=0, pred=True)
                    tile_scheduler.next_tile()

            Tx.cuda.cluster_sync()
            if wg_id == 0:
                if warp_id == 0:
                    Tx.ptx.tcgen05.relinquish_alloc_permit(cta_group=CTA_GROUP)
                    Tx.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=CTA_GROUP)

    return kernel


# ======================================================================
# Step 10: 2-consumer warp specialization + 2-CTA cluster
# ======================================================================

def hgemm_v10(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    CTA_GROUP = 2
    NUM_CONSUMER = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    MMA_M, MMA_N, MMA_K = 256, 256, 16
    K_TILES = K // BLK_K
    PIPE_DEPTH = 4
    EPI_N = 64
    TMEM_LD_N = 8
    WG_NUMBER = 3
    DTYPE_SIZE = a_type.bits // 8
    TMA_BYTES = CTA_GROUP * (NUM_CONSUMER * BLK_M * BLK_K + BLK_N * BLK_K) * DTYPE_SIZE

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, NUM_CONSUMER, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (NUM_CONSUMER, BLK_M, EPI_N))

    @Tx.prim_func(tirx=True)
    def kernel(
        A: Tx.Buffer((M, K), a_type),
        B: Tx.Buffer((N, K), b_type),
        D: Tx.Buffer((M, N), d_type),
    ):
        # fmt: off
        with Tx.kernel():
            bx = Tx.cta_id([SM_COUNT], parent="kernel")
            cbx, cby = Tx.cta_id([CTA_GROUP, 1], parent="cluster")
            wg_id = Tx.warpgroup_id([WG_NUMBER], parent="cta")
            warp_id = Tx.warp_id([4], parent="warpgroup")
            lane_id = Tx.thread_id([32], parent="warp")

            pool = Tx.PoolAllocator()
            tmem_addr = pool.alloc((1,), "uint32")
            tma2mma = TMABar(pool, PIPE_DEPTH, "tma2mma")
            mma2tma = TCGen05Bar(pool, PIPE_DEPTH, "mma2tma")
            mma2ld = TCGen05Bar(pool, NUM_CONSUMER, "mma2ld")
            ld2mma = MBarrier(pool, NUM_CONSUMER, "ld2mma")
            pool.move_base_to(1024)
            Asmem = pool.alloc((PIPE_DEPTH, NUM_CONSUMER, BLK_M, BLK_K), a_type, layout=A_layout)
            Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
            Dsmem = pool.alloc((NUM_CONSUMER, BLK_M, EPI_N), d_type, layout=D_layout)
            pool.commit()

            tma2mma.init(1)
            mma2tma.init(NUM_CONSUMER)
            mma2ld.init(1)
            ld2mma.init(128 * CTA_GROUP)

            tma2mma_cta0 = tma2mma.remote_view(0)

            if wg_id == 0:
                if warp_id == 0:
                    Tx.ptx.tcgen05.alloc(Tx.address_of(tmem_addr), n_cols=512, cta_group=CTA_GROUP)

            Tx.ptx.fence.proxy_async("shared::cta")
            Tx.ptx.fence.mbarrier_init()
            Tx.cuda.cluster_sync()

            tmem = Tx.decl_buffer((128, 512), "float32", scope="tmem", allocated_addr=0,
                                  layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

            tma_phase = PipelineState("tma", PIPE_DEPTH)
            mma_phase = PipelineState("mma", PIPE_DEPTH)
            ld_phase = PipelineState("ld", 1)
            wb_phase = PipelineState("wb", 1)
            tma_phase.init(is_producer=True)
            mma_phase.init(is_producer=False)
            ld_phase.init(is_producer=True)
            wb_phase.init(is_producer=False)

            tile_scheduler = ClusterPersistentScheduler2D(
                "ts", num_m_tiles=M // MMA_M // NUM_CONSUMER, num_n_tiles=N // MMA_N,
                l2_group_size=8, num_clusters=SM_COUNT // CTA_GROUP
            )
            tile_scheduler.init(bx // CTA_GROUP)

            if wg_id == 2:
                if warp_id == 3:
                    with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                        while tile_scheduler.valid():
                            n_st = Tx.meta_var(tile_scheduler.n_idx * MMA_N + cbx * BLK_N)
                            for k in Tx.serial(K_TILES):
                                k_st = Tx.meta_var(k * BLK_K)
                                stg = Tx.meta_var(tma_phase.stage)
                                mma2tma.wait(stg, tma_phase.phase)
                                for c in Tx.unroll(NUM_CONSUMER):
                                    m_st = Tx.meta_var((tile_scheduler.m_idx * NUM_CONSUMER + c) * MMA_M + cbx * BLK_M)
                                    Tx.copy_async(
                                        Asmem[stg, c, :, :], A[m_st : m_st + BLK_M, k_st : k_st + BLK_K],
                                        dispatch="tma", cta_group=CTA_GROUP, mbar=tma2mma_cta0.ptr_to([stg])
                                    )
                                Tx.copy_async(
                                    Bsmem[stg, :, :], B[n_st : n_st + BLK_N, k_st : k_st + BLK_K],
                                    dispatch="tma", cta_group=CTA_GROUP, mbar=tma2mma_cta0.ptr_to([stg])
                                )
                                if cbx == 0:
                                    tma2mma_cta0.arrive(stg, TMA_BYTES)
                                tma_phase.move_to_next_stage()
                            tile_scheduler.next_tile()
                elif warp_id < NUM_CONSUMER:
                    if cbx == 0:
                        with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                            tmem_col_st = Tx.meta_var(warp_id * MMA_N)
                            while tile_scheduler.valid():
                                ld2mma.wait(warp_id, ld_phase.phase)
                                ld_phase.move_to_next_stage()
                                for k in Tx.serial(K_TILES):
                                    stg = Tx.meta_var(mma_phase.stage)
                                    tma2mma.wait(stg, mma_phase.phase)
                                    Tx.ptx.tcgen05.fence.after_thread_sync()
                                    Tx.gemm_async(
                                        tmem[:, tmem_col_st : tmem_col_st + MMA_N],
                                        Asmem[stg, warp_id, :, :],
                                        Bsmem[stg, :, :],
                                        accum=(k != 0), dispatch="tcgen05", cta_group=CTA_GROUP
                                    )
                                    mma2tma.arrive(stg, cta_group=CTA_GROUP, cta_mask=3)
                                    mma_phase.move_to_next_stage()
                                mma2ld.arrive(warp_id, cta_group=CTA_GROUP, cta_mask=3)
                                tile_scheduler.next_tile()
            else:
                Dreg_32b = Tx.alloc_local((TMEM_LD_N,), acc_type)
                Dreg_16b = Tx.alloc_local((EPI_N,), d_type)
                Dreg_32b_wg = Dreg_32b.view(128, TMEM_LD_N, layout=TileLayout(S[(128, TMEM_LD_N) : (1@axis_tid_in_wg, 1)]))
                Dreg_16b_wg = Dreg_16b.view(128, EPI_N, layout=TileLayout(S[(128, EPI_N) : (1@axis_tid_in_wg, 1)]))
                tmem_col_st = Tx.meta_var(wg_id * MMA_N)
                while tile_scheduler.valid():
                    m_st = Tx.meta_var((tile_scheduler.m_idx * NUM_CONSUMER + wg_id) * MMA_M + cbx * BLK_M)
                    n_st = Tx.meta_var(tile_scheduler.n_idx * MMA_N)
                    mma2ld.wait(wg_id, wb_phase.phase)
                    wb_phase.move_to_next_stage()
                    Tx.ptx.tcgen05.fence.after_thread_sync()

                    for epi in Tx.unroll(MMA_N // EPI_N):
                        epi_col = Tx.meta_var(epi * EPI_N)
                        for sub in Tx.unroll(EPI_N // TMEM_LD_N):
                            sub_col = Tx.meta_var(sub * TMEM_LD_N)
                            with Tx.warpgroup():
                                Tx.copy(
                                    Dreg_32b_wg[:, :],
                                    tmem[:, tmem_col_st + epi_col + sub_col : tmem_col_st + epi_col + sub_col + TMEM_LD_N],
                                )
                            with Tx.thread():
                                Tx.cast(Dreg_16b[sub_col : sub_col + TMEM_LD_N], Dreg_32b[:])
                        with Tx.warpgroup():
                            Tx.copy(Dsmem[wg_id, :, :], Dreg_16b_wg[:, :])
                        Tx.ptx.fence.proxy_async("shared::cta")
                        Tx.cuda.warpgroup_sync(wg_id + 10)
                        if warp_id == 0:
                            with Tx.thread(parent="warp")[Tx.ptx.elect_sync()]:
                                Tx.copy_async(
                                    D[m_st : m_st + BLK_M, n_st + epi_col : n_st + epi_col + EPI_N],
                                    Dsmem[wg_id, :, :],
                                    dispatch="tma",
                                )
                                Tx.ptx.cp_async.bulk.commit_group()
                                Tx.ptx.cp_async.bulk.wait_group(0)
                        Tx.cuda.warpgroup_sync(wg_id + 10)

                    ld2mma.arrive(wg_id, cta_id=0, pred=True)
                    tile_scheduler.next_tile()

            Tx.cuda.cluster_sync()
            if wg_id == 0:
                if warp_id == 0:
                    Tx.ptx.tcgen05.relinquish_alloc_permit(cta_group=CTA_GROUP)
                    Tx.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=CTA_GROUP)

    return kernel
