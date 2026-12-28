"""CUDA source of the gather-sum kernel, the only kernel that touches the data.

One kernel computes any step of a plan: every product (row) of the destination is a sum of
shifted rows of the source. Preprocessor macros select the variant, so that each compiled
kernel contains only the code its step needs:

    RAW         read the input data (typed, guarded, with convolution kernels) instead of
                the pool of intermediate rows
    BINARY      with RAW: all weights are 1, so skip the weight lookup
    UNIT        with RAW: all kernels are a single 1, so skip the convolution
    N_TERM      number of terms per product, when small enough to unroll (0: runtime value)
    BLOCK       samples of the shift axis handled by one thread block
    UNROLL      samples handled by one thread, so a block has BLOCK / UNROLL threads. The
                lookup tables are read once per thread, not once per sample
    P_TILE      products handled by one thread block (direct variant)
    SHARED      stage the source rows of each group of products through shared memory
    PREFIX      with SHARED, RAW and BINARY: stage running totals, so that a boxcar of any
                width is the difference of two values
    GUARD       with PREFIX: check every block for samples so strong that the totals after them would
                lose precision, and sum such blocks sample by sample
    REDUCE      keep only the maximum over products (and boxcar widths) at each shift
    N_WIDTH     with REDUCE: number of boxcar widths 1, 2, 4, ... 2^(N_WIDTH-1)
    SCALE       multiply each product by its own scale factor
    RANK        with REDUCE: choose between products above a threshold by a weighted value
    JOINT       with REDUCE: keep two maxima, one over products at a width of one sample, to which
                RANK applies, and one over products and all widths, always by value
    VALID       with REDUCE: evaluate every product on a second source as well, which counts the
                valid samples, and normalize the value by the noise of those samples alone

Layout. The pool holds rows of different lengths. Row r covers shifts [t0 + lo[r],
t0 + W + hi[r]) of the current tile, wide enough for everything that reads it, so reads from
the pool never need a bounds check. Only RAW reads are guarded: data outside [0, N) are zero.

Grid: x -> shift axis, y -> groups of products, z -> batch. Consecutive products mostly read
the same source rows at nearby offsets, because the tree sorts them that way. The direct
variant handles P_TILE of them in one block and relies on the L1 cache to catch the repeated
reads. The shared variant takes groups of any size, each with a list of the distinct source
windows it needs. The block copies every window to shared memory once, then forms all products
of the group from there, so global memory is read once per window instead of once per term.
"""

GATHER_SRC = r'''
#ifdef HALF_IN
#include <cuda_fp16.h>
#define LOAD(v) __half2float(v)
typedef __half in_t;
#else
#define LOAD(v) ((float)(v))
typedef INPUT_T in_t;
#endif

#define NTHREAD (BLOCK / UNROLL)
#define FOR_U for (int u = 0; u < UNROLL; u++)
#define LOWEST -3.402823466e38f

struct Terms {
    const int* __restrict__ id;        // RAW: input row; else position in the pool. -1: absent
                                       // SHARED: position in shared memory (see below)
    const int* __restrict__ off;       // RAW: shift relative to t0
    const int* __restrict__ kid;       // RAW: convolution kernel
    const int* __restrict__ kptr;      // RAW: kernel k occupies weights[kptr[k] .. kptr[k+1])
    const float* __restrict__ weights;
    int n_term;
    long long row_stride;              // RAW: elements between input rows
    long long t0;                      // RAW: first shift of this tile
    long long n_shift;                 // RAW: length of the shift axis
};

struct Groups {
    const int* __restrict__ prod;      // group g holds products prod[g] .. prod[g+1]
    const int* __restrict__ win;       // and needs source windows win[g] .. win[g+1]
    const int* __restrict__ w_id;      // RAW: input row; else pool position of the window
    const int* __restrict__ w_off;     // RAW: shift relative to t0
    const int* __restrict__ w_extra;   // samples needed beyond one block
    const int* __restrict__ w_avail;   // pool: samples from the window start to the end of its row
    const int* __restrict__ w_pos;     // place in shared memory
};

#ifndef SHARED
// Values of product p at positions i[0 .. UNROLL) of its row, read from global memory
__device__ __forceinline__ void product(const in_t* __restrict__ src, const float* smem, const Terms& T,
                                        const int p, const int* i, const int i0, float* acc, const bool rough)
{
#if N_TERM > 0
    const int nt = N_TERM;
#else
    const int nt = T.n_term;
#endif
    const long long base = (long long)p * nt;
    #pragma unroll
    FOR_U acc[u] = 0.0f;
#if N_TERM > 0
    #pragma unroll
#endif
    for (int j = 0; j < nt; j++) {
        const int id = T.id[base + j];
        if (id < 0) break;                         // present terms come first
#ifndef RAW
        const in_t* __restrict__ row = src + (long long)id;
        #pragma unroll
        FOR_U acc[u] += LOAD(row[i[u]]);
#else
        const long long b0 = T.t0 + T.off[base + j];
        const in_t* __restrict__ row = src + (long long)id * T.row_stride;
  #ifndef UNIT
        const int kid = T.kid[base + j], k0 = T.kptr[kid], nk = T.kptr[kid + 1] - k0;
  #endif
        #pragma unroll
        FOR_U {
            const long long b = b0 + i[u];
  #ifdef UNIT
            if (b >= 0 && b < T.n_shift) acc[u] += LOAD(row[b]);
  #else
            // Clip the kernel to the data once, instead of testing every sample
            const int ka = (b < 0) ? (int)min(-b, (long long)nk) : 0;
            const int kb = (int)max(min((long long)nk, T.n_shift - b), 0LL);
            for (int k = ka; k < kb; k++) {
    #ifdef BINARY
                acc[u] += LOAD(row[b + k]);
    #else
                acc[u] += T.weights[k0 + k] * LOAD(row[b + k]);
    #endif
            }
  #endif
        }
#endif
    }
}
#define GROUP_PARAMS
#define SMEM_DECL float* smem = 0;
#define ROUGH false

#else   // SHARED

// Copy the source windows of group g to shared memory
__device__ __forceinline__ void load(const in_t* __restrict__ src, const Terms& T, const Groups& G,
                                     const int g, const int i0, float* s)
{
    const int v0 = G.win[g], v1 = G.win[g + 1];
    for (int v = v0; v < v1; v++) {
        const int n = BLOCK + G.w_extra[v];
        float* sv = s + G.w_pos[v];
  #ifdef RAW
        const long long b = T.t0 + G.w_off[v] + i0;
        const in_t* __restrict__ row = src + (long long)G.w_id[v] * T.row_stride;
        for (int k = threadIdx.x; k < n; k += NTHREAD)
            sv[k] = (b + k >= 0 && b + k < T.n_shift) ? LOAD(row[b + k]) : 0.0f;
  #else
        const in_t* __restrict__ row = src + (long long)G.w_id[v] + i0;
        const int avail = G.w_avail[v] - i0;       // the last blocks stick out of short rows
        for (int k = threadIdx.x; k < n; k += NTHREAD) sv[k] = (k < avail) ? LOAD(row[k]) : 0.0f;
  #endif
    }
    __syncthreads();
}

#ifdef PREFIX
#define N_WARP (NTHREAD / 32)
#define ALL_LANES 0xffffffffu
__device__ __forceinline__ float warp_sum(float v, const int first = 16) {
    #pragma unroll
    for (int j = first; j > 0; j >>= 1) v += __shfl_xor_sync(ALL_LANES, v, j);
    return v;
}
__device__ __forceinline__ int warp_sum(int v) {
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) v += __shfl_xor_sync(ALL_LANES, v, j);
    return v;
}
#endif

// Load the windows of group g and, with PREFIX, turn them into running totals. With ``rough``, that is
// left out (and *rough set to 1) if the totals would lose precision. Null: they are known to be exact.
//
// Each warp scans one window, 32 samples at a time. Its lanes read neighbouring words of shared memory,
// which avoids bank conflicts, and pass partial sums to each other in registers.
__device__ __forceinline__ void stage(const in_t* __restrict__ src, const Terms& T, const Groups& G,
                                      const int g, const int i0, float* s, int* rough)
{
    load(src, T, G, g, i0, s);
  #ifdef PREFIX
    if (rough) {
        if (threadIdx.x == 0) *rough = 0;
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    for (int v = G.win[g] + threadIdx.x / 32; v < G.win[g + 1]; v += N_WARP) {
        const int n = BLOCK + G.w_extra[v];
        float* sv = s + G.w_pos[v];
        float size = 0.0f, prev = 0.0f, quiet = 3.402823466e38f, carry = 0.0f;
        int n_step = 0, n_small = 0, n_step2 = 0, n_small2 = 0;
        if (rough) {
            for (int k = lane; k < n; k += 32) size += fabsf(sv[k]);
            size = warp_sum(size);
            prev = sv[0];
        }
        const float small = size * (1.0f / 1.5e5f);
        for (int k0 = 0; k0 < n; k0 += 32) {
            const int k = k0 + lane;
            const float x = k < n ? sv[k] : 0.0f;
            // Inclusive scan over the warp, then sv[k] <- sum of the samples before k
            float sum = x;
            #pragma unroll
            for (int j = 1; j < 32; j <<= 1) {
                const float y = __shfl_up_sync(ALL_LANES, sum, j);
                if (lane >= j) sum += y;
            }
            const float below = __shfl_up_sync(ALL_LANES, sum, 1);
            if (k < n) sv[k] = carry + (lane ? below : 0.0f);
            carry += __shfl_sync(ALL_LANES, sum, 31);
            if (!rough) continue;
            // A strong sample (RFI) leaves a rounding error in all totals after it, which is a fixed
            // fraction of its own size. Compare the sum of |x| with the noise, judged from the steps
            // between neighbours. Runs without any noise are blanked.
            const float x1 = __shfl_sync(ALL_LANES, x, (lane + 31) & 31), p1 = __shfl_sync(ALL_LANES, prev, 31);
            const float x2 = __shfl_sync(ALL_LANES, x, (lane + 30) & 31), p2 = __shfl_sync(ALL_LANES, prev, (lane + 30) & 31);
            const float d = k < n ? fabsf(x - (lane ? x1 : p1)) : 0.0f, d2 = k < n ? fabsf(x - (lane > 1 ? x2 : p2)) : 0.0f;
            prev = x;
            n_step += d > 0.0f;
            n_small += d > 0.0f && d < small;
            n_step2 += d2 > 0.0f;
            n_small2 += d2 > 0.0f && d2 < small;
            const float step = warp_sum(d, 8);                 // over runs of 16 samples
            if (step > 0.0f && (k | 15) < n) quiet = fminf(quiet, step);
        }
        if (rough) {
            quiet = fminf(quiet, __shfl_xor_sync(ALL_LANES, quiet, 16));
            n_step = warp_sum(n_step); n_small = warp_sum(n_small);
            n_step2 = warp_sum(n_step2); n_small2 = warp_sum(n_small2);
            // Two tests, which together keep the error in S/N below about 0.01. The mean step in the
            // quietest run of 16 samples finds noise that is weaker in part of the window, but periodic
            // interference can put a strong sample into every run. So sum by sample as well if over a quarter
            // of the steps are small beside the total, as they are if that many miss the strong samples.
            // Steps over two samples cover a comb on every second one. NaN and infinity count as strong too
            if (!(size <= 1e5f / 16 * quiet) || !(size <= 3.402823466e38f) || 4 * n_small > n_step
                    || 4 * n_small2 > n_step2) *rough = 1;
        }
    }
    __syncthreads();
    if (rough && *rough) load(src, T, G, g, i0, s);
  #endif
}

// Values of product p at positions i[0 .. UNROLL) of its row, from the staged windows.
// T.id holds shared-memory positions. With PREFIX it packs two of them, the start (low 16
// bits) and the end (high 16 bits) of the boxcar, so each term needs one table read. ``rough``
// says that the windows hold samples after all.
__device__ __forceinline__ void product(const in_t* __restrict__ src, const float* smem, const Terms& T,
                                        const int p, const int* i, const int i0, float* acc, const bool rough)
{
  #if N_TERM > 0
    const int nt = N_TERM;
  #else
    const int nt = T.n_term;
  #endif
    const long long base = (long long)p * nt;
    #pragma unroll
    FOR_U acc[u] = 0.0f;
  #if N_TERM > 0
    #pragma unroll
  #endif
    for (int j = 0; j < nt; j++) {
        const int pos = T.id[base + j];
        if (pos == -1) break;
  #ifdef PREFIX
        const float* a = smem + (pos & 0xffff) - i0;
        const float* b = smem + ((unsigned int)pos >> 16) - i0;
        if (rough) {
            const int n = (int)(b - a);
            for (int k = 0; k < n; k++) {
                #pragma unroll
                FOR_U acc[u] += a[i[u] + k];
            }
            continue;
        }
        #pragma unroll
        FOR_U acc[u] += b[i[u]] - a[i[u]];
  #else
        const float* a = smem + pos - i0;
    #if !defined(RAW) || defined(UNIT)
        #pragma unroll
        FOR_U acc[u] += a[i[u]];
    #else
        const int kid = T.kid[base + j], k0 = T.kptr[kid], nk = T.kptr[kid + 1] - k0;
        for (int k = 0; k < nk; k++) {
      #ifdef BINARY
            #pragma unroll
            FOR_U acc[u] += a[i[u] + k];
      #else
            const float w = T.weights[k0 + k];
            #pragma unroll
            FOR_U acc[u] += w * a[i[u] + k];
      #endif
        }
    #endif
  #endif
    }
}
#define GROUP_PARAMS const int* __restrict__ g_prod, const int* __restrict__ g_win, const int* __restrict__ w_id, \
                     const int* __restrict__ w_off, const int* __restrict__ w_extra, \
                     const int* __restrict__ w_avail, const int* __restrict__ w_pos,
#ifdef VALID
#define SMEM_ALL (2 * SMEM)                        // the second half holds the windows of the counts
#else
#define SMEM_ALL SMEM
#endif
#ifdef GUARD
#define ROUGH_DECL __shared__ int rough_flag; int* rough = &rough_flag;
#define ROUGH (*rough != 0)
#else
#define ROUGH_DECL int* rough = 0;
#define ROUGH false
#endif
#define SMEM_DECL __shared__ float smem[SMEM_ALL]; ROUGH_DECL \
                  const Groups G = {g_prod, g_win, w_id, w_off, w_extra, w_avail, w_pos};
#endif

#ifndef REDUCE
extern "C" __global__
void esam_gather(const in_t* __restrict__ src, float* __restrict__ dst,
                 const int* __restrict__ id, const int* __restrict__ off, const int* __restrict__ kid,
                 const int* __restrict__ kptr, const float* __restrict__ weights,
                 const long long* __restrict__ dst_pos, const int* __restrict__ len,
                 const float* __restrict__ scale, GROUP_PARAMS
                 const int n_group, const int n_prod, const int n_term,
                 const long long src_batch, const long long dst_batch,
                 const long long row_stride, const long long t0, const long long n_shift)
{
    const int i0 = blockIdx.x * BLOCK;
    src += blockIdx.z * src_batch;
    dst += blockIdx.z * dst_batch;
    const Terms T = {id, off, kid, kptr, weights, n_term, row_stride, t0, n_shift};
    SMEM_DECL

    for (int g = blockIdx.y; g < n_group; g += gridDim.y) {
#ifdef SHARED
        const int p0 = G.prod[g], p1 = G.prod[g + 1];
        stage(src, T, G, g, i0, smem, rough);
#else
        const int p0 = g * P_TILE, p1 = min(p0 + P_TILE, n_prod);
#endif
        const bool by_sample = ROUGH;
        for (int p = p0; p < p1; p++) {
            const int n = len[p];                  // rows have different lengths
            if (i0 + (int)threadIdx.x >= n) continue;
            int i[UNROLL];
            float v[UNROLL];
            // Positions past the end of the row are read at its last sample and not written
            #pragma unroll
            FOR_U i[u] = min(i0 + (int)threadIdx.x + u * NTHREAD, n - 1);
            product(src, smem, T, p, i, i0, v, by_sample);
            float* __restrict__ row = dst + dst_pos[p];
#ifdef SCALE
            const float f = scale[p];
#else
            const float f = 1.0f;
#endif
            #pragma unroll
            FOR_U if (i0 + (int)threadIdx.x + u * NTHREAD < n) row[i[u]] = v[u] * f;
        }
#ifdef SHARED
        __syncthreads();                           // before the next group reuses shared memory
#endif
    }
}

#else
#ifdef RANK
// Products above the threshold compete on value * weight, and beat all products below it, which
// compete on the value itself. Both fit in one float: above the threshold the key is positive,
// below it value - threshold is not. The value is recovered from the key at the end.
#define KEY(x, p) ((x) > threshold ? (x) * rank[p] : (x) - threshold)
#define RANK_PARAMS , const float* __restrict__ rank, const float threshold
#else
#define KEY(x, p) (x)
#define RANK_PARAMS
#endif
#ifdef VALID
#define VALID_PARAMS , const in_t* __restrict__ src_valid, const float* __restrict__ n_full, const float min_valid
// Value of a product with n of its n_full samples valid. The others are zero, so the sum only needs
// the noise of the valid ones. Products with too few of them are out of the running.
__device__ __forceinline__ float corrected(const float y, const float n, const float n_full, const float min_valid)
{
    if (n >= n_full) return y;
    return (n > 0.0f && n >= min_valid * n_full) ? y * sqrtf(n_full / n) : 0.0f;
}
#else
#define VALID_PARAMS
#endif

// Fused final step: maximum over the products of a group and over boxcar widths. The output
// plane is never written, so the only memory traffic is the reads. With JOINT, the maxima at a
// width of one sample come first in out_max and out_arg, followed by those over all widths.
extern "C" __global__
void esam_search(const in_t* __restrict__ src, float* __restrict__ out_max, int* __restrict__ out_arg,
                 const int* __restrict__ id, const int* __restrict__ off, const int* __restrict__ kid,
                 const int* __restrict__ kptr, const float* __restrict__ weights,
                 const float* __restrict__ scale,          // (n_prod, N_WIDTH)
                 GROUP_PARAMS
                 const int n_prod, const int n_term, const int W,
                 const long long src_batch,
                 const long long row_stride, const long long t0, const long long n_shift RANK_PARAMS VALID_PARAMS)
{
    const int i0 = blockIdx.x * BLOCK, g = blockIdx.y;
    src += blockIdx.z * src_batch;
    const Terms T = {id, off, kid, kptr, weights, n_term, row_stride, t0, n_shift};
    SMEM_DECL
#ifdef VALID
    src_valid += blockIdx.z * src_batch;
    float n_valid[UNROLL];
  #ifdef SHARED
    float* smem_valid = smem + SMEM;
  #else
    float* smem_valid = 0;
  #endif
#endif
    float best[UNROLL], v[UNROLL];
    int arg[UNROLL], i[UNROLL];
    #pragma unroll
    FOR_U { best[u] = LOWEST; arg[u] = 0; }
#ifdef JOINT
    float best1[UNROLL];                           // maximum at a width of one sample
    int arg1[UNROLL];
    #pragma unroll
    FOR_U { best1[u] = LOWEST; arg1[u] = 0; }
    #define UPDATE(y, w) { \
        if ((w) == 0) { const float x1 = KEY(y, p); if (x1 > best1[u]) { best1[u] = x1; arg1[u] = p * N_WIDTH; } } \
        if ((y) > best[u]) { best[u] = (y); arg[u] = p * N_WIDTH + (w); } }
#else
    #define UPDATE(y, w) { const float x = KEY(y, p); if (x > best[u]) { best[u] = x; arg[u] = p * N_WIDTH + (w); } }
#endif
#ifdef SHARED
    const int p0 = G.prod[g], p1 = G.prod[g + 1];
    stage(src, T, G, g, i0, smem, rough);
  #ifdef VALID
    stage(src_valid, T, G, g, i0, smem_valid, 0);          // counts are small integers: always exact
  #endif
#else
    const int p0 = g * P_TILE, p1 = min(p0 + P_TILE, n_prod);
#endif
    const bool by_sample = ROUGH;
#if N_WIDTH > 1
    // Running sums of width 1, 2, 4, ... by doubling: S_2w[i] = S_w[i] + S_w[i + w]
    __shared__ float s[2][BLOCK + (1 << (N_WIDTH - 1))];
    const int tail = (1 << (N_WIDTH - 1)) - 1;
  #ifdef VALID
    __shared__ float c[2][BLOCK + (1 << (N_WIDTH - 1))];       // the same sums over the counts
  #endif
#else
    const int tail = 0;
#endif
    // Rows end at W + tail; the last block sticks out, so clamp its positions to the last sample
    const int last = min(i0 + BLOCK, W) + tail - 1;
    for (int p = p0; p < p1; p++) {
#if N_WIDTH > 1
        int n = BLOCK + tail;
        for (int k = threadIdx.x; k < n; k += BLOCK) {
            #pragma unroll
            FOR_U i[u] = min(i0 + k + u * NTHREAD, last);
            product(src, smem, T, p, i, i0, v, by_sample);
            #pragma unroll
            FOR_U if (k + u * NTHREAD < n) s[0][k + u * NTHREAD] = v[u];
  #ifdef VALID
            product(src_valid, smem_valid, T, p, i, i0, n_valid, false);
            #pragma unroll
            FOR_U if (k + u * NTHREAD < n) c[0][k + u * NTHREAD] = n_valid[u];
  #endif
        }
        __syncthreads();
        int cur = 0;
        for (int w = 0; w < N_WIDTH; w++) {
            const float f = scale[p * N_WIDTH + w];
            #pragma unroll
            FOR_U {
                float y = s[cur][threadIdx.x + u * NTHREAD] * f;
  #ifdef VALID
                y = corrected(y, c[cur][threadIdx.x + u * NTHREAD], n_full[p] * (1 << w), min_valid);
  #endif
                UPDATE(y, w)
            }
            if (w + 1 < N_WIDTH) {
                const int half = 1 << w;
                n -= half;
                for (int k = threadIdx.x; k < n; k += NTHREAD) {
                    s[1 - cur][k] = s[cur][k] + s[cur][k + half];
  #ifdef VALID
                    c[1 - cur][k] = c[cur][k] + c[cur][k + half];
  #endif
                }
                cur = 1 - cur;
            }
            __syncthreads();
        }
#else
        #pragma unroll
        FOR_U i[u] = min(i0 + (int)threadIdx.x + u * NTHREAD, last);
        product(src, smem, T, p, i, i0, v, by_sample);
        const float f = scale[p];
  #ifdef VALID
        product(src_valid, smem_valid, T, p, i, i0, n_valid, false);
  #endif
        #pragma unroll
        FOR_U {
            float y = v[u] * f;
  #ifdef VALID
            y = corrected(y, n_valid[u], n_full[p], min_valid);
  #endif
            UPDATE(y, 0)
        }
#endif
    }
    long long o = ((long long)g * gridDim.z + blockIdx.z) * W;
#ifdef JOINT
    #pragma unroll
    FOR_U {
        const int k = i0 + threadIdx.x + u * NTHREAD;
        if (k < W) { out_max[o + k] = best1[u]; out_arg[o + k] = arg1[u]; }
    }
    o += (long long)gridDim.y * gridDim.z * W;
#endif
    #pragma unroll
    FOR_U {
        const int k = i0 + threadIdx.x + u * NTHREAD;
        if (k < W) { out_max[o + k] = best[u]; out_arg[o + k] = arg[u]; }
    }
}

// Maximum over the groups written by esam_search. A null rank means that they went by value.
extern "C" __global__
void esam_reduce(const float* __restrict__ in_max, const int* __restrict__ in_arg,
                 float* __restrict__ out_max, int* __restrict__ out_arg,
                 const int n_group, const int n_batch, const int W, const long long out_batch RANK_PARAMS)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= W) return;
    float best = LOWEST;
    int arg = 0;
    for (int g = 0; g < n_group; g++) {
        const long long o = ((long long)g * n_batch + blockIdx.z) * W + i;
        if (in_max[o] > best) { best = in_max[o]; arg = in_arg[o]; }
    }
#ifdef RANK
    if (rank) best = (best > 0.0f) ? best / rank[arg / N_WIDTH] : best + threshold;
#endif
    out_max[blockIdx.z * out_batch + i] = best;
    out_arg[blockIdx.z * out_batch + i] = arg;
}
#endif
'''
