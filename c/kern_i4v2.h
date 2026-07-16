/* kern_i4v2.h — experimental S=1 decode kernel for fmt=2 (int4, per-row scale).
 *
 * Why: at S=1 the stock path (dot_i4f_avx512 via matmul_i4_pair / matmul_i4) widens
 * every nibble int4->int32->f32 before FMA — ~2 arithmetic uops out of ~14, all
 * serialized behind the port-5 shuffle chain (~0.95 GB/s/core measured on 8370C).
 * The existing VNNI twin (dot_i4i8, I4S=1) still burns ~9 uops/vpdpbusd on nibble
 * unpack + sign folding and measured NEUTRAL per byte on the full model.
 *
 * This kernel removes both taxes:
 *   1. No weight reorder: the container packs even weights in low nibbles, odd in
 *      high. We keep them that way ([32 evens | 32 odds] per 64-group) and instead
 *      permute the ACTIVATION vector once per matvec (O(I) scalar, ~micros) into the
 *      same order. A dot product is order-invariant.
 *   2. No sign folding: nibbles stay unsigned biased (w+8, exactly as stored) and the
 *      bias is corrected once per row: y = scale * sa * (dp - 8*sum(a)).
 * Weight hot loop per 64 weights: load256 + and + shift+and + insert + vpdpbusd.
 * Activations are int8 (IDOT-style absmax/127) — same accuracy class as the
 * upstream-default IDOT expert path (~0.3% RMS/matmul); attention projections that
 * require exact f32 activations pass allow_idot=0 and never reach this kernel.
 *
 * Enable at runtime: I4V2=1. AVX512-VNNI builds only; a stub otherwise. */
#ifndef KERN_I4V2_H
#define KERN_I4V2_H

static int g_i4v2 = 0;
/* HUGEL=1 (declared here so expert_load sees it early): LRU/working-set expert
 * slabs become 2 MiB-aligned + MADV_HUGEPAGE. Pair with COLI_MMAP=0 so misses
 * pread-copy from page cache into THP slabs instead of 4 KiB mmap views. */
static int g_hugel = 0;

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#define I4V2_AVAILABLE 1

/* instrumentation: prove the paths fire and how much they carry */
static _Atomic long g_i4v2_pair_calls, g_i4v2_mv_calls;
static _Atomic long long g_i4v2_bytes;
__attribute__((destructor)) static void i4v2_report(void){
    if(g_i4v2_pair_calls || g_i4v2_mv_calls)
        fprintf(stderr,"[I4V2] pair_calls=%ld matvec_calls=%ld weight_GB=%.1f\n",
                (long)g_i4v2_pair_calls,(long)g_i4v2_mv_calls,(double)g_i4v2_bytes/1e9);
}

typedef struct { int8_t *ap; size_t cap; } I4V2Scratch;
static _Thread_local I4V2Scratch g_i4v2s;

static inline int i4v2_ok(int I){ return (I & 63) == 0; }

/* quantize x[I] to int8 (absmax/127) directly into even/odd-split group order,
 * into a CALLER-provided buffer; returns activation scale, sum of quantized
 * values in *suma. (Split out of i4v2_prep so external restructures — MOE1R —
 * can quantize into shared, non-thread-local storage with identical math.) */
static float i4v2_prep_buf(const float *x, int I, int8_t *ap, int32_t *suma){
    float amax = 0;
    for(int i=0;i<I;i++){ float a = fabsf(x[i]); if(a>amax) amax = a; }
    float s = amax/127.f; if(s < 1e-12f) s = 1e-12f;
    float inv = 1.f/s; int32_t sum = 0;
    for(int g=0; g<I; g+=64)
        for(int p=0; p<32; p++){
            int8_t e = (int8_t)lrintf(x[g+2*p]*inv);
            int8_t o = (int8_t)lrintf(x[g+2*p+1]*inv);
            ap[g+p] = e; ap[g+32+p] = o; sum += e; sum += o;
        }
    *suma = sum; return s;
}
/* same, into the grown thread-local scratch */
static float i4v2_prep(const float *x, int I, int8_t **ap_out, int32_t *suma){
    if((size_t)I > g_i4v2s.cap){
        int8_t *p = realloc(g_i4v2s.ap, (size_t)I);
        if(!p){ fprintf(stderr,"OOM i4v2 scratch\n"); exit(1); }
        g_i4v2s.ap = p; g_i4v2s.cap = (size_t)I;
    }
    *ap_out = g_i4v2s.ap;
    return i4v2_prep_buf(x, I, g_i4v2s.ap, suma);
}

/* 32 packed bytes -> [32 even | 32 odd] unsigned nibbles, no reorder */
static inline __m512i i4v2_unpack64(const uint8_t *wp){
    __m256i by = _mm256_loadu_si256((const __m256i*)wp);
    __m256i lo = _mm256_and_si256(by, _mm256_set1_epi8(0x0F));
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(by,4), _mm256_set1_epi8(0x0F));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static inline int32_t i4v2_row(const uint8_t *w, const int8_t *ap, int I){
    __m512i acc = _mm512_setzero_si512();
    for(int k=0;k<I;k+=64)
        acc = _mm512_dpbusd_epi32(acc, i4v2_unpack64(w+(k>>1)), _mm512_loadu_si512((const __m512i*)(ap+k)));
    return _mm512_reduce_add_epi32(acc);
}

/* 8 consecutive rows: y[0..7] = sc[0..7]*sa*(dp-bias). One activation load
 * feeds 8 vpdpbusd. Factored out of i4v2_matvec/i4v2_pair (identical code) so
 * the MOE1R restructure can emit bit-identical results from its own loop. */
static inline void i4v2_rows8(float *y, const uint8_t *w, const float *sc,
                              const int8_t *ap, float sa, float bias, int I){
    const int rb = I>>1;
    __m512i a0=_mm512_setzero_si512(),a1=a0,a2=a0,a3=a0,a4=a0,a5=a0,a6=a0,a7=a0;
    for(int k=0;k<I;k+=64){
        __m512i av = _mm512_loadu_si512((const __m512i*)(ap+k));
        _mm_prefetch((const char*)(w+(k>>1)+1024), _MM_HINT_T0);
        _mm_prefetch((const char*)(w+(int64_t)2*rb+(k>>1)+1024), _MM_HINT_T0);
        _mm_prefetch((const char*)(w+(int64_t)4*rb+(k>>1)+1024), _MM_HINT_T0);
        _mm_prefetch((const char*)(w+(int64_t)6*rb+(k>>1)+1024), _MM_HINT_T0);
        a0=_mm512_dpbusd_epi32(a0, i4v2_unpack64(w+(k>>1)), av);
        a1=_mm512_dpbusd_epi32(a1, i4v2_unpack64(w+(int64_t)1*rb+(k>>1)), av);
        a2=_mm512_dpbusd_epi32(a2, i4v2_unpack64(w+(int64_t)2*rb+(k>>1)), av);
        a3=_mm512_dpbusd_epi32(a3, i4v2_unpack64(w+(int64_t)3*rb+(k>>1)), av);
        a4=_mm512_dpbusd_epi32(a4, i4v2_unpack64(w+(int64_t)4*rb+(k>>1)), av);
        a5=_mm512_dpbusd_epi32(a5, i4v2_unpack64(w+(int64_t)5*rb+(k>>1)), av);
        a6=_mm512_dpbusd_epi32(a6, i4v2_unpack64(w+(int64_t)6*rb+(k>>1)), av);
        a7=_mm512_dpbusd_epi32(a7, i4v2_unpack64(w+(int64_t)7*rb+(k>>1)), av);
    }
    y[0]=sc[0]*sa*((float)_mm512_reduce_add_epi32(a0)-bias);
    y[1]=sc[1]*sa*((float)_mm512_reduce_add_epi32(a1)-bias);
    y[2]=sc[2]*sa*((float)_mm512_reduce_add_epi32(a2)-bias);
    y[3]=sc[3]*sa*((float)_mm512_reduce_add_epi32(a3)-bias);
    y[4]=sc[4]*sa*((float)_mm512_reduce_add_epi32(a4)-bias);
    y[5]=sc[5]*sa*((float)_mm512_reduce_add_epi32(a5)-bias);
    y[6]=sc[6]*sa*((float)_mm512_reduce_add_epi32(a6)-bias);
    y[7]=sc[7]*sa*((float)_mm512_reduce_add_epi32(a7)-bias);
}

/* 8 rows x 2 COLUMNS: one weight unpack per k feeds BOTH positions' activations,
 * halving expert weight DRAM traffic whenever 2 positions route to the same
 * expert (the MoE batch-union win i4v2_rows8 leaves on the table). 16 acc + 1 wv
 * + 2 av = 19 zmm (fits). Same integer dpbusd as i4v2_rows8 -> bit-identical per
 * (row,col); y0/y1 are the two columns' 8-float output slices. */
static inline void i4v2_rows8x2(float *y0, float *y1, const uint8_t *w, const float *sc,
                                const int8_t *ap0, const int8_t *ap1,
                                float sa0, float sa1, float bias0, float bias1, int I){
    const int rb = I>>1;
    __m512i c00=_mm512_setzero_si512(),c10=c00,c20=c00,c30=c00,c40=c00,c50=c00,c60=c00,c70=c00;
    __m512i c01=c00,c11=c00,c21=c00,c31=c00,c41=c00,c51=c00,c61=c00,c71=c00;
    for(int k=0;k<I;k+=64){
        __m512i av0=_mm512_loadu_si512((const __m512i*)(ap0+k));
        __m512i av1=_mm512_loadu_si512((const __m512i*)(ap1+k));
        _mm_prefetch((const char*)(w+(k>>1)+1024), _MM_HINT_T0);
        _mm_prefetch((const char*)(w+(int64_t)4*rb+(k>>1)+1024), _MM_HINT_T0);
        #define ROW(i,r) { __m512i wv=i4v2_unpack64(w+(int64_t)(i)*rb+(k>>1)); \
            c##i##0=_mm512_dpbusd_epi32(c##i##0,wv,av0); c##i##1=_mm512_dpbusd_epi32(c##i##1,wv,av1); }
        ROW(0,)ROW(1,)ROW(2,)ROW(3,)ROW(4,)ROW(5,)ROW(6,)ROW(7,)
        #undef ROW
    }
    #define OUT(i) { y0[i]=sc[i]*sa0*((float)_mm512_reduce_add_epi32(c##i##0)-bias0); \
                     y1[i]=sc[i]*sa1*((float)_mm512_reduce_add_epi32(c##i##1)-bias1); }
    OUT(0)OUT(1)OUT(2)OUT(3)OUT(4)OUT(5)OUT(6)OUT(7)
    #undef OUT
}

/* y[O] = scale[o]*sa*(dp[o]-8*suma), rows blocked by 8 to reuse the activation
 * registers (one activation load feeds 8 vpdpbusd). */
static void i4v2_matvec(float *y, const uint8_t *q4, const float *scale,
                        const int8_t *ap, float sa, int32_t suma, int I, int O){
    const int rb = I>>1; const float bias = 8.f*(float)suma;
    #pragma omp parallel for schedule(static)
    for(int ob=0; ob<O; ob+=8){
        if(O-ob >= 8){
            i4v2_rows8(y+ob, q4+(int64_t)ob*rb, scale+ob, ap, sa, bias, I);
        } else {
            for(int o=ob;o<O;o++)
                y[o]=scale[o]*sa*((float)i4v2_row(q4+(int64_t)o*rb, ap, I)-bias);
        }
    }
}

/* S=1 entry used from matmul_qt_ex (expert down proj, o_proj, lm_head, ...) */
static void i4v2_matmul_s1(float *y, const float *x, const uint8_t *q4,
                           const float *scale, int I, int O){
    int8_t *ap; int32_t suma;
    float sa = i4v2_prep(x, I, &ap, &suma);
    i4v2_matvec(y, q4, scale, ap, sa, suma, I, O);
    g_i4v2_mv_calls++; g_i4v2_bytes += (long long)O*(I>>1);
}

/* gate+up fused: one activation prep + ONE OpenMP region over both matrices
 * (same team-launch saving as matmul_i4_pair). Requires (O&7)==0 so 8-row blocks
 * never straddle the gate/up boundary (expert O=2048 always qualifies). */
static void i4v2_pair(float *yg, float *yu, const float *x,
                      const uint8_t *qg, const float *sg,
                      const uint8_t *qu, const float *su, int I, int O){
    int8_t *ap; int32_t suma;
    float sa = i4v2_prep(x, I, &ap, &suma);
    g_i4v2_pair_calls++; g_i4v2_bytes += 2LL*O*(I>>1);
    const int rb = I>>1; const float bias = 8.f*(float)suma;
    #pragma omp parallel for schedule(static)
    for(int zb=0; zb<2*O; zb+=8){
        int o = zb<O ? zb : zb-O;
        const uint8_t *q = zb<O ? qg : qu;
        const float  *sc = zb<O ? sg : su;
        float         *y = zb<O ? yg : yu;
        i4v2_rows8(y+o, q+(int64_t)o*rb, sc+o, ap, sa, bias, I);
    }
}

#else  /* no AVX512-VNNI: never selected (i4v2_ok=0), stubs keep the call sites valid */
#define I4V2_AVAILABLE 0
static inline int i4v2_ok(int I){ (void)I; return 0; }
static void i4v2_matmul_s1(float *y, const float *x, const uint8_t *q4,
                           const float *scale, int I, int O){
    (void)y;(void)x;(void)q4;(void)scale;(void)I;(void)O;
}
static void i4v2_pair(float *yg, float *yu, const float *x,
                      const uint8_t *qg, const float *sg,
                      const uint8_t *qu, const float *su, int I, int O){
    (void)yg;(void)yu;(void)x;(void)qg;(void)sg;(void)qu;(void)su;(void)I;(void)O;
}
#endif
#endif /* KERN_I4V2_H */
