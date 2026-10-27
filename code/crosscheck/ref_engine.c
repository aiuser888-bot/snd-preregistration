/* Compiled reference engine for the statistic of protocol 7(D): U (and U_mon, protocol 12.2) in integer fixed-point arithmetic at P = 128 bits.
 *
 * Implements: protocol 7(D) (reference value of U and U_mon at P = 128; compiled implementation of the precision schedule's first step), 4 (second-tier resolution),
 *             12.2 (U_mon = sum_c F_c Qbar_c).
 * Verified by: tests/test_snd.py::test_c_reference_engine_matches_python, test_c_reference_engine_error_analysis, test_c_reference_engine_threads_and_classes
 *
 * What it computes.  Inputs: f (weights, the sealed f~) and theta (angles) as binary64 arrays, taken as the exact binary values they are; theta in [0, 4 pi].
 * For every term it computes c = cos(theta) and s = sin(theta) as integers in units of 2^-128 (|c/2^128 - cos theta| < 0.5 + 2^-50 units, see below), and
 * sums the exact products f_i c_i and f_i s_i: f_i = m_i 2^e_i with an integer m_i (|m_i| < 2^53), the products m_i c_i are added into one 256-bit signed
 * accumulator per exponent e_i -- an exact integer sum, so the result does not depend on the number of threads or on their order.  The program prints, per exponent,
 *     bucket e  Re  Im  mass          Re = sum m c, Im = sum m s (256-bit two's complement, 64 hex digits), mass = sum |m| (128 bits, 32 hex digits)
 * and the caller forms U = sum_e (Re_e + i Im_e) 2^(e-128) exactly; the enclosure is |Re U - re| <= mass 2^-128 (each cos/sin value within one unit), as in
 * highprec.reference_U with P = 128.  Class mode (U_mon): per class the exact count n_c, the sums of c and s, and the exact sums of m_i per exponent.
 *
 * Method and error analysis (u = 2^-191; numbers are 192-bit unsigned integers X meaning X u, always < 2; "e <= n" means an error of at most n u).
 *   1. theta = M 2^E exactly; t = floor(theta 2^191) (error < 1).  k = nearest integer to theta (2/pi), computed in binary64 (k = 0..8; a wrong k at an exact
 *      half would only give |r| up to pi/4 + 2^-50, which the code accepts up to 0.786).  r = t - k H with H = floor(pi/2 2^191) (constant below, equal to
 *      highprec.pi_fixed(263) >> 73 by the test): error <= 1 + 8 = 9.  a = |r| <= 0.786.
 *   2. a2 = floor(a a / 2^191): error <= 1 + 2 (0.786) 9 < 16.   inv_d = floor(2^191 / d) for d = (2j-1)(2j) (cos) and (2j)(2j+1) (sin), j = 1..22
 *      (d >= 2).  b_j = floor(a2 inv_d / 2^191) is within 16 inv_d/2^191 + (a2 <= 0.62) + 1 <= 10 of a^2/d, and a^2/d <= 0.31.
 *   3. Horner:  c_23 = 1;  c_j = 1 - floor(b_j c_{j+1} / 2^191)  (j = 22..1);  cos a is c_1.  Same for s_j with the sin divisors;  sin a = floor(a s_1 / 2^191).
 *      Truncation: replacing the true c_23 by 1 changes c_1 by at most a^46/46! < 3e-63 (< 1e-5 u); for sin at most a^47/47!.  Rounding: with e_j the error of c_j,
 *      e_j <= 1 + 10 + 0.31 e_{j+1} (all c <= 1), so e_1 <= 11 / 0.69 < 16; sin: e(s_1) < 16, sin a = a s_1 adds 1 + 9 + 0.786 * 16 < 23.  So both values are within
 *      23 u = 23 2^-191 of the exact cos and sin of r.
 *   4. The quadrant rotation by k mod 4 is exact (swaps and signs).  The value is rounded to the nearest unit of 2^-128:  (x + 2^62 u) >> 63, rounding adds at most
 *      0.5 unit, so |c128 - cos(theta) 2^128| <= 0.5 + 23 2^-63 < 0.5 + 2^-58 < 1 unit, which is the bound used for the enclosure.
 * tests/test_snd.py::test_c_reference_engine_error_analysis recomputes the recurrence above in exact arithmetic and compares the unrounded values (mode sincos191)
 * with highprec.sincos_fixed at 230 bits on the known-answer angles, on angles near pi/4 + k pi/2 and on random angles.
 *
 * Build:  gcc -O3 -funroll-loops -ffp-contract=off -fno-fast-math -fopenmp -o ref_engine ref_engine.c -lm
 *          (-fopenmp optional: threads; the integer result is identical with any number of threads and, in the tests, with -O0 to -O3; -O2 is about twice as slow.
 *          The arithmetic is integer except for three uses of binary64: the validity checks of the input (finite, 0 <= theta <= 4 pi), the choice of k in step 1,
 *          and the timing.  -ffast-math or -ffinite-math-only may remove the validity checks, so the source refuses to compile with either (#error below);
 *          -ffp-contract=off makes theta (2/pi) + 0.5 two separately rounded operations, so that k, and with it every output integer, is the same for every
 *          compiler and target.  A different k at an exact half would still give a value inside the error bound of step 3, only possibly a different last bit.)
 * Usage:  ref_engine [-t threads] plain   f.bin theta.bin           binary64 arrays of the same length, little-endian (decoded byte by byte: any host order)
 *         ref_engine [-t threads] classes f.bin theta.bin cls.bin ncls     cls.bin: int32 little-endian class labels 0..ncls-1
 *         ref_engine sincos | sincos191        (stdin: one 16-digit hexadecimal binary64 bit pattern per line) prints  bits  cos  sin  as sign and 48 hexadecimal digits
 *                                              of the magnitude, in units of 2^-128 (sincos) or of the unrounded 2^-191 (sincos191)
 * Exit status 2: invalid input (non-finite f, theta outside [0, 4 pi], file/size problems).
 */
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "ref_engine.c must be built without -ffast-math and -ffinite-math-only (use -fno-fast-math): the checks for non-finite input rely on IEEE-754 semantics"
#endif
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && FLT_RADIX == 2, "double must be IEEE-754 binary64");
#ifdef _OPENMP
#include <omp.h>
#endif

typedef uint64_t u64;
typedef int64_t i64;
typedef unsigned __int128 u128;

#define JTERMS 22

typedef struct { u64 l[3]; } fx;                    /* X = l[2] 2^128 + l[1] 2^64 + l[0], value X 2^-191 */

static const fx HALF_PI = {{0x29024e088a67cc74ULL, 0xc4c6628b80dc1cd1ULL, 0xc90fdaa22168c234ULL}};   /* floor(pi/2 * 2^191) */
static fx ONE;
static fx INV_COS[JTERMS + 1], INV_SIN[JTERMS + 1];

static fx mulfix(fx x, fx y)                        /* floor(x y / 2^191) */
{
    u64 p[6];
    for (int i = 0; i < 6; i++) p[i] = 0;
    for (int i = 0; i < 3; i++) {
        u64 carry = 0;
        for (int j = 0; j < 3; j++) {
            u128 t = (u128)x.l[i] * y.l[j] + p[i + j] + carry;
            p[i + j] = (u64)t;
            carry = (u64)(t >> 64);
        }
        p[i + 3] = carry;
    }
    fx r;
    r.l[0] = (p[2] >> 63) | (p[3] << 1);
    r.l[1] = (p[3] >> 63) | (p[4] << 1);
    r.l[2] = (p[4] >> 63) | (p[5] << 1);
    return r;
}

static fx subfx(fx x, fx y)                         /* x - y, requires x >= y */
{
    fx r;
    u64 borrow = 0;
    for (int i = 0; i < 3; i++) {
        u128 t = (u128)x.l[i] - y.l[i] - borrow;
        r.l[i] = (u64)t;
        borrow = (u64)((t >> 64) & 1);
    }
    return r;
}

static fx recip(u64 d)                              /* floor(2^191 / d), d >= 2 */
{
    u64 n[3] = {0, 0, 1ULL << 63}, q[3];
    u64 rem = 0;
    for (int i = 2; i >= 0; i--) {
        u128 cur = ((u128)rem << 64) | n[i];
        q[i] = (u64)(cur / d);
        rem = (u64)(cur % d);
    }
    fx r = {{q[0], q[1], q[2]}};
    return r;
}

static void init_tables(void)
{
    ONE.l[0] = ONE.l[1] = 0; ONE.l[2] = 1ULL << 63;
    for (int j = 1; j <= JTERMS; j++) {
        INV_COS[j] = recip((u64)(2 * j - 1) * (u64)(2 * j));
        INV_SIN[j] = recip((u64)(2 * j) * (u64)(2 * j + 1));
    }
}

/* cos and sin of theta (binary64 in [0, 4 pi]) in units of 2^-128: magnitudes in three limbs (the top limb is 0 or 1) and signs. */
typedef struct { u64 m[3]; int neg; } sv;

static void to_units(fx x, u64 out[3])              /* (x + 2^62) >> 63 */
{
    u128 t = (u128)x.l[0] + (1ULL << 62);
    u64 l0 = (u64)t, c = (u64)(t >> 64);
    t = (u128)x.l[1] + c; u64 l1 = (u64)t; c = (u64)(t >> 64);
    u64 l2 = x.l[2] + c;
    out[0] = (l0 >> 63) | (l1 << 1);
    out[1] = (l1 >> 63) | (l2 << 1);
    out[2] = l2 >> 63;
}

typedef struct { fx m; int neg; } rv;

static int sincos_raw(double theta, rv *cs, rv *sn)
{
    if (!(theta >= 0.0 && theta <= 4.0 * 3.141592653589793)) return 1;
    u64 bits;
    memcpy(&bits, &theta, sizeof bits);
    int ex = (int)((bits >> 52) & 0x7ff);
    u64 M = bits & ((1ULL << 52) - 1);
    int E;
    if (ex) { M |= 1ULL << 52; E = ex - 1075; } else { E = -1074; }
    int sh = E + 191;                               /* t = floor(M 2^sh), up to 2^195 */
    u64 t[4] = {0, 0, 0, 0};
    if (sh >= 0) {
        int w = sh / 64, b = sh % 64;
        t[w] = M << b;
        if (b && w + 1 < 4) t[w + 1] = M >> (64 - b);
    } else if (-sh < 64) {
        t[0] = M >> (-sh);
    }
    int k = (int)floor(theta * 0.6366197723675814 + 0.5);
    u64 kh[4];                                      /* k H */
    u64 carry = 0;
    for (int i = 0; i < 3; i++) {
        u128 p = (u128)HALF_PI.l[i] * (u64)k + carry;
        kh[i] = (u64)p; carry = (u64)(p >> 64);
    }
    kh[3] = carry;
    int ge = 1;                                     /* t >= k H ? */
    for (int i = 3; i >= 0; i--) {
        if (t[i] != kh[i]) { ge = t[i] > kh[i]; break; }
    }
    const u64 *big = ge ? t : kh, *small = ge ? kh : t;
    u64 d[4], borrow = 0;
    for (int i = 0; i < 4; i++) {
        u128 x = (u128)big[i] - small[i] - borrow;
        d[i] = (u64)x; borrow = (u64)((x >> 64) & 1);
    }
    int neg = !ge;
    if (d[3] != 0 || (double)d[2] > 0.7860 * 9223372036854775808.0) return 1;       /* |r| must not exceed pi/4 + 2^-50 (a few units of safety) */
    fx a = {{d[0], d[1], d[2]}};
    fx a2 = mulfix(a, a);
    fx c = ONE, s = ONE, bc[JTERMS + 1], bs[JTERMS + 1];
    for (int j = 1; j <= JTERMS; j++) { bc[j] = mulfix(a2, INV_COS[j]); bs[j] = mulfix(a2, INV_SIN[j]); }
    for (int j = JTERMS; j >= 1; j--) {
        c = subfx(ONE, mulfix(bc[j], c));
        s = subfx(ONE, mulfix(bs[j], s));
    }
    fx S = mulfix(a, s), C = c;
    fx cm, sm; int cneg, sneg;
    switch (k & 3) {
    case 0:  cm = C; cneg = 0;    sm = S; sneg = neg;  break;
    case 1:  cm = S; cneg = !neg; sm = C; sneg = 0;    break;
    case 2:  cm = C; cneg = 1;    sm = S; sneg = !neg; break;
    default: cm = S; cneg = neg;  sm = C; sneg = 1;    break;
    }
    cs->m = cm; cs->neg = cneg;
    sn->m = sm; sn->neg = sneg;
    return 0;
}

static int sincos_units(double theta, sv *cs, sv *sn)
{
    rv c, s;
    if (sincos_raw(theta, &c, &s)) return 1;
    to_units(c.m, cs->m); cs->neg = c.neg;
    to_units(s.m, sn->m); sn->neg = s.neg;
    return 0;
}

/* ---- 256-bit signed accumulators ---- */
static void acc_add(u64 acc[4], const u64 v[4], int neg)
{
    if (!neg) {
        u64 c = 0;
        for (int i = 0; i < 4; i++) { u128 t = (u128)acc[i] + v[i] + c; acc[i] = (u64)t; c = (u64)(t >> 64); }
    } else {
        u64 b = 0;
        for (int i = 0; i < 4; i++) { u128 t = (u128)acc[i] - v[i] - b; acc[i] = (u64)t; b = (u64)((t >> 64) & 1); }
    }
}

static void acc_merge(u64 acc[4], const u64 v[4])
{
    u64 c = 0;
    for (int i = 0; i < 4; i++) { u128 t = (u128)acc[i] + v[i] + c; acc[i] = (u64)t; c = (u64)(t >> 64); }
}

static void mul_small(const u64 m3[3], u64 m, u64 out[4])   /* out = m3 * m */
{
    u64 carry = 0;
    for (int i = 0; i < 3; i++) { u128 p = (u128)m3[i] * m + carry; out[i] = (u64)p; carry = (u64)(p >> 64); }
    out[3] = carry;
}

static void print256(const u64 v[4])
{
    printf("%016llx%016llx%016llx%016llx", (unsigned long long)v[3], (unsigned long long)v[2], (unsigned long long)v[1], (unsigned long long)v[0]);
}

static void print128(u128 v)
{
    printf("%016llx%016llx", (unsigned long long)(v >> 64), (unsigned long long)v);
}

/* decompose f = m 2^e with a signed 54-bit integer m */
static int decompose(double f, i64 *m, int *e)
{
    if (!isfinite(f)) return 1;
    u64 bits;
    memcpy(&bits, &f, sizeof bits);
    int ex = (int)((bits >> 52) & 0x7ff);
    u64 fr = bits & ((1ULL << 52) - 1);
    if (ex) { fr |= 1ULL << 52; *e = ex - 1075; } else { *e = -1074; }
    *m = (bits >> 63) ? -(i64)fr : (i64)fr;
    return 0;
}

/* The input files are little-endian (protocol 2 and 3.1 fix the byte order of every serialisation).  The bytes are read into the array and each element is
 * then assembled from its eight bytes, lowest first, in place: the result is the same on a big-endian host (a compiler turns the loop into a plain load on a
 * little-endian one). */
static double *read_f64(const char *path, size_t *n)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 0 || sz % 8) { fclose(fp); return NULL; }
    *n = (size_t)sz / 8;
    double *a = (double *)malloc(*n ? *n * 8 : 8);
    if (!a || fread(a, 8, *n, fp) != *n) { fclose(fp); free(a); return NULL; }
    fclose(fp);
    const unsigned char *p = (const unsigned char *)a;
    for (size_t i = 0; i < *n; i++) {
        u64 v = 0;
        for (int k = 7; k >= 0; k--) v = (v << 8) | p[8 * i + (size_t)k];
        memcpy(&a[i], &v, sizeof v);                    /* the eight bytes of element i have all been read above */
    }
    return a;
}

/* int32 little-endian class labels, same treatment */
static int32_t *read_i32(FILE *fp, size_t n)
{
    int32_t *cl = (int32_t *)malloc(n ? n * 4 : 4);
    if (!cl || fread(cl, 4, n, fp) != n) { free(cl); return NULL; }
    const unsigned char *p = (const unsigned char *)cl;
    for (size_t i = 0; i < n; i++) {
        uint32_t v = (uint32_t)p[4 * i] | ((uint32_t)p[4 * i + 1] << 8) | ((uint32_t)p[4 * i + 2] << 16) | ((uint32_t)p[4 * i + 3] << 24);
        memcpy(&cl[i], &v, sizeof v);
    }
    return cl;
}

#define NEXP 2100                                    /* exponents -1074 .. 971 */

typedef struct { u64 re[4], im[4]; u128 mass; int used; } bucket;

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static int run_plain(const double *f, const double *th, size_t n)
{
    bucket *tot = (bucket *)calloc(NEXP, sizeof(bucket));
    int bad = 0;
    double t0 = now();
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        bucket *loc = (bucket *)calloc(NEXP, sizeof(bucket));
        int lbad = 0;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (long long i = 0; i < (long long)n; i++) {
            i64 m; int e;
            if (decompose(f[i], &m, &e)) { lbad = 1; continue; }
            if (m == 0) {                                   /* a zero weight adds nothing; its angle is still checked */
                if (!(th[i] >= 0.0 && th[i] <= 4.0 * 3.141592653589793)) lbad = 1;
                continue;
            }
            sv cs, sn;
            if (sincos_units(th[i], &cs, &sn)) { lbad = 1; continue; }
            u64 am = (u64)(m < 0 ? -m : m);
            int mneg = m < 0;
            bucket *b = &loc[e + 1074];
            u64 pr[4];
            mul_small(cs.m, am, pr); acc_add(b->re, pr, mneg ^ cs.neg);
            mul_small(sn.m, am, pr); acc_add(b->im, pr, mneg ^ sn.neg);
            b->mass += am;
            b->used = 1;
        }
#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            for (int j = 0; j < NEXP; j++) {
                if (!loc[j].used) continue;
                acc_merge(tot[j].re, loc[j].re); acc_merge(tot[j].im, loc[j].im);
                tot[j].mass += loc[j].mass; tot[j].used = 1;
            }
            bad |= lbad;
        }
        free(loc);
    }
    double t1 = now();
    if (bad) { fprintf(stderr, "invalid input\n"); free(tot); return 2; }
    printf("mode plain\nn %zu\nfrac_bits 128\n", n);
    for (int j = 0; j < NEXP; j++) {
        if (!tot[j].used) continue;
        printf("bucket %d ", j - 1074); print256(tot[j].re); printf(" "); print256(tot[j].im); printf(" "); print128(tot[j].mass); printf("\n");
    }
    fprintf(stderr, "compute_seconds %.6f\n", t1 - t0);
    free(tot);
    return 0;
}

static int run_classes(const double *f, const double *th, const int32_t *cl, size_t n, long ncls)
{
    int emin = 100000, emax = -100000, bad = 0;
    for (size_t i = 0; i < n; i++) {
        i64 m; int e;
        if (decompose(f[i], &m, &e)) { fprintf(stderr, "invalid input\n"); return 2; }
        if (cl[i] < 0 || cl[i] >= ncls) { fprintf(stderr, "class label out of range\n"); return 2; }
        if (m) { if (e < emin) emin = e; if (e > emax) emax = e; }
    }
    if (emin > emax) { emin = emax = 0; }
    long nexp = emax - emin + 1;
    if ((double)ncls * nexp * 16.0 > 1e8) { fprintf(stderr, "too many classes x exponents\n"); return 2; }
    size_t cnt = (size_t)ncls * nexp;
    typedef __int128 i128;
    u64 (*Rt)[4] = (u64 (*)[4])calloc(ncls, sizeof *Rt), (*It)[4] = (u64 (*)[4])calloc(ncls, sizeof *It);
    u64 *nt = (u64 *)calloc(ncls, sizeof(u64));
    i128 *St = (i128 *)calloc(cnt ? cnt : 1, sizeof(i128));
    double t0 = now();
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        u64 (*R)[4] = (u64 (*)[4])calloc(ncls, sizeof *R), (*I)[4] = (u64 (*)[4])calloc(ncls, sizeof *I);
        u64 *nn = (u64 *)calloc(ncls, sizeof(u64));
        i128 *S = (i128 *)calloc(cnt ? cnt : 1, sizeof(i128));
        int lbad = 0;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (long long i = 0; i < (long long)n; i++) {
            i64 m = 0; int e = 0;
            decompose(f[i], &m, &e);                            /* finite: checked before the loop */
            sv cs, sn;
            if (sincos_units(th[i], &cs, &sn)) { lbad = 1; continue; }
            long c = cl[i];
            u64 v[4] = {cs.m[0], cs.m[1], cs.m[2], 0};
            acc_add(R[c], v, cs.neg);
            v[0] = sn.m[0]; v[1] = sn.m[1]; v[2] = sn.m[2];
            acc_add(I[c], v, sn.neg);
            nn[c]++;
            if (m) S[(size_t)c * nexp + (e - emin)] += m;
        }
#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            for (long c = 0; c < ncls; c++) { acc_merge(Rt[c], R[c]); acc_merge(It[c], I[c]); nt[c] += nn[c]; }
            for (size_t q = 0; q < cnt; q++) St[q] += S[q];
            bad |= lbad;
        }
        free(R); free(I); free(nn); free(S);
    }
    double t1 = now();
    if (bad) { fprintf(stderr, "invalid input\n"); return 2; }
    printf("mode classes\nn %zu\nncls %ld\nemin %d\nnexp %ld\nfrac_bits 128\n", n, ncls, emin, nexp);
    for (long c = 0; c < ncls; c++) {
        if (!nt[c]) continue;
        printf("class %ld %llu ", c, (unsigned long long)nt[c]); print256(Rt[c]); printf(" "); print256(It[c]); printf("\n");
        for (long q = 0; q < nexp; q++) {
            i128 v = St[(size_t)c * nexp + q];
            if (!v) continue;
            int neg = v < 0;
            u128 mag = neg ? (u128)(-v) : (u128)v;
            printf("mant %ld %ld %c ", c, (long)(emin + q), neg ? '-' : '+'); print128(mag); printf("\n");
        }
    }
    fprintf(stderr, "compute_seconds %.6f\n", t1 - t0);
    free(Rt); free(It); free(nt); free(St);
    return 0;
}

static int run_sincos(int raw)
{
    char line[128];
    while (fgets(line, sizeof line, stdin)) {
        unsigned long long xb;
        if (sscanf(line, "%llx", &xb) != 1) continue;
        double x; u64 b = xb;
        memcpy(&x, &b, sizeof x);
        rv c, s;
        if (sincos_raw(x, &c, &s)) return 2;
        if (!raw) {
            sv cu, su;
            to_units(c.m, cu.m); to_units(s.m, su.m);
            c.m.l[0] = cu.m[0]; c.m.l[1] = cu.m[1]; c.m.l[2] = cu.m[2];
            s.m.l[0] = su.m[0]; s.m.l[1] = su.m[1]; s.m.l[2] = su.m[2];
        }
        printf("%016llx %c%016llx%016llx%016llx %c%016llx%016llx%016llx\n", xb,
               c.neg ? '-' : '+', (unsigned long long)c.m.l[2], (unsigned long long)c.m.l[1], (unsigned long long)c.m.l[0],
               s.neg ? '-' : '+', (unsigned long long)s.m.l[2], (unsigned long long)s.m.l[1], (unsigned long long)s.m.l[0]);
    }
    return 0;
}

int main(int argc, char **argv)
{
    int ai = 1;
    init_tables();
#ifdef _OPENMP
    if (argc > 2 && !strcmp(argv[1], "-t")) { omp_set_num_threads(atoi(argv[2])); ai = 3; }
#else
    if (argc > 2 && !strcmp(argv[1], "-t")) ai = 3;
#endif
    if (ai < argc && !strcmp(argv[ai], "sincos")) return run_sincos(0);
    if (ai < argc && !strcmp(argv[ai], "sincos191")) return run_sincos(1);
    if (argc >= ai + 3 && !strcmp(argv[ai], "plain")) {
        size_t nf, nt;
        double *f = read_f64(argv[ai + 1], &nf), *th = read_f64(argv[ai + 2], &nt);
        if (!f || !th || nf != nt) { fprintf(stderr, "cannot read inputs\n"); return 2; }
        return run_plain(f, th, nf);
    }
    if (argc >= ai + 5 && !strcmp(argv[ai], "classes")) {
        size_t nf, nt;
        double *f = read_f64(argv[ai + 1], &nf), *th = read_f64(argv[ai + 2], &nt);
        FILE *fp = fopen(argv[ai + 3], "rb");
        if (!f || !th || !fp || nf != nt) { fprintf(stderr, "cannot read inputs\n"); return 2; }
        int32_t *cl = read_i32(fp, nf);
        fclose(fp);
        if (!cl) { fprintf(stderr, "class file has the wrong length\n"); return 2; }
        return run_classes(f, th, cl, nf, atol(argv[ai + 4]));
    }
    fprintf(stderr, "usage: ref_engine [-t threads] plain f.bin theta.bin | classes f.bin theta.bin cls.bin ncls | sincos\n");
    return 2;
}
