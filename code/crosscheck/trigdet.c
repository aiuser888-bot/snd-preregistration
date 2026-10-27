/* Independent C implementation of the deterministic sin/cos of protocol 7(D) (coefficients, argument reduction, kernels, quadrant rule).
 *
 * Implements: protocol 7(D) (deterministic sin/cos), 12.5.1 step 5 (E1: an independent implementation reproduces the known-answer vectors).
 * Verified by: tests/test_snd.py::test_trigdet_c_matches_python
 *
 * Reads binary64 bit patterns (16 hexadecimal digits, one per line) from standard input and writes, for each, the bit patterns of sin and cos:
 *     x_bits sin_bits cos_bits
 * Build with fused multiply-add contraction OFF (the algorithm is defined as separately rounded operations):
 *     gcc -O2 -ffp-contract=off -fno-fast-math trigdet.c -o trigdet -lm        (-lm is not needed by this program; floor is the only library call)
 * Exit status 2 for an argument outside 0 <= x <= 4 pi (or NaN), as the Python module raises ValueError.
 * The source refuses to compile under -ffast-math or -ffinite-math-only (#error below).  A fused multiply-add cannot be detected at compile time; a build that
 * contracts (the default of GCC on targets with FMA unless -ffp-contract=off is given) differs from the known-answer vectors in the last bit of some rows
 * (55 of 3088 on x86-64 with -mfma) and is rejected by the qualification test, which compares bits.  Build on 32-bit x86 with -msse2 -mfpmath=sse (no x87 extended precision).
 */
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "trigdet.c must be built without -ffast-math and -ffinite-math-only (use -fno-fast-math): the algorithm is defined as separately rounded IEEE-754 operations"
#endif
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && FLT_RADIX == 2, "double must be IEEE-754 binary64");

static double from_bits(uint64_t b) { double d; memcpy(&d, &b, sizeof d); return d; }
static uint64_t to_bits(double d) { uint64_t b; memcpy(&b, &d, sizeof b); return b; }

#define K(name, bits) static const uint64_t name##_BITS = UINT64_C(0x##bits)
K(INVPIO2, 3fe45f306dc9c883); K(PIO2_1, 3ff921fb54400000); K(PIO2_2, 3dd0b4611a600000); K(PIO2_3, 3ba3198a2e000000);
K(S1, bfc5555555555549); K(S2, 3f8111111110f8a6); K(S3, bf2a01a019c161d5); K(S4, 3ec71de357b1fe7d); K(S5, be5ae5e68a2b9ceb); K(S6, 3de5d93a5acfd57c);
K(C1, 3fa555555555554c); K(C2, bf56c16c16c15177); K(C3, 3efa01a019cb1590); K(C4, be927e4f809c52ad); K(C5, 3e21ee9ebdb4b1c4); K(C6, bda8fae9be8838d4);

static int sincos_det(double x, double *sin_out, double *cos_out)
{
    const double INVPIO2 = from_bits(INVPIO2_BITS), P1 = from_bits(PIO2_1_BITS), P2 = from_bits(PIO2_2_BITS), P3 = from_bits(PIO2_3_BITS);
    const double s1 = from_bits(S1_BITS), s2 = from_bits(S2_BITS), s3 = from_bits(S3_BITS), s4 = from_bits(S4_BITS), s5 = from_bits(S5_BITS), s6 = from_bits(S6_BITS);
    const double c1 = from_bits(C1_BITS), c2 = from_bits(C2_BITS), c3 = from_bits(C3_BITS), c4 = from_bits(C4_BITS), c5 = from_bits(C5_BITS), c6 = from_bits(C6_BITS);
    const double xmax = 4.0 * 3.141592653589793;
    if (!(x >= 0.0 && x <= xmax)) return 1;
    /* One IEEE-754 operation per statement; -ffp-contract=off keeps the compiler from fusing a multiply and an add (on ARM64, GCC fuses by default). */
    double a = x * INVPIO2;
    double bb = a + 0.5;
    double k = floor(bb);
    double kp1 = k * P1, kp2 = k * P2, kp3 = k * P3;
    double t = x - kp1;
    double u = t - kp2;
    double r = u - kp3;
    double z = r * r;
    double v = z * r;
    double m, h, w, s, c;
    m = z * s6; h = s5 + m;
    m = z * h;  h = s4 + m;
    m = z * h;  h = s3 + m;
    m = z * h;  h = s2 + m;                      /* h = p of the Python module */
    m = z * h;  h = s1 + m;
    m = v * h;  s = r + m;
    m = z * c6; w = c5 + m;
    m = z * w;  w = c4 + m;
    m = z * w;  w = c3 + m;
    m = z * w;  w = c2 + m;
    m = z * w;  w = c1 + m;
    w = z * w;
    {
        double hz = 0.5 * z, zw = z * w, d = hz - zw;
        c = 1.0 - d;
    }
    switch (((int64_t)k) & 3) {
    case 0: *sin_out = s;  *cos_out = c;  break;
    case 1: *sin_out = c;  *cos_out = -s; break;
    case 2: *sin_out = -s; *cos_out = -c; break;
    default: *sin_out = -c; *cos_out = s; break;
    }
    return 0;
}

int main(void)
{
    char line[128];
    while (fgets(line, sizeof line, stdin)) {
        unsigned long long xb;
        if (sscanf(line, "%llx", &xb) != 1) continue;
        double s, c;
        if (sincos_det(from_bits((uint64_t)xb), &s, &c)) return 2;
        printf("%016llx %016llx %016llx\n", xb, (unsigned long long)to_bits(s), (unsigned long long)to_bits(c));
    }
    return 0;
}
