/* Native kernel of the HDP-CPP blocked Gibbs sampler (dwt_hdpcpp/hdpcpp.py).
 *
 * The same sweep as HDPCPP.sweep - backward messages over explicit durations, forward sampling of
 * the segments, NIG cluster parameters, CPP rates, transition weights, concentrations - written in C
 * for long chains, for calibration tests (docs/11, Theorem 11) and for fast training.
 *
 *   hc_run        a chain on fixed node statistics, with recorded draws and posterior accumulators
 *   hc_messages   the backward messages alone (compared with the Python and MATLAB versions)
 *   hc_prior      independent draws of (parameters, path) from the prior
 *   hc_geweke     the successive-conditional simulator of Geweke (2004): data | parameters, then one sweep
 *
 * Random numbers: xoshiro256++ (Blackman and Vigna) seeded by splitmix64; normal variates by the polar
 * method, gamma variates by Marsaglia-Tsang (in log space, so tiny Dirichlet concentrations do not
 * underflow), Poisson variates by inversion (mean < 10), Hoermann's PTRS and the normal limit (mean > 1e15).
 *
 * Build: cc -O3 -shared -fPIC hdpcpp_kernel.c -lm   (done on first use by dwt_hdpcpp.native)
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define LOG2PI 1.8378770664093454836
#define CRT_EXACT 2000
#define MAXK 512

/* ------------------------------------------------------------------ random numbers */
typedef struct { uint64_t s[4]; double spare; int has; } rng_t;

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t next64(rng_t *r) {
    const uint64_t out = rotl(r->s[0] + r->s[3], 23) + r->s[0], t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl(r->s[3], 45);
    return out;
}

static void seed_rng(rng_t *r, uint64_t x) {
    for (int i = 0; i < 4; i++) {
        x += 0x9e3779b97f4a7c15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
    r->has = 0; r->spare = 0.0;
}

static inline double unif(rng_t *r) {                       /* open interval (0, 1) */
    return ((double)(next64(r) >> 12) + 0.5) * (1.0 / 4503599627370496.0);
}

static double normal(rng_t *r) {
    if (r->has) { r->has = 0; return r->spare; }
    double u, v, q;
    do { u = 2.0 * unif(r) - 1.0; v = 2.0 * unif(r) - 1.0; q = u * u + v * v; } while (q >= 1.0 || q == 0.0);
    q = sqrt(-2.0 * log(q) / q);
    r->spare = v * q; r->has = 1;
    return u * q;
}

/* Accept or reject must not hang on rounding, or two machines draw different chains.  The parameters below can be as large
 * as 1e200 (tables of a state with a tiny weight), and the usual formulas then subtract huge numbers that are nearly equal.
 * These two keep their relative precision: log(1 + t) - t and (1 + e) log(1 + e) - e. */
static double log1p_minus(double t) {
    if (fabs(t) > 1e-3) return log1p(t) - t;
    return -t * t * (1.0 / 2 - t * (1.0 / 3 - t * (1.0 / 4 - t * (1.0 / 5 - t * (1.0 / 6 - t / 7)))));
}

static double deviance(double e) {
    if (fabs(e) > 1e-3) return (1.0 + e) * log1p(e) - e;
    return e * e * (1.0 / 2 - e * (1.0 / 6 - e * (1.0 / 12 - e * (1.0 / 20 - e * (1.0 / 30 - e / 42)))));
}

static double log_gamma_rv(rng_t *r, double a) {            /* log of a Gamma(a, 1) variate */
    double boost = 0.0;
    if (a < 1.0) { boost = log(unif(r)) / a; a += 1.0; }
    const double d = a - 1.0 / 3.0, c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double x, v;
        do { x = normal(r); v = 1.0 + c * x; } while (v <= 0.0);
        v = v * v * v;
        const double lu = log(unif(r)), y = c * x, t = y * (3.0 + y * (3.0 + y));    /* t = v - 1 */
        if (lu < 0.5 * x * x + d * log1p_minus(t)) return log(d * v) + boost;
    }
}

static inline double gamma_rv(rng_t *r, double a) { return exp(log_gamma_rv(r, a)); }

static double beta_rv(rng_t *r, double a, double b) {
    const double x = log_gamma_rv(r, a), y = log_gamma_rv(r, b);
    return 1.0 / (1.0 + exp(y - x));
}

static double neg_log_beta(rng_t *r, double a, double b) {    /* -log w, w ~ Beta(a, b) */
    const double x = log_gamma_rv(r, a > 1e-290 ? a : 1e-290), y = log_gamma_rv(r, b);
    return x > y ? log1p(exp(y - x)) : (y - x) + log1p(exp(x - y));
}

static double poisson_logpmf(double k, double mu, double log_mu) {    /* for large k with the deviance (Loader, 2000) */
    if (k < 1000.0) return -mu + k * log_mu - lgamma(k + 1.0);
    const double i = 1.0 / k, i2 = i * i;
    return -mu * deviance((k - mu) / mu) - 0.5 * (LOG2PI + log(k)) - i * (1.0 / 12 - i2 * (1.0 / 360 - i2 / 1260));
}

static double poisson_rv(rng_t *r, double mu) {
    if (!(mu > 0.0)) return 0.0;
    if (mu > 1e15) return floor(mu + sqrt(mu) * normal(r));
    if (mu < 10.0) {
        const double L = exp(-mu);
        double p = 1.0; int k = -1;
        do { p *= unif(r); k++; } while (p > L);
        return (double)k;
    }
    const double s = sqrt(mu), lm = log(mu), b = 0.931 + 2.53 * s, a = -0.059 + 0.02483 * b;
    const double inva = 1.1239 + 1.1328 / (b - 3.4), vr = 0.9277 - 3.6224 / (b - 2.0);
    for (;;) {
        const double U = unif(r) - 0.5, V = unif(r), us = 0.5 - fabs(U);
        const double k = floor((2.0 * a / us + b) * U + mu + 0.43);
        if (us >= 0.07 && V <= vr) return k;
        if (k < 0.0 || (us < 0.013 && V > us)) continue;
        if (log(V) + log(inva) - log(a / (us * us) + b) <= poisson_logpmf(k, mu, lm)) return k;
    }
}

static void log_dirichlet(rng_t *r, const double *conc, int K, double *p) {   /* p on the simplex */
    double m = -INFINITY, s = 0.0;
    for (int k = 0; k < K; k++) {
        p[k] = log_gamma_rv(r, conc[k] > 1e-300 ? conc[k] : 1e-300);
        if (p[k] > m) m = p[k];
    }
    for (int k = 0; k < K; k++) { p[k] = exp(p[k] - m); s += p[k]; }
    for (int k = 0; k < K; k++) p[k] /= s;
}

static int log_categorical(rng_t *r, const double *lp, int n) {
    double m = -INFINITY, s = 0.0;
    for (int i = 0; i < n; i++) if (lp[i] > m) m = lp[i];
    for (int i = 0; i < n; i++) s += exp(lp[i] - m);
    double u = unif(r) * s, c = 0.0;
    for (int i = 0; i < n; i++) { c += exp(lp[i] - m); if (u < c) return i; }
    for (int i = n - 1; i >= 0; i--) if (lp[i] > -INFINITY) return i;
    return n - 1;
}

static double digamma(double x) {
    double v = 0.0;
    while (x < 6.0) { v -= 1.0 / x; x += 1.0; }
    const double i = 1.0 / x, i2 = i * i;
    return v + log(x) - 0.5 * i - i2 * (1.0 / 12 - i2 * (1.0 / 120 - i2 * (1.0 / 252 - i2 / 240)));
}

static double crt_rv(rng_t *r, double n, double c) {          /* Chinese-restaurant-table count */
    if (!(n > 0.0)) return 0.0;
    if (!(c > 1e-300)) c = 1e-300;                           /* the first customer always opens a table */
    const int N = n > CRT_EXACT ? CRT_EXACT : (int)n;
    double m = 0.0;
    for (int i = 0; i < N; i++) if (unif(r) * (c + i) < c) m += 1.0;
    if (n > CRT_EXACT) m += poisson_rv(r, c * (digamma(c + n) - digamma(c + CRT_EXACT)));
    return m;
}

/* ------------------------------------------------------------------ model */
enum { DUR_POISSON = 0, DUR_GEOMETRIC = 1, DUR_NEGBIN = 2 };

typedef struct {
    int T, K, duration, learn_shape, n_grid, resample, exact;
    double m0, k0, a0, b0, a_lam, b_lam, a_al, b_al, a_ga, b_ga;
    const double *grid;
} cfg_t;

typedef struct { double *beta, *pi0, *pibar, *mu, *sig2, *lam, *r, *alpha, *gamma; } state_t;

typedef struct { double *ell, *Lc, *logp, *logS, *B, *Bs, *lpi, *lpi0, *buf, *dn, *aug, *nk, *stat, *steps;
                 int *seg; } work_t;                        /* seg: (start, length, state) triples */

static work_t *work_alloc(int T, int K, int G) {
    work_t *w = calloc(1, sizeof(work_t));
    w->ell = malloc(sizeof(double) * T * K);   w->Lc = malloc(sizeof(double) * (T + 1) * K);
    w->logp = malloc(sizeof(double) * (T + 2) * K); w->logS = malloc(sizeof(double) * (T + 2) * K);
    w->B = malloc(sizeof(double) * (T + 1) * K); w->Bs = malloc(sizeof(double) * T * K);
    w->lpi = malloc(sizeof(double) * K * K);   w->lpi0 = malloc(sizeof(double) * K);
    int nb = T > K ? T : K; nb = nb > G ? nb : G;
    w->buf = malloc(sizeof(double) * (nb + 2)); w->dn = malloc(sizeof(double) * (nb + 2));
    w->aug = malloc(sizeof(double) * (K + 1) * K);
    w->nk = malloc(sizeof(double) * 3 * K);    w->stat = malloc(sizeof(double) * 4 * K);
    w->steps = malloc(sizeof(double) * (T + 1)); w->seg = malloc(sizeof(int) * 3 * (T + 1));
    return w;
}

static void work_free(work_t *w) {
    free(w->ell); free(w->Lc); free(w->logp); free(w->logS); free(w->B); free(w->Bs); free(w->lpi);
    free(w->lpi0); free(w->buf); free(w->dn); free(w->aug); free(w->nk); free(w->stat);
    free(w->steps); free(w->seg); free(w);
}

/* log p_k(d) and log P(D_k >= d), d = 1..T (row d, column k) */
static void duration_tables(const cfg_t *c, const state_t *s, double *logp, double *logS) {
    const int T = c->T, K = c->K;
    for (int k = 0; k < K; k++) {
        const double lam = s->lam[k];
        if (c->duration == DUR_GEOMETRIC) {
            const double p = 1.0 / (1.0 + lam), lq = log1p(-p);
            for (int d = 1; d <= T; d++) { logp[d * K + k] = log(p) + (d - 1) * lq; logS[d * K + k] = (d - 1) * lq; }
            continue;
        }
        const double r = c->duration == DUR_NEGBIN ? s->r[k] : 0.0, p = r / (r + lam), q = lam / (r + lam);
        double lp = c->duration == DUR_NEGBIN ? r * log(p) : -lam;
        logp[1 * K + k] = lp;
        for (int d = 2; d <= T; d++) {
            const double n = d - 1.0;                        /* pmf(n) / pmf(n - 1) */
            lp += c->duration == DUR_NEGBIN ? log((n - 1.0 + r) * q / n) : log(lam / n);
            logp[d * K + k] = lp;
        }
        /* tail beyond T by its series, then S(d) = S(d + 1) + p(d) */
        double term = 1.0, tail = 1.0, n = T - 1.0;
        for (int j = 0; j < 200000; j++) {
            const double ratio = c->duration == DUR_NEGBIN ? (n + r) * q / (n + 1.0) : lam / (n + 1.0);
            term *= ratio; tail += term; n += 1.0;
            if (ratio < 1.0 && term < 1e-17 * tail * (1.0 - ratio)) break;
        }
        double S = exp(logp[T * K + k]) * tail;
        logS[T * K + k] = logp[T * K + k] + log(tail);
        for (int d = T - 1; d >= 1; d--) { S += exp(logp[d * K + k]); logS[d * K + k] = log(S); }
        logS[1 * K + k] = 0.0;
    }
}

static void log_transitions(const cfg_t *c, const state_t *s, double *lpi, double *lpi0) {
    const int K = c->K;
    for (int j = 0; j < K; j++) {
        double t = 0.0;
        for (int k = 0; k < K; k++) if (k != j) t += s->pibar[j * K + k];
        for (int k = 0; k < K; k++)
            lpi[j * K + k] = k == j ? -INFINITY : (t > 0.0 ? log(s->pibar[j * K + k] / t) : -log(K - 1.0));
        lpi0[j] = log(s->pi0[j]);
    }
}

static void node_loglik(const cfg_t *c, const state_t *s, const double *st, double *ell) {
    const int T = c->T, K = c->K;                            /* st: n, sw, swy, swyy, slogw (5 x T) */
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            const double mu = s->mu[k], v = s->sig2[k];
            const double q = st[3 * T + t] - 2.0 * mu * st[2 * T + t] + mu * mu * st[T + t];
            ell[t * K + k] = -0.5 * st[t] * (LOG2PI + log(v)) + 0.5 * st[4 * T + t] - q / (2.0 * v);
        }
}

static double lse(const double *a, int n) {
    double m = -INFINITY, s = 0.0;
    for (int i = 0; i < n; i++) if (a[i] > m) m = a[i];
    if (m == -INFINITY) return m;
    for (int i = 0; i < n; i++) s += exp(a[i] - m);
    return m + log(s);
}

static void backward(const cfg_t *c, work_t *w) {
    const int T = c->T, K = c->K;
    for (int k = 0; k < K; k++) w->Lc[k] = 0.0;
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) w->Lc[(t + 1) * K + k] = w->Lc[t * K + k] + w->ell[t * K + k];
    for (int k = 0; k < K; k++) w->B[T * K + k] = 0.0;
    for (int t = T - 1; t >= 0; t--) {
        const int D = T - t;
        for (int k = 0; k < K; k++) {
            for (int d = 1; d <= D; d++)
                w->buf[d - 1] = (d == D ? w->logS[D * K + k] : w->logp[d * K + k]) + w->Lc[(t + d) * K + k]
                                - w->Lc[t * K + k] + w->B[(t + d) * K + k];
            w->Bs[t * K + k] = lse(w->buf, D);
        }
        for (int k = 0; k < K; k++) {
            if (t == 0) { w->B[k] = 0.0; continue; }
            for (int j = 0; j < K; j++) w->buf[j] = w->lpi[k * K + j] + w->Bs[t * K + j];
            w->B[t * K + k] = lse(w->buf, K);
        }
    }
}

static int forward_sample(const cfg_t *c, work_t *w, rng_t *g) {
    const int T = c->T, K = c->K;
    int t = 0, prev = -1, n = 0;
    while (t < T) {
        for (int k = 0; k < K; k++) w->buf[k] = (prev < 0 ? w->lpi0[k] : w->lpi[prev * K + k]) + w->Bs[t * K + k];
        const int k = log_categorical(g, w->buf, K), D = T - t;
        for (int d = 1; d <= D; d++)
            w->buf[d - 1] = (d == D ? w->logS[D * K + k] : w->logp[d * K + k]) + w->Lc[(t + d) * K + k]
                            - w->Lc[t * K + k] + w->B[(t + d) * K + k];
        const int d = log_categorical(g, w->buf, D) + 1;
        w->seg[3 * n] = t; w->seg[3 * n + 1] = d; w->seg[3 * n + 2] = k; n++;
        t += d; prev = k;
    }
    return n;
}

/* N | N >= n0 for the step count of cluster k (completion of the censored last segment) */
static double complete_steps(const cfg_t *c, const state_t *s, rng_t *g, int k, double n0) {
    const double lam = s->lam[k];
    if (c->duration == DUR_GEOMETRIC) {
        const double lq = log(lam / (1.0 + lam));
        return n0 + floor(log(unif(g)) / lq);
    }
    const double r = s->r[k], q = lam / (r + lam);
    if (lam > n0) {                                          /* n0 below the mean: rejection */
        for (;;) {
            const double n = c->duration == DUR_NEGBIN ? poisson_rv(g, gamma_rv(g, r) * lam / r) : poisson_rv(g, lam);
            if (n >= n0) return n;
        }
    }
    double term = 1.0, tot = 1.0, n = n0;                    /* tail inversion with relative weights */
    for (int j = 0; j < 200000; j++) {
        const double ratio = c->duration == DUR_NEGBIN ? (n + r) * q / (n + 1.0) : lam / (n + 1.0);
        term *= ratio; tot += term; n += 1.0;
        if (ratio < 1.0 && term < 1e-17 * tot * (1.0 - ratio)) break;
    }
    double u = unif(g) * tot, cum = 1.0; term = 1.0; n = n0;
    while (cum < u) {
        const double ratio = c->duration == DUR_NEGBIN ? (n + r) * q / (n + 1.0) : lam / (n + 1.0);
        term *= ratio; cum += term; n += 1.0;
        if (term == 0.0) break;
    }
    return n;
}

/* ---- concentrations and weights, exact (docs/11, Theorem 11) */
static void weights_exact(const cfg_t *c, state_t *s, work_t *w, rng_t *g, int nseg) {
    const int K = c->K, first = w->seg[2];
    double *n = w->aug, *mk = w->dn, *conc = w->nk, q[MAXK];
    memset(n, 0, sizeof(double) * K * K);
    for (int i = 0; i + 1 < nseg; i++) n[w->seg[3 * i + 2] * K + w->seg[3 * i + 5]] += 1.0;
    for (int k = 0; k < K; k++) mk[k] = k == first ? 1.0 : 0.0;   /* the first segment opens one table */
    double tables = 0.0, rate = 0.0;
    for (int j = 0; j < K; j++) {
        double dep = 0.0, others = 0.0;
        for (int k = 0; k < K; k++) if (k != j) { dep += n[j * K + k]; others += s->beta[k]; }
        if (dep <= 0.0) continue;
        const double L = neg_log_beta(g, *s->alpha * others, dep), v = poisson_rv(g, *s->alpha * s->beta[j] * L);
        mk[j] += v; tables += v; rate += L;                  /* tables of the skipped self-transitions */
        for (int k = 0; k < K; k++) if (k != j && n[j * K + k] > 0.0) {
            const double t = crt_rv(g, n[j * K + k], *s->alpha * s->beta[k]);
            mk[k] += t; tables += t;
        }
    }
    if (c->resample) {
        double tot = 0.0, second = 0.0;
        for (int k = 0; k < K; k++) { tot += mk[k]; second += crt_rv(g, mk[k], *s->gamma / K); }
        const double x = gamma_rv(g, c->a_ga + second);      /* one draw per statement: C leaves the order of two calls */
        *s->gamma = x / (c->b_ga + neg_log_beta(g, *s->gamma, tot));      /* in one expression open, and compilers differ */
        *s->alpha = gamma_rv(g, c->a_al + tables) / (c->b_al + rate);
    }
    for (int k = 0; k < K; k++) conc[k] = *s->gamma / K + mk[k];
    log_dirichlet(g, conc, K, s->beta);
    for (int k = 0; k < K; k++) conc[k] = *s->alpha * s->beta[k] + (k == first ? 1.0 : 0.0);
    log_dirichlet(g, conc, K, s->pi0);
    for (int j = 0; j < K; j++) {                            /* law of the next state: zero diagonal */
        int i = 0;
        for (int k = 0; k < K; k++) if (k != j) conc[i++] = *s->alpha * s->beta[k] + n[j * K + k];
        log_dirichlet(g, conc, K - 1, q);
        i = 0;
        for (int k = 0; k < K; k++) s->pibar[j * K + k] = k == j ? 0.0 : q[i++];
    }
}

/* ---- the update of release 1.0: auxiliary counts of the skipped steps, weights first, concentrations last */
static void weights_v1(const cfg_t *c, state_t *s, work_t *w, rng_t *g, int nseg) {
    const int K = c->K;
    double *aug = w->aug, *mk = w->dn, *conc = w->nk, nz[MAXK + 1], mtot = 0.0, kbar = 0.0;
    memset(aug, 0, sizeof(double) * (K + 1) * K);
    aug[w->seg[2]] = 1.0;                                    /* row 0: the initial state */
    for (int i = 0; i + 1 < nseg; i++) aug[(w->seg[3 * i + 2] + 1) * K + w->seg[3 * i + 5]] += 1.0;
    for (int j = 0; j < K; j++) {
        double dep = 0.0, p = s->pibar[j * K + j];
        for (int k = 0; k < K; k++) dep += aug[(j + 1) * K + k];
        p = p < 1e-12 ? 1e-12 : (p > 1.0 - 1e-9 ? 1.0 - 1e-9 : p);
        if (dep > 0.0) aug[(j + 1) * K + j] += poisson_rv(g, gamma_rv(g, dep) * p / (1.0 - p));
    }
    for (int k = 0; k < K; k++) mk[k] = 0.0;
    for (int j = 0; j <= K; j++) {
        nz[j] = 0.0;
        for (int k = 0; k < K; k++) {
            const double v = crt_rv(g, aug[j * K + k], *s->alpha * s->beta[k]);
            mk[k] += v; mtot += v; nz[j] += aug[j * K + k];
        }
    }
    for (int k = 0; k < K; k++) conc[k] = *s->gamma / K + mk[k];
    log_dirichlet(g, conc, K, s->beta);
    for (int j = 0; j <= K; j++) {
        for (int k = 0; k < K; k++) conc[k] = *s->alpha * s->beta[k] + aug[j * K + k];
        log_dirichlet(g, conc, K, j == 0 ? s->pi0 : s->pibar + (j - 1) * K);
    }
    if (!c->resample) return;
    double sl = 0.0, ss = 0.0;
    for (int j = 0; j <= K; j++) if (nz[j] > 0.0) {
        sl += neg_log_beta(g, *s->alpha + 1.0, nz[j]);
        ss += unif(g) * (nz[j] + *s->alpha) < nz[j] ? 1.0 : 0.0;
    }
    const double shape = c->a_al + mtot - ss;
    *s->alpha = gamma_rv(g, shape > 1e-3 ? shape : 1e-3) / (c->b_al + sl);
    for (int k = 0; k < K; k++) kbar += mk[k] > 0.0 ? 1.0 : 0.0;
    const double rate = c->b_ga + neg_log_beta(g, *s->gamma + 1.0, mtot);
    const double odds = (c->a_ga + kbar - 1.0) / (mtot * rate);
    const double sg = c->a_ga + kbar - (unif(g) < odds / (1.0 + odds) ? 0.0 : 1.0);
    *s->gamma = gamma_rv(g, sg > 1e-3 ? sg : 1e-3) / rate;
}

static void params_update(const cfg_t *c, state_t *s, work_t *w, rng_t *g, const double *st, int nseg) {
    const int T = c->T, K = c->K;
    double *n = w->stat, *sw = n + K, *swy = sw + K, *swyy = swy + K;
    memset(n, 0, sizeof(double) * 4 * K);
    for (int i = 0; i < nseg; i++) {
        const int k = w->seg[3 * i + 2];
        for (int t = w->seg[3 * i]; t < w->seg[3 * i] + w->seg[3 * i + 1]; t++) {
            n[k] += st[t]; sw[k] += st[T + t]; swy[k] += st[2 * T + t]; swyy[k] += st[3 * T + t];
        }
    }
    for (int k = 0; k < K; k++) {                            /* (mu_k, sigma2_k): NIG posterior */
        const double kn = c->k0 + sw[k], mn = (c->k0 * c->m0 + swy[k]) / kn, an = c->a0 + 0.5 * n[k];
        double q = c->k0 * c->m0 * c->m0 + swyy[k] - kn * mn * mn;
        const double bn = c->b0 + 0.5 * (q > 0.0 ? q : 0.0);
        s->sig2[k] = bn / gamma_rv(g, an);
        s->mu[k] = mn + sqrt(s->sig2[k] / kn) * normal(g);
    }
    double *cnt = w->nk, *sum = cnt + K;                     /* CPP rates (and NB shapes) */
    memset(cnt, 0, sizeof(double) * 2 * K);
    for (int i = 0; i < nseg; i++) {
        const int k = w->seg[3 * i + 2];
        double steps = w->seg[3 * i + 1] - 1.0;
        if (i == nseg - 1) steps = complete_steps(c, s, g, k, steps);
        w->steps[i] = steps; cnt[k] += 1.0; sum[k] += steps;
    }
    for (int k = 0; k < K; k++) {
        if (c->duration == DUR_POISSON) s->lam[k] = gamma_rv(g, c->a_lam + sum[k]) / (c->b_lam + cnt[k]);
        else {
            double r = 1.0;
            if (c->duration == DUR_NEGBIN) {
                if (c->learn_shape) {
                    for (int q = 0; q < c->n_grid; q++) {
                        const double rr = c->grid[q];
                        double lw = lgamma(1.0 + rr * cnt[k]) + lgamma(1.0 + sum[k]) - lgamma(2.0 + rr * cnt[k] + sum[k]);
                        for (int i = 0; i < nseg; i++) if (w->seg[3 * i + 2] == k)
                            lw += lgamma(w->steps[i] + rr) - lgamma(rr) - lgamma(w->steps[i] + 1.0);
                        w->buf[q] = lw;
                    }
                    s->r[k] = c->grid[log_categorical(g, w->buf, c->n_grid)];
                }
                r = s->r[k];
            }
            const double p = beta_rv(g, 1.0 + r * cnt[k], 1.0 + sum[k]);
            s->lam[k] = r * (1.0 - p) / (p > 1e-12 ? p : 1e-12);
        }
        if (s->lam[k] < 1e-6) s->lam[k] = 1e-6;
    }
    if (c->exact) weights_exact(c, s, w, g, nseg); else weights_v1(c, s, w, g, nseg);
}

static double sweep(const cfg_t *c, state_t *s, work_t *w, rng_t *g, const double *st, int *nseg) {
    node_loglik(c, s, st, w->ell);
    duration_tables(c, s, w->logp, w->logS);
    log_transitions(c, s, w->lpi, w->lpi0);
    backward(c, w);
    *nseg = forward_sample(c, w, g);
    double ll = 0.0;
    for (int i = 0; i < *nseg; i++) {
        const int t = w->seg[3 * i], d = w->seg[3 * i + 1], k = w->seg[3 * i + 2];
        ll += w->Lc[(t + d) * c->K + k] - w->Lc[t * c->K + k];
    }
    params_update(c, s, w, g, st, *nseg);
    return ll;
}

static void unpack(cfg_t *c, const int *ic, const double *dc, const double *grid) {
    c->T = ic[0]; c->K = ic[1]; c->duration = ic[2]; c->learn_shape = ic[3]; c->n_grid = ic[4];
    c->resample = ic[5]; c->exact = ic[6];
    c->m0 = dc[0]; c->k0 = dc[1]; c->a0 = dc[2]; c->b0 = dc[3]; c->a_lam = dc[4]; c->b_lam = dc[5];
    c->a_al = dc[6]; c->b_al = dc[7]; c->a_ga = dc[8]; c->b_ga = dc[9]; c->grid = grid;
}

/* state vector: beta K, pi0 K, pibar K*K, mu K, sig2 K, lam K, r K, alpha, gamma */
static void bind(state_t *s, double *v, int K) {
    s->beta = v; s->pi0 = v + K; s->pibar = v + 2 * K; s->mu = s->pibar + K * K; s->sig2 = s->mu + K;
    s->lam = s->sig2 + K; s->r = s->lam + K; s->alpha = s->r + K; s->gamma = s->alpha + 1;
}

static int distinct_states(const work_t *w, int nseg, int K) {
    int n = 0;
    for (int k = 0; k < K; k++) for (int i = 0; i < nseg; i++) if (w->seg[3 * i + 2] == k) { n++; break; }
    return n;
}

static void record(const cfg_t *c, const state_t *s, const work_t *w, int nseg, double ll, int *path, double *node,
                   double *scal) {
    const int T = c->T;                                      /* node: mu, sigma2, lambda, r (4 x T) */
    for (int i = 0; i < nseg; i++) {
        const int k = w->seg[3 * i + 2];
        for (int t = w->seg[3 * i]; t < w->seg[3 * i] + w->seg[3 * i + 1]; t++) {
            if (path) path[t] = k;
            if (node) { node[t] = s->mu[k]; node[T + t] = s->sig2[k]; node[2 * T + t] = s->lam[k]; node[3 * T + t] = s->r[k]; }
        }
    }
    if (scal) { scal[0] = nseg; scal[1] = distinct_states(w, nseg, c->K); scal[2] = *s->alpha; scal[3] = *s->gamma;
                scal[4] = ll; }
}

/* ------------------------------------------------------------------ entry points */
int hc_run(const int *ic, const double *dc, const double *grid, const double *st, double *state, long sweeps, long burn,
           long thin, uint64_t seed, double *acc, int *paths, double *nodes, double *scal) {
    /* acc: sum mu_t (T), sum mu_t^2 (T), boundary counts (T), co-assignment counts (T*T), number of kept sweeps */
    cfg_t c; unpack(&c, ic, dc, grid);
    const int T = c.T, K = c.K;
    if (K > MAXK) return -1;
    state_t s; bind(&s, state, K);
    rng_t g; seed_rng(&g, seed);
    work_t *w = work_alloc(T, K, c.n_grid);
    int *z = malloc(sizeof(int) * T);
    long rec = 0;
    for (long it = 0; it < sweeps; it++) {
        int nseg; const double ll = sweep(&c, &s, w, &g, st, &nseg);
        if (it < burn) continue;
        if (acc) {
            for (int i = 0; i < nseg; i++) {
                const int k = w->seg[3 * i + 2];
                if (i) acc[2 * T + w->seg[3 * i]] += 1.0;
                for (int t = w->seg[3 * i]; t < w->seg[3 * i] + w->seg[3 * i + 1]; t++) {
                    acc[t] += s.mu[k]; acc[T + t] += s.mu[k] * s.mu[k]; z[t] = k;
                }
            }
            double *co = acc + 3 * T;
            for (int a = 0; a < T; a++) for (int b = 0; b < T; b++) if (z[a] == z[b]) co[a * T + b] += 1.0;
            acc[3 * T + T * T] += 1.0;
        }
        if (thin > 0 && (it - burn) % thin == 0) {
            record(&c, &s, w, nseg, ll, paths ? paths + rec * T : 0, nodes ? nodes + rec * 4 * T : 0,
                   scal ? scal + rec * 5 : 0);
            rec++;
        }
    }
    free(z); work_free(w);
    return 0;
}

int hc_messages(const int *ic, const double *dc, const double *grid, const double *ell, double *state, double *logp,
                double *logS, double *Bstar, double *B) {
    cfg_t c; unpack(&c, ic, dc, grid);
    const int T = c.T, K = c.K;
    state_t s; bind(&s, state, K);
    work_t *w = work_alloc(T, K, c.n_grid);
    memcpy(w->ell, ell, sizeof(double) * T * K);
    duration_tables(&c, &s, w->logp, w->logS);
    log_transitions(&c, &s, w->lpi, w->lpi0);
    backward(&c, w);
    memcpy(logp, w->logp + K, sizeof(double) * T * K); memcpy(logS, w->logS + K, sizeof(double) * T * K);
    memcpy(Bstar, w->Bs, sizeof(double) * T * K); memcpy(B, w->B, sizeof(double) * (T + 1) * K);
    work_free(w);
    return 0;
}

/* one draw of (parameters, path) from the prior; leaves the segments in w */
static int prior_draw(const cfg_t *c, state_t *s, work_t *w, rng_t *g) {
    const int T = c->T, K = c->K;
    if (c->resample) { *s->alpha = gamma_rv(g, c->a_al) / c->b_al; *s->gamma = gamma_rv(g, c->a_ga) / c->b_ga; }
    double *conc = w->nk;
    for (int k = 0; k < K; k++) conc[k] = *s->gamma / K;
    log_dirichlet(g, conc, K, s->beta);
    for (int k = 0; k < K; k++) conc[k] = *s->alpha * s->beta[k];
    log_dirichlet(g, conc, K, s->pi0);
    for (int j = 0; j < K; j++) {                            /* next-state law Dir(alpha beta_k, k != j) */
        double q[MAXK]; int i = 0;
        for (int k = 0; k < K; k++) if (k != j) w->dn[i++] = conc[k];
        log_dirichlet(g, w->dn, K - 1, q);
        i = 0;
        for (int k = 0; k < K; k++) s->pibar[j * K + k] = k == j ? 0.0 : q[i++];
    }
    for (int k = 0; k < K; k++) {
        s->sig2[k] = c->b0 / gamma_rv(g, c->a0);
        s->mu[k] = c->m0 + sqrt(s->sig2[k] / c->k0) * normal(g);
        if (c->duration == DUR_POISSON) s->lam[k] = gamma_rv(g, c->a_lam) / c->b_lam;
        else {
            if (c->duration == DUR_NEGBIN && c->learn_shape) s->r[k] = c->grid[(int)(unif(g) * c->n_grid)];
            const double r = c->duration == DUR_NEGBIN ? s->r[k] : 1.0, p = beta_rv(g, 1.0, 1.0);
            s->lam[k] = r * (1.0 - p) / p;
        }
        if (s->lam[k] < 1e-6) s->lam[k] = 1e-6;
    }
    log_transitions(c, s, w->lpi, w->lpi0);
    int t = 0, prev = -1, n = 0;
    while (t < T) {
        const int k = log_categorical(g, prev < 0 ? w->lpi0 : w->lpi + prev * K, K);
        double d;
        if (c->duration == DUR_POISSON) d = 1.0 + poisson_rv(g, s->lam[k]);
        else if (c->duration == DUR_NEGBIN) d = 1.0 + poisson_rv(g, gamma_rv(g, s->r[k]) * s->lam[k] / s->r[k]);
        else d = 1.0 + floor(log(unif(g)) / log(s->lam[k] / (1.0 + s->lam[k])));
        const int dd = d > T - t ? T - t : (int)d;
        w->seg[3 * n] = t; w->seg[3 * n + 1] = dd; w->seg[3 * n + 2] = k; n++;
        t += dd; prev = k;
    }
    return n;
}

int hc_prior(const int *ic, const double *dc, const double *grid, double *state, long draws, uint64_t seed, int *paths,
             double *nodes, double *scal) {
    cfg_t c; unpack(&c, ic, dc, grid);
    state_t s; bind(&s, state, c.K);
    rng_t g; seed_rng(&g, seed);
    work_t *w = work_alloc(c.T, c.K, c.n_grid);
    for (long i = 0; i < draws; i++) {
        const int n = prior_draw(&c, &s, w, &g);
        record(&c, &s, w, n, 0.0, paths ? paths + i * c.T : 0, nodes ? nodes + i * 4 * c.T : 0, scal ? scal + i * 5 : 0);
    }
    work_free(w);
    return 0;
}

/* data given the parameters and the path of w: sufficient statistics of nobs[t] observations per node */
static void draw_data(const cfg_t *c, const state_t *s, const work_t *w, rng_t *g, int nseg, const double *nobs, double *st) {
    const int T = c->T;
    for (int i = 0; i < nseg; i++) {
        const int k = w->seg[3 * i + 2];
        for (int t = w->seg[3 * i]; t < w->seg[3 * i] + w->seg[3 * i + 1]; t++) {
            const double n = nobs[t], ybar = s->mu[k] + sqrt(s->sig2[k] / n) * normal(g);
            const double ss = n > 1.0 ? 2.0 * s->sig2[k] * gamma_rv(g, 0.5 * (n - 1.0)) : 0.0;
            st[t] = n; st[T + t] = n; st[2 * T + t] = n * ybar; st[3 * T + t] = ss + n * ybar * ybar;
        }
    }
}

int hc_geweke(const int *ic, const double *dc, const double *grid, const double *nobs, double *state, long iters, long thin,
              uint64_t seed, double *nodes, double *scal) {
    /* start from a prior draw; then alternate y | parameters, path (its sufficient statistics) and one sweep */
    cfg_t c; unpack(&c, ic, dc, grid);
    const int T = c.T;
    state_t s; bind(&s, state, c.K);
    rng_t g; seed_rng(&g, seed);
    work_t *w = work_alloc(T, c.K, c.n_grid);
    double *st = calloc(5 * T, sizeof(double));
    int nseg = prior_draw(&c, &s, w, &g);
    long rec = 0;
    for (long it = 0; it < iters; it++) {
        draw_data(&c, &s, w, &g, nseg, nobs, st);
        const double ll = sweep(&c, &s, w, &g, st, &nseg);
        if (it % thin == 0) {
            record(&c, &s, w, nseg, ll, 0, nodes ? nodes + rec * 4 * T : 0, scal ? scal + rec * 5 : 0);
            rec++;
        }
    }
    free(st); work_free(w);
    return 0;
}

int hc_restart(const int *ic, const double *dc, const double *grid, const double *nobs, double *state, long reps, long sweeps,
               uint64_t seed, double *nodes, double *scal) {
    /* reps times: parameters, path and data from the model, then `sweeps` sweeps from the truth; the last draw is kept */
    cfg_t c; unpack(&c, ic, dc, grid);
    const int T = c.T;
    state_t s; bind(&s, state, c.K);
    rng_t g; seed_rng(&g, seed);
    work_t *w = work_alloc(T, c.K, c.n_grid);
    double *st = calloc(5 * T, sizeof(double));
    for (long i = 0; i < reps; i++) {
        int nseg = prior_draw(&c, &s, w, &g);
        double ll = 0.0;
        draw_data(&c, &s, w, &g, nseg, nobs, st);
        for (long it = 0; it < sweeps; it++) ll = sweep(&c, &s, w, &g, st, &nseg);
        record(&c, &s, w, nseg, ll, 0, nodes ? nodes + i * 4 * T : 0, scal ? scal + i * 5 : 0);
    }
    free(st); work_free(w);
    return 0;
}
