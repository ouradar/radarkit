//
//  RKIntrapulse.c
//  RadarKit
//
//  Intrapulse-guided velocity estimation. See RKIntrapulse.h for an overview.
//
//  Set-up (once per waveform, in a background thread; region Automatic Model):
//    - the transmitted pulse is measured in the first raw samples of the pulses, and the raw noise at the far end;
//    - the receive bank (pieces of the measured pulse) and the covariance model are built from the measurement;
//    - a waveform whose predicted intrapulse precision is too low is left alone.
//  Stage A (moment workers, per ray, in parallel):
//    - the raw 16-bit samples of each pulse are projected onto the receive bank at every decision gate
//      (raw index qFull + j x fitStep) whose H and V SNR are high enough;
//    - the same-pulse covariance of the projections is fitted with the covariance model by profile maximum
//      likelihood (coarse search with power re-estimation, then a fine search);
//    - each fit is screened (lag-1 coherence, range overlap with stronger echo, near-range echo, H-V check) and
//      turned into a clipped pseudo-likelihood over the Nyquist interval candidates of its own pulse-pair velocity.
//  Stage B (one finisher thread, rays in order):
//    - outer decision: for every decision gate, the candidate interval of its pulse-pair velocity that
//      maximizes the Gaussian-weighted sum of the neighbors' terms (angle x range); a wider footprint is
//      used where no source is available; every ray gate takes the decision of its nearest decision gate;
//    - inner fill: gates without a usable window take the interval implied by a strict, then simple,
//      majority of their decided neighbors (iterated among the gates at or above fillSNR; weaker gates take the
//      majority of the decided gates around them last and pass nothing on);
//    - the V product (float and 8-bit) is updated and the ray is published (RKRayStatusReady).
//
//  Created by David Schvartzman, Boonleng Cheong and Robert Palmer, 11/19/2026.
//

#include <RadarKit/RKIntrapulse.h>
#include <RadarKit/RKMomentEngine.h>
#include <RadarKit/RKRadar.h>

#if defined(RKIntrapulseDoublePrecision)
typedef double ipr;
#else
typedef float ipr;
#endif
// Complex arithmetic is written out explicitly: RadarKit is built without -ffast-math, where C99 complex
// multiplication becomes a library call per product.
typedef struct { ipr re, im; } ipcx;                                       // fit precision
typedef struct { double re, im; } ipdx;                                    // accumulations and GLS
// Likelihood candidates are evaluated in lockstep, one per vector lane (GCC / Clang vector extension; no
// intrinsics or compiler flags needed: 256-bit on AVX targets, split into narrower registers elsewhere).
#define IPB                 8
typedef ipr ipv __attribute__((vector_size(IPB * sizeof(ipr)), aligned(IPB * sizeof(ipr))));

#define IP_K                RKIntrapulseCandidateCount
#define IP_K0               (RKIntrapulseCandidateCount / 2)
#define IP_NP               RKIntrapulseParameterCount
#define IP_FAR_GATES        200                                             // Raw samples at the far end for DC and noise
#define IP_RAY_EMPTY        0
#define IP_RAY_CLAIMED      1
#define IP_RAY_DONE         2
#define IP_RAY_OUTER        3
#define IP_RAY_FINAL        4
#define IP_FIT_TRIED        1
#define IP_FIT_GOOD         2
#define IP_FIT_SOURCE       4
#define IP_DEC_OWN          1
#define IP_DEC_POOLED       2
#define IP_DEC_WIDE         4
#define IP_DEC_INNER        8

#pragma region Types

typedef struct rk_intrapulse_ray {
    uint64_t                         seq;                                   // Sequence number (ray order)
    int                              state;                                 // IP_RAY_*
    uint32_t                         rayIndex;                              // Index in the ray buffer
    RKRay                            *ray;                                  //
    bool                             active;                                // Stage A ran with a model
    int                              model;                                 // Model index
    uint16_t                         configIndex;                           //
    RKMarker                         marker;                                //
    float                            angle;                                 // Center azimuth (PPI) or elevation (RHI)
    float                            startAngle, endAngle;                  //
    double                           doneTime;                              // Time the worker finished (s)
    float                            va;                                    // Nyquist velocity (m/s)
    uint16_t                         pulseCount;                            //
    int                              nGates, stride, rawOffset;             // Ray gate g <-> raw sample g x stride + rawOffset
    int                              nj, qFull, fitStep, L;                 // Decision gate j <-> raw sample qFull + j x fitStep
    float                            rawKm;                                 // Raw sample spacing (km)
    float                            *vppJ;                                 // [nj] PP velocity at the decision gate (RadarKit sign)
    float                            *fnearJ;                               // [nj] near-range share of the window echo
    float                            *vipJ;                                 // [nj] intrapulse velocity (model sign), NAN if none
    float                            *refJ;                                 // [nj] decided velocity at the decision gate
    uint8_t                          *fitJ;                                 // [nj] IP_FIT_*
    uint8_t                          *decJ;                                 // [nj] IP_DEC_*
    int                              nsrc;                                  // Sources (screened fits)
    int                              *srcJ;                                 // [nsrc] decision gate of each source
    float                            *srcL;                                 // [nsrc][7] normalized, clipped terms
    float                            *srcV;                                 // [nsrc] PP velocity of each source
    float                            *srcW;                                 // [nsrc] near-range weight
    float                            *snr;                                  // [nGates] H SNR (dB)
    uint8_t                          *inner;                                // [nGates] no usable window
    float                            *vOuter;                               // [nGates] outer decision
    float                            *vFinal;                               // [nGates] final velocity (NAN = keep PP)
    float                            *vPP;                                  // [nGates] pulse-pair velocity (V before the update)
    int                              capJ, capS, capG;                      // Allocated sizes
    bool                             qcBad;                                 // H-V check failed
    uint32_t                         fitCount, sourceCount;                 //
    double                           fitSeconds;                            //
} RKIntrapulseRay;

typedef struct ip_work {
    int                              capD, capM, capN, capC;
    ipcx                             *Y;                                    // [M][D] bank projections
    ipdx                             *S;                                    // [D][D] sample covariance
    ipcx                             *F;                                    // [cols][D] factor of S (columns)
    ipcx                             *Rp;                                   // [T] packed lower triangle
    ipr                              *Rd;                                   // [D] inverse diagonal of the Cholesky factor
    ipcx                             *Qnp;                                  // [T] packed noise covariance (model of the last call)
    const RKIntrapulseModel          *QnpModel;                             //
    ipcx                             *x;                                    // [D] forward substitution
    ipv                              *vRr, *vRi, *vRd, *vXr, *vXi;          // batch likelihood (lanes = candidates)
    ipdx                             *gK, *gR, *gRi, *gL, *gWK, *gRS;       // GLS work (full matrices)
    int                              *cand;                                 // coarse candidates
    int                              capCand;                               //
} IPWork;

#define IP_AUTO_PULSES          2000                                        // Pulses averaged for the transmitted pulse
#define IP_AUTO_MAX             24                                          // Waveforms remembered while attached
#define IP_AUTO_NOISE_LAGS      6                                           // Lags of the measured noise correlation

// One waveform met while attached (automatic set-up, see the Automatic Model region)
typedef struct ip_auto {
    RKName                           name;                                  // Waveform name (for the log only)
    uint32_t                         hash;                                  // Identity: name, length, sampling rate, samples
    int                              state;                                 // IP_AUTO_*
    int                              L;                                     // Pulse length in raw samples
    double                           fs, wavelength;                        //
    uint32_t                         pulses;                                // Pulses accumulated
    double                           *acc[2];                               // [2 L] sums of I and Q of the first L raw samples
    double                           energy[2];                             // Sum of |x|^2 of the same samples
    uint64_t                         lastUsed;                              // Ray count at the last use (for recycling)
    double                           n0[2];                                 // Raw noise of H and V (quietest ray so far)
    ipdx                             lag[2][IP_AUTO_NOISE_LAGS];            // Noise correlation, lag 0 = 1
    double                           angleSum;                              // Scan angle swept (deg) ...
    uint32_t                         anglePulses;                           // ... in this many pulse intervals
    float                            degreesPerPulse;                       //
    int                              model;                                 // Index in ctx->models when ready
    double                           report[3];                             // Predicted SD at the design SNRs, pieces picked
    pthread_t                        tid;                                   //
    bool                             threadStarted;                         //
    struct rk_intrapulse_engine      *ctx;                                  //
} IPAuto;

struct rk_intrapulse_engine {
    RKName                           name;
    RKMomentEngine                   *engine;
    RKIntrapulseParameters           params;
    IPAuto                           autos[IP_AUTO_MAX];
    int                              autoCount;
    uint64_t                         autoTick;                              // Counts the uses of the waveform records
    bool                             tableWarned;                           // The table-full warning was logged
    RKIntrapulseModel                *models[RKIntrapulseMaximumModelCount];
    int                              modelCount;
    RKIntrapulseRay                  *rays;                                 // Ring of RKIntrapulseRingDepth records
    pthread_mutex_t                  mutex;
    pthread_t                        tidFinisher;
    bool                             wantActive;
    bool                             detaching;
    bool                             resetRequest;                          // Forget the rays in progress (engines stopped)
    int                              busy;                                  // Hooks in progress
    uint64_t                         finSeq;                                // Next ray to publish
    uint32_t                         finIdx;                                // Its ray buffer index
    uint64_t                         outSeq;                                // Next ray for the outer decision
    double                           lastDoneTime;                          //
    FILE                             *diagnostic;                           //
    // Statistics
    uint64_t                         rayCount, activeRayCount, fitCount, sourceCount;
    uint64_t                         gateCount, decidedGateCount, changedGateCount, innerGateCount, wideGateCount;
    double                           fitSeconds;
    double                           finisherSeconds;
    uint32_t                         warnings;
};

#pragma endregion

#pragma region Helpers

static double ipNow(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1.0e-9 * (double)t.tv_nsec;
}

static float ipAngleDifference(const float a, const float b) {
    float d = fmodf(fabsf(a - b), 360.0f);
    return d > 180.0f ? 360.0f - d : d;
}

static float ipCenterAngle(const float a, const float b) {
    float d = fmodf(b - a + 540.0f, 360.0f) - 180.0f;                       // signed minor difference
    float c = a + 0.5f * d;
    return c < 0.0f ? c + 360.0f : (c >= 360.0f ? c - 360.0f : c);
}

static void *ipGrow(void *p, int *cap, const int need, const size_t unit) {
    if (need <= *cap && p != NULL) {
        return p;
    }
    int n = MAX(need, 2 * (*cap));
    void *q = realloc(p, (size_t)n * unit);
    if (q == NULL) {
        RKLog("Error. RKIntrapulse unable to allocate %zu bytes.\n", (size_t)n * unit);
        exit(EXIT_FAILURE);
    }
    *cap = n;
    return q;
}

static inline int ipBin(const float *edges, const int count, const float x) {
    // np.searchsorted(edges, x, 'right') - 1, clipped to [0, count - 2]
    int i = 0;
    while (i < count && edges[i] <= x) {
        i++;
    }
    return MIN(MAX(i - 1, 0), count - 2);
}

static inline uint32_t ipTri(const uint32_t i) {
    return i * (i + 1) / 2;
}

#pragma endregion

#pragma region Model

static void ipModelPrepareBank(RKIntrapulseModel *model);

RKIntrapulseModel *RKIntrapulseModelInitFromFile(const char *filename) {
    FILE *fid = fopen(filename, "rb");
    if (fid == NULL) {
        RKLog("Error. Unable to open intrapulse model %s\n", filename);
        return NULL;
    }
    RKIntrapulseModel *model = (RKIntrapulseModel *)malloc(sizeof(RKIntrapulseModel));
    memset(model, 0, sizeof(RKIntrapulseModel));
    if (fread(&model->header, sizeof(RKIntrapulseFileHeader), 1, fid) != 1 || strncmp(model->header.magic, "RKIPMDL1", 8)
        || model->header.version != 1 || model->header.headerSize != RKIntrapulseFileHeaderSize) {
        RKLog("Error. %s is not an intrapulse model file.\n", filename);
        fclose(fid);
        free(model);
        return NULL;
    }
    RKIntrapulseFileHeader *h = &model->header;
    if (h->D != 2 * h->D1 || h->D == 0 || h->D1 > RKIntrapulseMaximumBank || h->ns == 0 || h->ns > RKIntrapulseMaximumWidthCount || h->nv < 2 || h->offset >= h->N || h->L > h->N) {
        RKLog("Error. Inconsistent intrapulse model %s (D = %u, D1 = %u, ns = %u, nv = %u).\n", filename, h->D, h->D1, h->ns, h->nv);
        fclose(fid);
        free(model);
        return NULL;
    }
    snprintf(model->filename, sizeof(model->filename), "%s", filename);
    model->T = ipTri(h->D);
    const size_t counts[] = {h->L, h->L, (size_t)h->N * h->D1, (size_t)h->N * h->D1, (size_t)h->D * h->D, (size_t)h->nv * h->ns * IP_NP * model->T};
    RKComplex **targets[] = {&model->templateH, &model->templateV, &model->GH, &model->GV, &model->Qn, &model->K};
    for (int k = 0; k < 6; k++) {
        if (posix_memalign((void **)targets[k], RKMemoryAlignSize, counts[k] * sizeof(RKComplex))) {
            RKLog("Error. Unable to allocate memory for the intrapulse model.\n");
            exit(EXIT_FAILURE);
        }
        if (fread(*targets[k], sizeof(RKComplex), counts[k], fid) != counts[k]) {
            RKLog("Error. Truncated intrapulse model %s\n", filename);
            fclose(fid);
            RKIntrapulseModelFree(model);
            return NULL;
        }
    }
    fclose(fid);
    ipModelPrepareBank(model);
    return model;
}

void RKIntrapulseModelFree(RKIntrapulseModel *model) {
    if (model == NULL) {
        return;
    }
    free(model->templateH);
    free(model->templateV);
    free(model->GH);
    free(model->GV);
    free(model->Qn);
    free(model->K);
    for (int p = 0; p < 2; p++) {
        free(model->bankRe[p]);
        free(model->bankIm[p]);
    }
    free(model);
}

void RKIntrapulseModelSummary(const RKIntrapulseModel *model) {
    const RKIntrapulseFileHeader *h = &model->header;
    RKLog("Intrapulse model '%s' (%s) for waveform '%s'   L = %u   N = %u   D = %u   v = %.2f ... %.2f m/s (%u)   widths %u   K = %s MB\n",
          RKLastPartOfPath(model->filename), h->kind, h->name[0] ? h->name : "*", h->L, h->N, h->D,
          h->v0, h->v0 + (h->nv - 1) * h->dv, h->nv, h->ns,
          RKFloatToCommaStyleString(1.0e-6 * h->nv * h->ns * IP_NP * model->T * sizeof(RKComplex)));
    RKLog(">Intrapulse model   qFull = %d   fitStep = %d   N0 = %.3f / %.3f   sign = %+.0f   H-V check = %s\n",
          h->qFull, h->fitStep, h->N0[0], h->N0[1], h->velocitySign, h->flags & RKIntrapulseModelFlagHVCheck ? "on" : "off");
    RKLog(">Intrapulse model   pooling %.2f deg (%.2f) x %.2f km (%.2f)   wide %.2f deg (%.2f) x %.2f km (%.2f)   fill %.2f deg x %.2f km\n",
          h->sigmaAz, h->maxAz, h->sigmaRange, h->maxRange, h->sigmaAzWide, h->maxAzWide, h->sigmaRangeWide, h->maxRangeWide,
          h->innerHalfAz, h->innerHalfRange);
}

#pragma endregion

#pragma region Parameters

void RKIntrapulseParametersOffline(RKIntrapulseParameters *p) {
    // Search settings of the offline processing (process_ppi3 / fit_fast3)
    memset(p, 0, sizeof(RKIntrapulseParameters));
    p->fitEvery = 1;
    p->coarseStep = 1.0f;
    p->coarseWidthMask = 0xFF;
    p->passes = 2;
    p->fineHalfWidth = 1.0f;
    p->spreadPulseExponent = NAN;
    p->targetSNR = -INFINITY;
    p->fillSNR = 10.0f;
    p->nearMax = 0.5f;
    p->nearInner = 0.9f;
    p->automatic = true;
    p->maxPredictedSD = 8.0f;
    p->noiseFromModel = true;
    p->lookaheadTimeout = 2.0f;
    p->innerWindow = 30.0f;
    p->innerMajority = true;
}

void RKIntrapulseParametersDefault(RKIntrapulseParameters *p) {
    // Real-time search: coarse 2 m/s at one width, one power update, fine +/- 2 m/s at all widths (about 190 likelihoods
    // per fit instead of 1,560). On the 5 Nov 2026 repeated-burst scan this gave the same interval decisions as the
    // offline search (robust SD of the intrapulse velocity 3.06 instead of 3.00 m/s with 1-degree rays).
    RKIntrapulseParametersOffline(p);
    p->coarseStep = 2.0f;
    p->coarseWidth = 2.0f;
    p->passes = 1;
    p->fineHalfWidth = 2.0f;
}

#pragma endregion

#pragma region Work Space

static pthread_key_t ipWorkKey;
static pthread_once_t ipWorkOnce = PTHREAD_ONCE_INIT;

static void ipWorkFreeArrays(IPWork *w) {
    free(w->Y); free(w->S); free(w->F); free(w->Rp); free(w->Rd); free(w->Qnp); free(w->x);
    free(w->vRr); free(w->vRi); free(w->vRd); free(w->vXr); free(w->vXi);
    free(w->gK); free(w->gR); free(w->gRi); free(w->gL); free(w->gWK); free(w->gRS);
}

static void ipWorkFree(void *in) {
    IPWork *w = (IPWork *)in;
    if (w == NULL) {
        return;
    }
    ipWorkFreeArrays(w);
    free(w->cand);
    free(w);
}

static void ipWorkKeyCreate(void) {
    pthread_key_create(&ipWorkKey, ipWorkFree);
}

static IPWork *ipWorkForThread(const int D, const int M, const int candidates) {
    pthread_once(&ipWorkOnce, ipWorkKeyCreate);
    IPWork *w = (IPWork *)pthread_getspecific(ipWorkKey);
    if (w == NULL) {
        w = (IPWork *)calloc(1, sizeof(IPWork));
        pthread_setspecific(ipWorkKey, w);
    }
    if (D > w->capD || M > w->capM) {
        const int d = MAX(D, w->capD), m = MAX(M, w->capM), c = MAX(d, m);
        const size_t dd = (size_t)d * d;
        ipWorkFreeArrays(w);
        w->Y = (ipcx *)malloc((size_t)m * d * sizeof(ipcx));
        w->S = (ipdx *)malloc(dd * sizeof(ipdx));
        w->F = (ipcx *)malloc((size_t)c * d * sizeof(ipcx));
        w->Rp = (ipcx *)malloc((size_t)ipTri(d) * sizeof(ipcx));
        w->Rd = (ipr *)malloc((size_t)d * sizeof(ipr));
        w->Qnp = (ipcx *)malloc((size_t)ipTri(d) * sizeof(ipcx));
        w->x = (ipcx *)malloc((size_t)d * sizeof(ipcx));
        if (posix_memalign((void **)&w->vRr, RKMemoryAlignSize, (size_t)ipTri(d) * sizeof(ipv)) ||
            posix_memalign((void **)&w->vRi, RKMemoryAlignSize, (size_t)ipTri(d) * sizeof(ipv)) ||
            posix_memalign((void **)&w->vRd, RKMemoryAlignSize, (size_t)d * sizeof(ipv)) ||
            posix_memalign((void **)&w->vXr, RKMemoryAlignSize, (size_t)d * sizeof(ipv)) ||
            posix_memalign((void **)&w->vXi, RKMemoryAlignSize, (size_t)d * sizeof(ipv))) {
            RKLog("Error. RKIntrapulse unable to allocate the batch work space.\n");
            exit(EXIT_FAILURE);
        }
        w->gK = (ipdx *)malloc(IP_NP * dd * sizeof(ipdx));
        w->gR = (ipdx *)malloc(dd * sizeof(ipdx));
        w->gRi = (ipdx *)malloc(dd * sizeof(ipdx));
        w->gL = (ipdx *)malloc(dd * sizeof(ipdx));
        w->gWK = (ipdx *)malloc(IP_NP * dd * sizeof(ipdx));
        w->gRS = (ipdx *)malloc(dd * sizeof(ipdx));
        w->capD = d;
        w->capM = m;
        w->capC = c;
        w->QnpModel = NULL;
    }
    if (candidates > w->capCand) {
        free(w->cand);
        w->cand = (int *)malloc((size_t)candidates * sizeof(int));
        w->capCand = candidates;
    }
    return w;
}

#pragma endregion

#pragma region Fit

// Log-likelihood -(log det R + tr(R^-1 S)) of candidate g (velocity x width) with parameters p, where
// R = Qn + sum_k p_k K_k and S = F F^H. Returns -INFINITY if R is not positive definite.
__attribute__((unused)) static double ipLogLikelihood(const RKIntrapulseModel *model, const int g, const double *p, const ipcx *F, const int cols,
                              const bool triangular, IPWork *w) {
    const int D = model->header.D;
    const uint32_t T = model->T;
    const RKComplex *K0 = model->K + (size_t)g * IP_NP * T;
    const RKComplex *K1 = K0 + T, *K2 = K0 + 2 * T, *K3 = K0 + 3 * T, *K4 = K0 + 4 * T;
    const ipr p0 = (ipr)p[0], p1 = (ipr)p[1], p2 = (ipr)p[2], p3 = (ipr)p[3], p4 = (ipr)p[4];
    ipcx *R = w->Rp;
    ipr *Rd = w->Rd;
    const ipcx *Q = w->Qnp;
    for (uint32_t t = 0; t < T; t++) {
        R[t].re = Q[t].re + p0 * K0[t].i + p1 * K1[t].i + p2 * K2[t].i + p3 * K3[t].i + p4 * K4[t].i;
        R[t].im = Q[t].im + p0 * K0[t].q + p1 * K1[t].q + p2 * K2[t].q + p3 * K3[t].q + p4 * K4[t].q;
    }
    // Cholesky R = L L^H in place (row-major packed lower triangle); Rd holds 1 / L_ii
    double logdet = 0.0;
    for (int i = 0; i < D; i++) {
        ipcx *Ri = R + ipTri(i);
        for (int j = 0; j < i; j++) {
            const ipcx *Rj = R + ipTri(j);
            ipr sr = Ri[j].re, si = Ri[j].im;
            for (int k = 0; k < j; k++) {
                // s -= L_ik conj(L_jk)
                sr -= Ri[k].re * Rj[k].re + Ri[k].im * Rj[k].im;
                si -= Ri[k].im * Rj[k].re - Ri[k].re * Rj[k].im;
            }
            Ri[j].re = sr * Rd[j];
            Ri[j].im = si * Rd[j];
        }
        ipr d = Ri[i].re;
        for (int k = 0; k < i; k++) {
            d -= Ri[k].re * Ri[k].re + Ri[k].im * Ri[k].im;
        }
        if (!(d > 0)) {
            return -INFINITY;
        }
        d = (ipr)sqrt((double)d);
        Ri[i].re = d;
        Ri[i].im = 0;
        Rd[i] = (ipr)1 / d;
        logdet += 2.0 * log((double)d);
    }
    // tr(R^-1 S) = || L^-1 F ||_F^2
    double tr = 0.0;
    ipcx *x = w->x;
    for (int c = 0; c < cols; c++) {
        const ipcx *f = F + (size_t)c * D;
        const int i0 = triangular ? c : 0;
        ipr acc = 0;
        for (int i = i0; i < D; i++) {
            const ipcx *Ri = R + ipTri(i);
            ipr sr = f[i].re, si = f[i].im;
            for (int k = i0; k < i; k++) {
                // s -= L_ik x_k
                sr -= Ri[k].re * x[k].re - Ri[k].im * x[k].im;
                si -= Ri[k].re * x[k].im + Ri[k].im * x[k].re;
            }
            x[i].re = sr * Rd[i];
            x[i].im = si * Rd[i];
            acc += x[i].re * x[i].re + x[i].im * x[i].im;
        }
        tr += acc;
    }
    return -(logdet + tr);
}

// Cholesky of a full Hermitian matrix (double, lower triangle, in place). Returns false if not positive definite.
static bool ipCholeskyFull(ipdx *A, const int D) {
    for (int j = 0; j < D; j++) {
        double d = A[j * D + j].re;
        for (int k = 0; k < j; k++) {
            d -= A[j * D + k].re * A[j * D + k].re + A[j * D + k].im * A[j * D + k].im;
        }
        if (!(d > 0)) {
            return false;
        }
        d = sqrt(d);
        A[j * D + j].re = d;
        A[j * D + j].im = 0.0;
        for (int i = j + 1; i < D; i++) {
            double sr = A[i * D + j].re, si = A[i * D + j].im;
            for (int k = 0; k < j; k++) {
                const ipdx a = A[i * D + k], b = A[j * D + k];
                sr -= a.re * b.re + a.im * b.im;
                si -= a.im * b.re - a.re * b.im;
            }
            A[i * D + j].re = sr / d;
            A[i * D + j].im = si / d;
        }
    }
    return true;
}

// Inverse of a Hermitian positive-definite matrix through its Cholesky factor (double)
static bool ipInverse(const ipdx *A, ipdx *Ai, ipdx *L, const int D) {
    memcpy(L, A, (size_t)D * D * sizeof(ipdx));
    if (!ipCholeskyFull(L, D)) {
        return false;
    }
    ipdx col[D];
    for (int c = 0; c < D; c++) {
        // L y = e_c, then L^H x = y
        for (int i = 0; i < D; i++) {
            double sr = i == c ? 1.0 : 0.0, si = 0.0;
            for (int k = 0; k < i; k++) {
                const ipdx a = L[i * D + k];
                sr -= a.re * col[k].re - a.im * col[k].im;
                si -= a.re * col[k].im + a.im * col[k].re;
            }
            col[i].re = sr / L[i * D + i].re;
            col[i].im = si / L[i * D + i].re;
        }
        for (int i = D - 1; i >= 0; i--) {
            double sr = col[i].re, si = col[i].im;
            for (int k = i + 1; k < D; k++) {
                const ipdx a = L[k * D + i];                                // conj(a) x
                sr -= a.re * col[k].re + a.im * col[k].im;
                si -= a.re * col[k].im - a.im * col[k].re;
            }
            col[i].re = sr / L[i * D + i].re;
            col[i].im = si / L[i * D + i].re;
        }
        for (int i = 0; i < D; i++) {
            Ai[i * D + c] = col[i];
        }
    }
    return true;
}

// C = A B for D x D complex matrices (double)
static void ipMultiply(const ipdx *A, const ipdx *B, ipdx *C, const int D) {
    for (int a = 0; a < D; a++) {
        ipdx *c = C + a * D;
        for (int b = 0; b < D; b++) {
            c[b].re = 0.0;
            c[b].im = 0.0;
        }
        for (int k = 0; k < D; k++) {
            const ipdx x = A[a * D + k];
            const ipdx *y = B + k * D;
            for (int b = 0; b < D; b++) {
                c[b].re += x.re * y[b].re - x.im * y[b].im;
                c[b].im += x.re * y[b].im + x.im * y[b].re;
            }
        }
    }
}

// Re tr(A B) for D x D complex matrices
static double ipTraceProduct(const ipdx *A, const ipdx *B, const int D) {
    double s = 0.0;
    for (int a = 0; a < D; a++) {
        for (int c = 0; c < D; c++) {
            s += A[a * D + c].re * B[c * D + a].re - A[a * D + c].im * B[c * D + a].im;
        }
    }
    return s;
}

// One generalized least-squares update of the five parameters at candidate g (fastfit.gls, one iteration)
static void ipGLS(const RKIntrapulseModel *model, const int g, double *p, const ipdx *S, IPWork *w) {
    const int D = model->header.D;
    const uint32_t T = model->T;
    const size_t DD = (size_t)D * D;
    const RKComplex *Kp = model->K + (size_t)g * IP_NP * T;
    const RKComplex *Qn = model->Qn;
    ipdx *K = w->gK, *R = w->gR, *Ri = w->gRi, *WK = w->gWK, *RS = w->gRS, *L = w->gL;
    for (int k = 0; k < IP_NP; k++) {
        ipdx *Kk = K + k * DD;
        const RKComplex *src = Kp + k * T;
        for (int i = 0; i < D; i++) {
            for (int j = 0; j <= i; j++) {
                const RKComplex v = src[ipTri(i) + j];
                Kk[i * D + j].re = v.i;
                Kk[i * D + j].im = v.q;
                Kk[j * D + i].re = v.i;
                Kk[j * D + i].im = -v.q;
            }
        }
    }
    for (size_t i = 0; i < DD; i++) {
        double sr = Qn[i].i, si = Qn[i].q;
        for (int k = 0; k < IP_NP; k++) {
            sr += p[k] * K[k * DD + i].re;
            si += p[k] * K[k * DD + i].im;
        }
        R[i].re = sr;
        R[i].im = si;
    }
    if (!ipInverse(R, Ri, L, D)) {
        return;
    }
    for (int k = 0; k < IP_NP; k++) {
        ipMultiply(Ri, K + k * DD, WK + k * DD, D);
    }
    for (size_t i = 0; i < DD; i++) {
        L[i].re = S[i].re - Qn[i].i;
        L[i].im = S[i].im - Qn[i].q;
    }
    ipMultiply(Ri, L, RS, D);
    double A[IP_NP][IP_NP], b[IP_NP], trA = 0.0;
    for (int k = 0; k < IP_NP; k++) {
        for (int l = k; l < IP_NP; l++) {
            A[k][l] = ipTraceProduct(WK + k * DD, WK + l * DD, D);
            A[l][k] = A[k][l];
        }
        b[k] = ipTraceProduct(WK + k * DD, RS, D);
        trA += A[k][k];
    }
    for (int k = 0; k < IP_NP; k++) {
        A[k][k] += 1.0e-12 * trA;
    }
    // Solve A x = b (Gaussian elimination with partial pivoting)
    for (int c = 0; c < IP_NP; c++) {
        int piv = c;
        for (int r = c + 1; r < IP_NP; r++) {
            if (fabs(A[r][c]) > fabs(A[piv][c])) {
                piv = r;
            }
        }
        if (fabs(A[piv][c]) < 1.0e-300) {
            return;
        }
        if (piv != c) {
            for (int k = 0; k < IP_NP; k++) {
                const double t = A[c][k];
                A[c][k] = A[piv][k];
                A[piv][k] = t;
            }
            const double t = b[c];
            b[c] = b[piv];
            b[piv] = t;
        }
        for (int r = c + 1; r < IP_NP; r++) {
            const double f = A[r][c] / A[c][c];
            for (int k = c; k < IP_NP; k++) {
                A[r][k] -= f * A[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    double x[IP_NP];
    for (int r = IP_NP - 1; r >= 0; r--) {
        double s = b[r];
        for (int k = r + 1; k < IP_NP; k++) {
            s -= A[r][k] * x[k];
        }
        x[r] = s / A[r][r];
    }
    for (int k = 0; k < IP_NP; k++) {
        if (!isfinite(x[k])) {
            return;
        }
    }
    p[0] = MAX(x[0], 1.0e-6);
    p[1] = MAX(x[1], 1.0e-6);
    p[2] = x[2];
    p[3] = x[3];
    p[4] = MAX(x[4], 0.0);
    const double cm = hypot(p[2], p[3]), lim = 0.999 * sqrt(p[0] * p[1]);
    if (cm > lim) {
        p[2] *= lim / cm;
        p[3] *= lim / cm;
    }
}

// Log-likelihoods of up to IPB candidates at once (same parameters p and same S): lane b holds candidate g[b].
// Every lane runs exactly the operations of ipLogLikelihood, so the values are the same as the scalar version.
static void ipLogLikelihoodBatch(const RKIntrapulseModel *model, const int *g, const int count, const double *p, const ipcx *F,
                                 const int cols, const bool triangular, IPWork *w, double *out) {
    const int D = model->header.D;
    const uint32_t T = model->T;
    const ipr p0 = (ipr)p[0], p1 = (ipr)p[1], p2 = (ipr)p[2], p3 = (ipr)p[3], p4 = (ipr)p[4];
    ipv *Rr = w->vRr, *Ri = w->vRi, *Rd = w->vRd, *xr = w->vXr, *xi = w->vXi;
    const ipcx *Q = w->Qnp;
    // R = Qn + sum_k p_k K_k for each lane (unused lanes repeat the last candidate)
    for (int b = 0; b < IPB; b++) {
        const RKComplex *K0 = model->K + (size_t)g[MIN(b, count - 1)] * IP_NP * T;
        const RKComplex *K1 = K0 + T, *K2 = K0 + 2 * T, *K3 = K0 + 3 * T, *K4 = K0 + 4 * T;
        for (uint32_t t = 0; t < T; t++) {
            Rr[t][b] = Q[t].re + p0 * K0[t].i + p1 * K1[t].i + p2 * K2[t].i + p3 * K3[t].i + p4 * K4[t].i;
            Ri[t][b] = Q[t].im + p0 * K0[t].q + p1 * K1[t].q + p2 * K2[t].q + p3 * K3[t].q + p4 * K4[t].q;
        }
    }
    // Cholesky in place, all lanes together
    double logdet[IPB], prod[IPB];
    bool bad[IPB];
    for (int b = 0; b < IPB; b++) {
        logdet[b] = 0.0;
        prod[b] = 1.0;
        bad[b] = false;
    }
    for (int i = 0; i < D; i++) {
        const uint32_t ti = ipTri(i);
        for (int j = 0; j < i; j++) {
            const uint32_t tj = ipTri(j);
            ipv sr = Rr[ti + j], si = Ri[ti + j];
            for (int k = 0; k < j; k++) {
                sr -= Rr[ti + k] * Rr[tj + k] + Ri[ti + k] * Ri[tj + k];
                si -= Ri[ti + k] * Rr[tj + k] - Rr[ti + k] * Ri[tj + k];
            }
            Rr[ti + j] = sr * Rd[j];
            Ri[ti + j] = si * Rd[j];
        }
        ipv d = Rr[ti + i];
        for (int k = 0; k < i; k++) {
            d -= Rr[ti + k] * Rr[ti + k] + Ri[ti + k] * Ri[ti + k];
        }
        ipv sq, inv;
        for (int b = 0; b < IPB; b++) {
            ipr v = d[b];
            if (!(v > 0)) {
                bad[b] = true;
                v = 1;
            }
            const ipr r = (ipr)sqrt((double)v);
            sq[b] = r;
            inv[b] = (ipr)1 / r;
            prod[b] *= (double)r;
        }
        Rr[ti + i] = sq;
        Ri[ti + i] = sq - sq;
        Rd[i] = inv;
        if ((i & 15) == 15 || i == D - 1) {
            for (int b = 0; b < IPB; b++) {
                logdet[b] += 2.0 * log(prod[b]);
                prod[b] = 1.0;
            }
        }
    }
    // tr(R^-1 S) = || L^-1 F ||_F^2
    double tr[IPB];
    for (int b = 0; b < IPB; b++) {
        tr[b] = 0.0;
    }
    for (int c = 0; c < cols; c++) {
        const ipcx *f = F + (size_t)c * D;
        const int i0 = triangular ? c : 0;
        ipv acc = Rd[0] - Rd[0];
        for (int i = i0; i < D; i++) {
            const uint32_t ti = ipTri(i);
            ipv sr = acc - acc + f[i].re, si = acc - acc + f[i].im;
            for (int k = i0; k < i; k++) {
                sr -= Rr[ti + k] * xr[k] - Ri[ti + k] * xi[k];
                si -= Rr[ti + k] * xi[k] + Ri[ti + k] * xr[k];
            }
            xr[i] = sr * Rd[i];
            xi[i] = si * Rd[i];
            acc += xr[i] * xr[i] + xi[i] * xi[i];
        }
        for (int b = 0; b < IPB; b++) {
            tr[b] += acc[b];
        }
    }
    for (int b = 0; b < count; b++) {
        out[b] = bad[b] ? -INFINITY : -(logdet[b] + tr[b]);
    }
}

static int ipArgmax(const RKIntrapulseModel *model, const int *cand, const int count, const double *p, const ipcx *F,
                    const int cols, const bool triangular, IPWork *w) {
    int g = -1;
    double lmax = -INFINITY, l[IPB];
    for (int c = 0; c < count; c += IPB) {
        const int n = MIN(IPB, count - c);
        ipLogLikelihoodBatch(model, cand + c, n, p, F, cols, triangular, w, l);
        for (int b = 0; b < n; b++) {
            if (l[b] > lmax) {
                lmax = l[b];
                g = cand[c + b];
            }
        }
    }
    return g;
}

// Profile maximum-likelihood intrapulse velocity (model sign) of one gate (fastfit.fit_fast3, free estimate)
static bool ipFit(const RKIntrapulseModel *model, const RKIntrapulseParameters *params, const ipdx *S, const ipcx *F,
                  const int cols, const bool triangular, double *p, IPWork *w, float *vfree, float *sfree) {
    const RKIntrapulseFileHeader *h = &model->header;
    const int nv = (int)h->nv, ns = (int)h->ns;
    const int step = MAX((int)lrintf(params->coarseStep / h->dv), 1);
    const int fine = MAX((int)lrintf(params->fineHalfWidth / h->dv), 0);
    uint32_t mask = params->coarseWidthMask & ((1u << ns) - 1);
    if (params->coarseWidth > 0.0f) {
        int best = 0;
        for (int is = 1; is < ns; is++) {
            if (fabsf(h->sgrid[is] - params->coarseWidth) < fabsf(h->sgrid[best] - params->coarseWidth)) {
                best = is;
            }
        }
        mask = 1u << best;
    }
    if (mask == 0) {
        mask = (1u << ns) - 1;
    }
    int count = 0;
    for (int iv = 0; iv < nv; iv += step) {
        for (int is = 0; is < ns; is++) {
            if (mask & (1u << is)) {
                w->cand[count++] = iv * ns + is;
            }
        }
    }
    int g;
    for (uint32_t it = 0; it < params->passes; it++) {
        g = ipArgmax(model, w->cand, count, p, F, cols, triangular, w);
        if (g < 0) {
            return false;
        }
        ipGLS(model, g, p, S, w);
    }
    g = ipArgmax(model, w->cand, count, p, F, cols, triangular, w);
    if (g < 0) {
        return false;
    }
    const int iv0 = g / ns;
    count = 0;
    for (int iv = MAX(iv0 - fine, 0); iv <= MIN(iv0 + fine, nv - 1); iv++) {
        for (int is = 0; is < ns; is++) {
            w->cand[count++] = iv * ns + is;
        }
    }
    g = ipArgmax(model, w->cand, count, p, F, cols, triangular, w);
    if (g < 0) {
        return false;
    }
    *vfree = h->v0 + h->dv * (float)(g / ns);
    *sfree = h->sgrid[g % ns];
    return true;
}

#pragma endregion

#pragma region Ray Records

static void ipRayReset(RKIntrapulseRay *rec, const uint64_t seq, const uint32_t rayIndex) {
    rec->seq = seq;
    rec->state = IP_RAY_CLAIMED;
    rec->rayIndex = rayIndex;
    rec->ray = NULL;
    rec->active = false;
    rec->model = -1;
    rec->nGates = 0;
    rec->nj = 0;
    rec->nsrc = 0;
    rec->qcBad = false;
    rec->fitCount = 0;
    rec->sourceCount = 0;
    rec->fitSeconds = 0.0;
}

// Record of the ray at buffer index io (claimed if needed). NULL if the ray is behind the finisher.
static RKIntrapulseRay *ipClaim(RKIntrapulseEngine *ctx, const uint32_t io) {
    const uint32_t depth = ctx->engine->radarDescription->rayBufferDepth;
    pthread_mutex_lock(&ctx->mutex);
    uint32_t lag = RKModuloLag(io, ctx->finIdx, depth);
    if (lag > depth / 2) {
        pthread_mutex_unlock(&ctx->mutex);
        return NULL;
    }
    uint64_t seq = ctx->finSeq + lag;
    while (seq >= ctx->finSeq + RKIntrapulseRingDepth - RKIntrapulseKeepBehind && ctx->wantActive && !ctx->detaching) {
        pthread_mutex_unlock(&ctx->mutex);
        usleep(1000);
        pthread_mutex_lock(&ctx->mutex);
        lag = RKModuloLag(io, ctx->finIdx, depth);
        seq = ctx->finSeq + lag;
    }
    RKIntrapulseRay *rec = &ctx->rays[seq % RKIntrapulseRingDepth];
    if (rec->seq != seq || rec->state == IP_RAY_EMPTY || rec->state == IP_RAY_FINAL) {
        ipRayReset(rec, seq, io);
    }
    pthread_mutex_unlock(&ctx->mutex);
    return rec;
}

static void ipRayReserve(RKIntrapulseRay *rec, const int nj, const int nGates) {
    if (nj > rec->capJ) {
        int c = rec->capJ;
        rec->vppJ = ipGrow(rec->vppJ, &c, nj, sizeof(float)); c = rec->capJ;
        rec->fnearJ = ipGrow(rec->fnearJ, &c, nj, sizeof(float)); c = rec->capJ;
        rec->vipJ = ipGrow(rec->vipJ, &c, nj, sizeof(float)); c = rec->capJ;
        rec->refJ = ipGrow(rec->refJ, &c, nj, sizeof(float)); c = rec->capJ;
        rec->fitJ = ipGrow(rec->fitJ, &c, nj, sizeof(uint8_t)); c = rec->capJ;
        rec->decJ = ipGrow(rec->decJ, &c, nj, sizeof(uint8_t));
        int s = rec->capS;
        rec->srcJ = ipGrow(rec->srcJ, &s, nj, sizeof(int)); s = rec->capS;
        rec->srcL = ipGrow(rec->srcL, &s, nj, IP_K * sizeof(float)); s = rec->capS;
        rec->srcV = ipGrow(rec->srcV, &s, nj, sizeof(float)); s = rec->capS;
        rec->srcW = ipGrow(rec->srcW, &s, nj, sizeof(float));
        rec->capJ = c;
        rec->capS = s;
    }
    if (nGates > rec->capG) {
        int c = rec->capG;
        rec->snr = ipGrow(rec->snr, &c, nGates, sizeof(float)); c = rec->capG;
        rec->inner = ipGrow(rec->inner, &c, nGates, sizeof(uint8_t)); c = rec->capG;
        rec->vOuter = ipGrow(rec->vOuter, &c, nGates, sizeof(float)); c = rec->capG;
        rec->vFinal = ipGrow(rec->vFinal, &c, nGates, sizeof(float)); c = rec->capG;
        rec->vPP = ipGrow(rec->vPP, &c, nGates, sizeof(float));
        rec->capG = c;
    }
}

static void ipRayFree(RKIntrapulseRay *rec) {
    free(rec->vppJ); free(rec->fnearJ); free(rec->vipJ); free(rec->refJ); free(rec->fitJ); free(rec->decJ);
    free(rec->srcJ); free(rec->srcL); free(rec->srcV); free(rec->srcW);
    free(rec->snr); free(rec->inner); free(rec->vOuter); free(rec->vFinal); free(rec->vPP);
}

static int ipModelForConfig(RKIntrapulseEngine *ctx, const RKConfig *config) {
    const char *name = config->waveformName;
    if ((name == NULL || name[0] == '\0') && config->waveform) {
        name = config->waveform->name;
    }
    for (int k = 0; k < ctx->modelCount; k++) {
        const char *m = ctx->models[k]->header.name;
        if (!strcmp(ctx->models[k]->header.kind, "auto")) {
            continue;                                                       // set up from the measured pulse: found by ipAutoModel
        }
        if (m[0] == '\0' || (name && !strcmp(m, name))) {
            return k;
        }
    }
    return -1;
}

#pragma endregion

#pragma region Automatic Model

//
//  The module configures itself for every waveform it meets. Nothing is loaded from a file.
//
//    1. Measure. The first samples of every raw pulse hold the transmitted pulse (coupled into the receiver). They are
//       averaged over IP_AUTO_PULSES pulses, for H and V. The far end of the record gives the raw noise.
//    2. Receive bank. Candidate vectors are pieces of the measured pulse: a time segment, optionally limited to a
//       frequency band. Starting from the full matched filter, the piece that lowers the predicted error of the
//       intrapulse velocity the most is added, until the gain per added piece is small. The prediction is the
//       Cramer-Rao bound of the velocity for uniform weather (all other parameters unknown) at two design SNRs.
//       Pieces of the pulse respond only to echo that matches them in time and frequency, which keeps the truncated
//       echoes of strong near-range targets out of the fit.
//    3. Covariance dictionary. The covariance of the bank outputs for every velocity and spectrum width of the grid
//       follows from the correlation functions of the measured pulse.
//    4. Decision. A waveform whose predicted error is too large to resolve the Nyquist interval (any ordinary pulse)
//       is left alone: its rays are published unchanged.
//
//  Reference implementation (Python): prep_model2.py (dictionary), greedy.py / autobank.py (bank), 24 Nov 2026.
//

#define IP_AUTO_MEASURING       0
#define IP_AUTO_BUILDING        1
#define IP_AUTO_READY           2
#define IP_AUTO_REJECTED        3

#define IP_OFF                  10                                          // Window samples before the gate
#define IP_POOL_KEEP            300                                         // Candidates kept after the single ranking
#define IP_PICK_MAX             16                                          // Most pieces added to the matched filter
#define IP_PICK_MIN             4                                           // Pieces added before the stopping rules apply
#define IP_PICK_GAIN            0.025                                       // Stop when a piece improves the bound by less
#define IP_PICK_RESIDUAL        0.2                                         // Least new energy of a piece (of 1)
#define IP_DESIGN_COUNT         2
#define IP_DESIGN_WIDTH         2.0                                         // Spectrum width of the design (m/s)
#define IP_DESIGN_RHO           0.99                                        // Copolar correlation of the design
#define IP_DESIGN_PULSES        64.0                                        // Pulses of the quoted standard deviations
#define IP_TAYLOR               18                                          // Terms of the velocity expansion of the dictionary
#define IP_NPAR                 6                                           // v, width, PH, PV, Re c, Im c

static const double ipDesignSNR[IP_DESIGN_COUNT] = {10.0, 20.0};

static inline ipdx ipcMul(const ipdx a, const ipdx b) {
    return (ipdx){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

// conj(a) x b
static inline ipdx ipcMulConj(const ipdx a, const ipdx b) {
    return (ipdx){a.re * b.re + a.im * b.im, a.re * b.im - a.im * b.re};
}

// In-place radix-2 FFT (n a power of two). sign = -1: forward, +1: inverse without the 1 / n factor.
static void ipFFT(ipdx *x, const int n, const int sign) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            const ipdx t = x[i];
            x[i] = x[j];
            x[j] = t;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = sign * 2.0 * M_PI / len;
        const ipdx wl = {cos(ang), sin(ang)};
        for (int i = 0; i < n; i += len) {
            ipdx w = {1.0, 0.0};
            for (int k = 0; k < len / 2; k++) {
                const ipdx u = x[i + k], v = ipcMul(x[i + k + len / 2], w);
                x[i + k] = (ipdx){u.re + v.re, u.im + v.im};
                x[i + k + len / 2] = (ipdx){u.re - v.re, u.im - v.im};
                w = ipcMul(w, wl);
            }
        }
    }
}

// a^H b over n samples
static inline ipdx ipDot(const ipdx *a, const ipdx *b, const int n) {
    double sr = 0.0, si = 0.0;
    for (int i = 0; i < n; i++) {
        sr += a[i].re * b[i].re + a[i].im * b[i].im;
        si += a[i].re * b[i].im - a[i].im * b[i].re;
    }
    return (ipdx){sr, si};
}

// [F^-1]_00 of a real symmetric positive definite matrix (n <= IP_NPAR); NAN if it is not
static double ipInverse00(const double *F, const int n) {
    double A[IP_NPAR][IP_NPAR + 1];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A[i][j] = F[i * n + j];
        }
        A[i][n] = i == 0 ? 1.0 : 0.0;
    }
    for (int c = 0; c < n; c++) {
        int piv = c;
        for (int r = c + 1; r < n; r++) {
            if (fabs(A[r][c]) > fabs(A[piv][c])) {
                piv = r;
            }
        }
        if (!(fabs(A[piv][c]) > 0.0)) {
            return NAN;
        }
        if (piv != c) {
            for (int j = 0; j <= n; j++) {
                const double t = A[c][j];
                A[c][j] = A[piv][j];
                A[piv][j] = t;
            }
        }
        for (int r = 0; r < n; r++) {
            if (r == c) {
                continue;
            }
            const double f = A[r][c] / A[c][c];
            for (int j = c; j <= n; j++) {
                A[r][j] -= f * A[c][j];
            }
        }
    }
    return A[0][n] / A[0][0];
}

//
// Design: the base matrices of the raw covariance model, projected on a set of vectors.
// T[b][w] (m x m): a^H (c_b o w) b for the blocks b = HH, VV, HV, VH and the lag weights w = r, x r, x^2 r, where
// r is the Gaussian spectrum-width factor of the design and x the lag in seconds. G[p] (m x m): Gram matrices.
//
typedef struct ip_design {
    int                              m;                                     // Vectors per channel
    ipdx                             *T[4][3];                              //
    ipdx                             *G[2];                                 //
    double                           gain[2];                               // Matched-filter gain of H and V
    double                           kappa;                                 // 4 pi / wavelength
    // Work space of the bound (largest D)
    int                              capD;
    ipdx                             *R, *Ri, *L, *dR, *X;
} IPDesign;

static void ipDesignFree(IPDesign *d) {
    for (int b = 0; b < 4; b++) {
        for (int w = 0; w < 3; w++) {
            free(d->T[b][w]);
        }
    }
    free(d->G[0]); free(d->G[1]);
    free(d->R); free(d->Ri); free(d->L); free(d->dR); free(d->X);
}

// 0.5 log of the bound of the velocity variance (one pulse), averaged over the design SNRs, for the vectors idx[0..k)
// of both channels. rho: copolar correlation. sd: optional, standard deviation at each design SNR (IP_DESIGN_PULSES pulses).
static double ipDesignBound(IPDesign *d, const int *idx, const int k, const double rho, double *sd) {
    const int D = 2 * k, m = d->m;
    const size_t DD = (size_t)D * D;
    if (D > d->capD) {
        d->capD = D;
        d->R = realloc(d->R, DD * sizeof(ipdx));
        d->Ri = realloc(d->Ri, DD * sizeof(ipdx));
        d->L = realloc(d->L, DD * sizeof(ipdx));
        d->dR = realloc(d->dR, IP_NPAR * DD * sizeof(ipdx));
        d->X = realloc(d->X, IP_NPAR * DD * sizeof(ipdx));
    }
    double total = 0.0;
    for (int s = 0; s < IP_DESIGN_COUNT; s++) {
        const double snr = pow(10.0, 0.1 * ipDesignSNR[s]);
        const double PH = snr / d->gain[0], PV = snr / d->gain[1], c = rho * sqrt(PH * PV);
        memset(d->dR, 0, IP_NPAR * DD * sizeof(ipdx));
        for (int a = 0; a < k; a++) {
            for (int b = 0; b < k; b++) {
                const size_t e = (size_t)idx[a] * m + idx[b];
                const size_t hh = (size_t)a * D + b, vv = (size_t)(a + k) * D + (b + k), hv = (size_t)a * D + (b + k), vh = (size_t)(a + k) * D + b;
                const ipdx t0[4] = {d->T[0][0][e], d->T[1][0][e], d->T[2][0][e], d->T[3][0][e]};
                const ipdx t1[4] = {d->T[0][1][e], d->T[1][1][e], d->T[2][1][e], d->T[3][1][e]};
                const ipdx t2[4] = {d->T[0][2][e], d->T[1][2][e], d->T[2][2][e], d->T[3][2][e]};
                // Covariance: signal + unit white noise
                d->R[hh] = (ipdx){PH * t0[0].re + d->G[0][e].re, PH * t0[0].im + d->G[0][e].im};
                d->R[vv] = (ipdx){PV * t0[1].re + d->G[1][e].re, PV * t0[1].im + d->G[1][e].im};
                d->R[hv] = (ipdx){c * t0[2].re, c * t0[2].im};
                d->R[vh] = (ipdx){c * t0[3].re, c * t0[3].im};
                // Velocity: -j kappa x
                const double kv = d->kappa;
                ipdx *dv = d->dR;
                dv[hh] = (ipdx){kv * PH * t1[0].im, -kv * PH * t1[0].re};
                dv[vv] = (ipdx){kv * PV * t1[1].im, -kv * PV * t1[1].re};
                dv[hv] = (ipdx){kv * c * t1[2].im, -kv * c * t1[2].re};
                dv[vh] = (ipdx){kv * c * t1[3].im, -kv * c * t1[3].re};
                // Spectrum width: -kappa^2 sigma x^2
                const double ks = -d->kappa * d->kappa * IP_DESIGN_WIDTH;
                ipdx *ds = d->dR + DD;
                ds[hh] = (ipdx){ks * PH * t2[0].re, ks * PH * t2[0].im};
                ds[vv] = (ipdx){ks * PV * t2[1].re, ks * PV * t2[1].im};
                ds[hv] = (ipdx){ks * c * t2[2].re, ks * c * t2[2].im};
                ds[vh] = (ipdx){ks * c * t2[3].re, ks * c * t2[3].im};
                // Powers and the complex copolar term
                d->dR[2 * DD + hh] = t0[0];
                d->dR[3 * DD + vv] = t0[1];
                d->dR[4 * DD + hv] = t0[2];
                d->dR[4 * DD + vh] = t0[3];
                d->dR[5 * DD + hv] = (ipdx){-t0[2].im, t0[2].re};
                d->dR[5 * DD + vh] = (ipdx){t0[3].im, -t0[3].re};
            }
        }
        if (!ipInverse(d->R, d->Ri, d->L, D)) {
            return INFINITY;
        }
        for (int i = 0; i < IP_NPAR; i++) {
            ipMultiply(d->Ri, d->dR + i * DD, d->X + i * DD, D);
        }
        double F[IP_NPAR * IP_NPAR];
        for (int i = 0; i < IP_NPAR; i++) {
            for (int j = 0; j <= i; j++) {
                F[i * IP_NPAR + j] = F[j * IP_NPAR + i] = ipTraceProduct(d->X + i * DD, d->X + j * DD, D);
            }
        }
        const double v = ipInverse00(F, IP_NPAR);
        if (!isfinite(v) || !(v > 0.0)) {
            return INFINITY;
        }
        if (sd) {
            sd[s] = sqrt(v / IP_DESIGN_PULSES);
        }
        total += 0.5 * log(v);
    }
    return total / IP_DESIGN_COUNT;
}

static void ipModelPrepareBank(RKIntrapulseModel *model) {
    // Vector layout of the receive bank for the projections (8 coordinates per vector, zero padded)
    const RKIntrapulseFileHeader *h = &model->header;
    model->bankVectors = (h->D1 + 7) / 8;
    const size_t width = 8 * model->bankVectors;
    for (int p = 0; p < 2; p++) {
        const RKComplex *G = p == 0 ? model->GH : model->GV;
        if (posix_memalign((void **)&model->bankRe[p], RKMemoryAlignSize, h->N * width * sizeof(float)) ||
            posix_memalign((void **)&model->bankIm[p], RKMemoryAlignSize, h->N * width * sizeof(float))) {
            RKLog("Error. Unable to allocate memory for the intrapulse model.\n");
            exit(EXIT_FAILURE);
        }
        memset(model->bankRe[p], 0, h->N * width * sizeof(float));
        memset(model->bankIm[p], 0, h->N * width * sizeof(float));
        for (uint32_t n = 0; n < h->N; n++) {
            for (uint32_t d = 0; d < h->D1; d++) {
                model->bankRe[p][n * width + d] = G[n * h->D1 + d].i;
                model->bankIm[p][n * width + d] = G[n * h->D1 + d].q;
            }
        }
    }
}

// The model of one waveform from its measured pulse. Returns NULL when the waveform carries no usable intrapulse
// velocity information (report[0..1]: predicted standard deviation at the design SNRs, report[2]: pieces picked).
static RKIntrapulseModel *ipAutoBuildModel(const IPAuto *au, const float maxSD, double *report) {
    const int L = au->L, OFF = IP_OFF, N = L + 2 * OFF, NL = 2 * N - 1;
    const double fs = au->fs, kappa = 4.0 * M_PI / au->wavelength;
    report[0] = report[1] = NAN;
    report[2] = 0.0;

    // Measured pulse of H and V
    ipdx *t[2], *S[2], *hv[2];
    const int L4 = 4 * L;
    ipdx *e4 = (ipdx *)malloc((size_t)L4 * sizeof(ipdx));
    for (int i = 0; i < L4; i++) {
        e4[i] = (ipdx){cos(2.0 * M_PI * i / L4), sin(2.0 * M_PI * i / L4)};
    }
    double peak = 0.0, tnorm[2];
    for (int p = 0; p < 2; p++) {
        t[p] = (ipdx *)malloc((size_t)L * sizeof(ipdx));
        S[p] = (ipdx *)malloc((size_t)L4 * sizeof(ipdx));
        hv[p] = (ipdx *)calloc((size_t)N, sizeof(ipdx));
        double e = 0.0;
        for (int n = 0; n < L; n++) {
            t[p][n] = (ipdx){au->acc[p][2 * n] / au->pulses, au->acc[p][2 * n + 1] / au->pulses};
            e += t[p][n].re * t[p][n].re + t[p][n].im * t[p][n].im;
        }
        tnorm[p] = sqrt(e);
        if (!(tnorm[p] > 0.0)) {
            tnorm[p] = 1.0;
        }
        for (int n = 0; n < L; n++) {
            hv[p][OFF + n] = (ipdx){t[p][n].re / tnorm[p], t[p][n].im / tnorm[p]};
        }
        // Band-limited interpolation by 4 (the correlation functions need sub-sample delays)
        ipdx *X = (ipdx *)malloc((size_t)L * sizeof(ipdx));
        for (int k = 0; k < L; k++) {
            double sr = 0.0, si = 0.0;
            for (int n = 0; n < L; n++) {
                const ipdx w = e4[(int)(((int64_t)4 * k * n) % L4)];        // exp(+j 2 pi k n / L)
                sr += t[p][n].re * w.re + t[p][n].im * w.im;
                si += t[p][n].im * w.re - t[p][n].re * w.im;
            }
            X[k] = (ipdx){sr, si};
        }
        const int half = L / 2;
        for (int m = 0; m < L4; m++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < L; k++) {
                const int f = k < half ? k : k - L;
                const ipdx w = e4[(int)((((int64_t)f * m) % L4 + L4) % L4)];
                sr += X[k].re * w.re - X[k].im * w.im;
                si += X[k].re * w.im + X[k].im * w.re;
            }
            S[p][m] = (ipdx){sr / L, si / L};
            peak = MAX(peak, hypot(S[p][m].re, S[p][m].im));
        }
        free(X);
    }
    free(e4);
    if (!(peak > 0.0)) {
        peak = 1.0;
    }
    for (int p = 0; p < 2; p++) {
        for (int m = 0; m < L4; m++) {
            S[p][m].re /= peak;
            S[p][m].im /= peak;
        }
    }

    // Correlation functions of the pulse at the raw sample spacing: c_pq(l) = 1/4 sum_n s_p(n + 4 l) conj(s_q(n))
    // Blocks: 0 HH, 1 VV, 2 HV, 3 VH. Index l + N - 1.
    ipdx *c[4];
    static const int blockP[4] = {0, 1, 0, 1}, blockQ[4] = {0, 1, 1, 0};
    for (int b = 0; b < 4; b++) {
        c[b] = (ipdx *)calloc((size_t)NL, sizeof(ipdx));
        const ipdx *sp = S[blockP[b]], *sq = S[blockQ[b]];
        for (int l = -(L - 1); l <= L - 1; l++) {
            const int n0 = MAX(0, -4 * l), n1 = MIN(L4, L4 - 4 * l);
            double sr = 0.0, si = 0.0;
            for (int n = n0; n < n1; n++) {
                const ipdx a = sp[n + 4 * l], q = sq[n];
                sr += a.re * q.re + a.im * q.im;
                si += a.im * q.re - a.re * q.im;
            }
            c[b][l + N - 1] = (ipdx){0.25 * sr, 0.25 * si};
        }
    }

    // Matched-filter gains (signal power at the matched-filter output for unit scatterer power)
    double gH = 0.0, gV = 0.0;
    ipdx gHV = {0.0, 0.0};
    for (int i = 0; i < L; i++) {
        for (int j = 0; j < L; j++) {
            const int l = i - j + N - 1;
            const ipdx hh = ipcMul(ipcMulConj(hv[0][OFF + i], c[0][l]), hv[0][OFF + j]);
            const ipdx vv = ipcMul(ipcMulConj(hv[1][OFF + i], c[1][l]), hv[1][OFF + j]);
            const ipdx x = ipcMul(ipcMulConj(hv[0][OFF + i], c[2][l]), hv[1][OFF + j]);
            gH += hh.re;
            gV += vv.re;
            gHV.re += x.re;
            gHV.im += x.im;
        }
    }

    // Lag kernels of the design: block x weight
    ipdx *kw[4][3];
    for (int b = 0; b < 4; b++) {
        for (int w = 0; w < 3; w++) {
            kw[b][w] = (ipdx *)malloc((size_t)NL * sizeof(ipdx));
        }
        for (int l = -(N - 1); l <= N - 1; l++) {
            const double x = l / fs, r = exp(-0.5 * (kappa * IP_DESIGN_WIDTH * x) * (kappa * IP_DESIGN_WIDTH * x));
            const ipdx v = c[b][l + N - 1];
            kw[b][0][l + N - 1] = (ipdx){r * v.re, r * v.im};
            kw[b][1][l + N - 1] = (ipdx){x * r * v.re, x * r * v.im};
            kw[b][2][l + N - 1] = (ipdx){x * x * r * v.re, x * x * r * v.im};
        }
    }

    //
    // Candidate pieces of the pulse: time segment x frequency band
    //
    static const double segSeconds[] = {1.0e-6, 2.0e-6, 4.0e-6, 8.4e-6, 16.8e-6};
    static const double bandHz[] = {0.1e6, 0.25e6, 0.5e6, 1.0e6};
    int nf = 1024;
    while (nf < 2 * L) {
        nf *= 2;
    }
    const int off0 = nf / 2 - L / 2;
    int segLen[5], segCount = 0, capPool = 0;
    for (int s = 0; s < 5; s++) {
        const int sl = (int)lround(segSeconds[s] * fs);
        if (sl >= 2 && sl <= L && (segCount == 0 || sl != segLen[segCount - 1])) {
            segLen[segCount++] = sl;
        }
    }
    for (int s = 0; s < segCount; s++) {
        int bands = 1;
        for (int k = 0; k < 4; k++) {
            if (segLen[s] / fs * bandHz[k] >= 0.8) {
                bands += (int)ceil(2.0 * fs / bandHz[k]);
            }
        }
        capPool += (L / segLen[s]) * bands;
    }
    ipdx *pool[2];
    pool[0] = (ipdx *)malloc((size_t)capPool * N * sizeof(ipdx));
    pool[1] = (ipdx *)malloc((size_t)capPool * N * sizeof(ipdx));
    int npool = 0;
    ipdx *P[2], *Q = (ipdx *)malloc((size_t)nf * sizeof(ipdx));
    P[0] = (ipdx *)malloc((size_t)nf * sizeof(ipdx));
    P[1] = (ipdx *)malloc((size_t)nf * sizeof(ipdx));
    double *W = (double *)malloc((size_t)nf * sizeof(double));
    for (int s = 0; s < segCount; s++) {
        const int sl = segLen[s];
        for (int a = 0; a + sl <= L; a += sl) {
            double segEnergy[2];
            for (int p = 0; p < 2; p++) {
                memset(P[p], 0, (size_t)nf * sizeof(ipdx));
                segEnergy[p] = 0.0;
                for (int n = a; n < a + sl; n++) {
                    P[p][off0 + n] = t[p][n];
                    segEnergy[p] += t[p][n].re * t[p][n].re + t[p][n].im * t[p][n].im;
                }
            }
            // The whole segment
            if (segEnergy[0] > 0.0 && segEnergy[1] > 0.0 && npool < capPool) {
                for (int p = 0; p < 2; p++) {
                    ipdx *v = pool[p] + (size_t)npool * N;
                    memset(v, 0, (size_t)N * sizeof(ipdx));
                    const double g = 1.0 / sqrt(segEnergy[p]);
                    for (int n = a; n < a + sl; n++) {
                        v[OFF + n] = (ipdx){g * t[p][n].re, g * t[p][n].im};
                    }
                }
                npool++;
            }
            ipFFT(P[0], nf, -1);
            ipFFT(P[1], nf, -1);
            // The segment limited to a band (raised-cosine edges)
            for (int k = 0; k < 4; k++) {
                const double bw = bandHz[k];
                if (sl / fs * bw < 0.8) {
                    continue;
                }
                const double tp = MIN(0.05e6, 0.25 * bw);
                for (int i = 0; ; i++) {
                    const double lo = -0.5 * fs + 0.5 * bw * i, hi = lo + bw;
                    if (lo >= 0.5 * fs - bw + 1.0) {
                        break;
                    }
                    for (int f = 0; f < nf; f++) {
                        const double fq = (f < nf / 2 ? f : f - nf) * fs / nf;
                        const double u = MIN(MAX(MIN((fq - (lo - tp)) / tp, ((hi + tp) - fq) / tp), 0.0), 1.0);
                        W[f] = 0.5 - 0.5 * cos(M_PI * u);
                    }
                    bool keep = npool < capPool;
                    for (int p = 0; p < 2 && keep; p++) {
                        for (int f = 0; f < nf; f++) {
                            Q[f] = (ipdx){W[f] * P[p][f].re, W[f] * P[p][f].im};
                        }
                        ipFFT(Q, nf, +1);
                        ipdx *v = pool[p] + (size_t)npool * N;
                        memset(v, 0, (size_t)N * sizeof(ipdx));
                        double energy = 0.0;
                        for (int n = 0; n < L; n++) {
                            const ipdx z = {Q[off0 + n].re / nf, Q[off0 + n].im / nf};
                            v[OFF + n] = z;
                            energy += z.re * z.re + z.im * z.im;
                        }
                        if (!(energy >= 0.01 * segEnergy[p]) || !(energy > 0.0)) {
                            keep = false;
                            break;
                        }
                        const double g = 1.0 / sqrt(energy);
                        for (int n = 0; n < L; n++) {
                            v[OFF + n].re *= g;
                            v[OFF + n].im *= g;
                        }
                    }
                    npool += keep;
                }
            }
        }
    }
    free(P[0]); free(P[1]); free(Q); free(W);

    //
    // Rank every candidate alone (with the matched filter): frequency-domain evaluation of the projections
    //
    int nf2 = 1024;
    while (nf2 < 3 * N) {
        nf2 *= 2;
    }
    ipdx *Kf[4][3], *Hf[2], *Cf[2];
    for (int b = 0; b < 4; b++) {
        for (int w = 0; w < 3; w++) {
            Kf[b][w] = (ipdx *)calloc((size_t)nf2, sizeof(ipdx));
            for (int l = -(N - 1); l <= N - 1; l++) {
                Kf[b][w][(l + nf2) % nf2] = kw[b][w][l + N - 1];
            }
            ipFFT(Kf[b][w], nf2, -1);
        }
    }
    for (int p = 0; p < 2; p++) {
        Hf[p] = (ipdx *)calloc((size_t)nf2, sizeof(ipdx));
        Cf[p] = (ipdx *)malloc((size_t)nf2 * sizeof(ipdx));
        memcpy(Hf[p], hv[p], (size_t)N * sizeof(ipdx));
        ipFFT(Hf[p], nf2, -1);
    }
    IPDesign two;
    memset(&two, 0, sizeof(IPDesign));
    two.m = 2;
    two.kappa = kappa;
    two.gain[0] = gH;
    two.gain[1] = gV;
    for (int b = 0; b < 4; b++) {
        for (int w = 0; w < 3; w++) {
            two.T[b][w] = (ipdx *)calloc(4, sizeof(ipdx));
        }
    }
    two.G[0] = (ipdx *)calloc(4, sizeof(ipdx));
    two.G[1] = (ipdx *)calloc(4, sizeof(ipdx));
    double *single = (double *)malloc((size_t)MAX(npool, 1) * sizeof(double));
    const int pair[2] = {0, 1};
    for (int k = 0; k < npool; k++) {
        for (int p = 0; p < 2; p++) {
            memset(Cf[p], 0, (size_t)nf2 * sizeof(ipdx));
            memcpy(Cf[p], pool[p] + (size_t)k * N, (size_t)N * sizeof(ipdx));
            ipFFT(Cf[p], nf2, -1);
            const ipdx hc = ipDot(hv[p], pool[p] + (size_t)k * N, N);
            two.G[p][0] = (ipdx){1.0, 0.0};
            two.G[p][1] = hc;
            two.G[p][2] = (ipdx){hc.re, -hc.im};
            two.G[p][3] = (ipdx){1.0, 0.0};
        }
        for (int b = 0; b < 4; b++) {
            const ipdx *A[2] = {Hf[blockP[b]], Cf[blockP[b]]}, *B[2] = {Hf[blockQ[b]], Cf[blockQ[b]]};
            for (int w = 0; w < 3; w++) {
                const ipdx *K = Kf[b][w];
                for (int i = 0; i < 2; i++) {
                    for (int j = 0; j < 2; j++) {
                        double sr = 0.0, si = 0.0;
                        const ipdx *x = A[i], *y = B[j];
                        for (int f = 0; f < nf2; f++) {
                            const ipdx ky = ipcMul(K[f], y[f]);
                            sr += x[f].re * ky.re + x[f].im * ky.im;
                            si += x[f].re * ky.im - x[f].im * ky.re;
                        }
                        two.T[b][w][i * 2 + j] = (ipdx){sr / nf2, si / nf2};
                    }
                }
            }
        }
        single[k] = ipDesignBound(&two, pair, 2, IP_DESIGN_RHO, NULL);
    }
    ipDesignFree(&two);
    for (int p = 0; p < 2; p++) {
        free(Hf[p]);
        free(Cf[p]);
    }
    for (int b = 0; b < 4; b++) {
        for (int w = 0; w < 3; w++) {
            free(Kf[b][w]);
        }
    }

    // The best IP_POOL_KEEP candidates
    const int na = MIN(npool, IP_POOL_KEEP);
    int *order = (int *)malloc((size_t)MAX(npool, 1) * sizeof(int));
    for (int k = 0; k < npool; k++) {
        order[k] = k;
    }
    for (int a = 0; a < na; a++) {
        int best = a;
        for (int b = a + 1; b < npool; b++) {
            if (single[order[b]] < single[order[best]]) {
                best = b;
            }
        }
        const int tmp = order[a];
        order[a] = order[best];
        order[best] = tmp;
    }

    //
    // Projections of the base matrices on [matched filter, kept candidates]
    //
    const int m = na + 1;
    ipdx *vec[2];                                                           // [m][N]
    for (int p = 0; p < 2; p++) {
        vec[p] = (ipdx *)malloc((size_t)m * N * sizeof(ipdx));
        memcpy(vec[p], hv[p], (size_t)N * sizeof(ipdx));
        for (int a = 0; a < na; a++) {
            memcpy(vec[p] + (size_t)(a + 1) * N, pool[p] + (size_t)order[a] * N, (size_t)N * sizeof(ipdx));
        }
    }
    free(pool[0]); free(pool[1]); free(single);
    IPDesign des;
    memset(&des, 0, sizeof(IPDesign));
    des.m = m;
    des.kappa = kappa;
    des.gain[0] = gH;
    des.gain[1] = gV;
    for (int p = 0; p < 2; p++) {
        des.G[p] = (ipdx *)malloc((size_t)m * m * sizeof(ipdx));
        for (int a = 0; a < m; a++) {
            for (int b = 0; b < m; b++) {
                des.G[p][(size_t)a * m + b] = ipDot(vec[p] + (size_t)a * N, vec[p] + (size_t)b * N, N);
            }
        }
    }
    ipdx *u = (ipdx *)malloc((size_t)N * sizeof(ipdx));
    for (int b = 0; b < 4; b++) {
        const ipdx *va = vec[blockP[b]], *vb = vec[blockQ[b]];
        for (int w = 0; w < 3; w++) {
            des.T[b][w] = (ipdx *)malloc((size_t)m * m * sizeof(ipdx));
            const ipdx *K = kw[b][w] + (N - 1);
            for (int j = 0; j < m; j++) {
                // u = (c o w) v_j, only where v_j is not zero
                const ipdx *y = vb + (size_t)j * N;
                int n0 = 0, n1 = N - 1;
                while (n0 < N && y[n0].re == 0.0 && y[n0].im == 0.0) {
                    n0++;
                }
                while (n1 > n0 && y[n1].re == 0.0 && y[n1].im == 0.0) {
                    n1--;
                }
                for (int i = 0; i < N; i++) {
                    double sr = 0.0, si = 0.0;
                    for (int n = n0; n <= n1; n++) {
                        const ipdx kk = K[i - n];
                        sr += kk.re * y[n].re - kk.im * y[n].im;
                        si += kk.re * y[n].im + kk.im * y[n].re;
                    }
                    u[i] = (ipdx){sr, si};
                }
                for (int a = 0; a < m; a++) {
                    des.T[b][w][(size_t)a * m + j] = ipDot(va + (size_t)a * N, u, N);
                }
            }
        }
    }
    free(u);

    //
    // Greedy selection
    //
    int pick[IP_PICK_MAX + 1], npick = 1;
    pick[0] = 0;
    ipdx *basis[2];                                                         // Orthonormal vectors of the picks [npick][N]
    basis[0] = (ipdx *)malloc((size_t)(IP_PICK_MAX + 1) * N * sizeof(ipdx));
    basis[1] = (ipdx *)malloc((size_t)(IP_PICK_MAX + 1) * N * sizeof(ipdx));
    memcpy(basis[0], hv[0], (size_t)N * sizeof(ipdx));
    memcpy(basis[1], hv[1], (size_t)N * sizeof(ipdx));
    ipdx *res = (ipdx *)malloc((size_t)N * sizeof(ipdx));
    double last = INFINITY;
    bool rejected = false;
    while (npick < IP_PICK_MAX + 1) {
        int best = -1;
        double bestScore = INFINITY;
        for (int a = 1; a < m; a++) {
            bool used = false;
            for (int k = 0; k < npick; k++) {
                used |= pick[k] == a;
            }
            if (used) {
                continue;
            }
            // Enough of the candidate must lie outside the span of the picks, in both channels
            bool fresh = true;
            for (int p = 0; p < 2 && fresh; p++) {
                memcpy(res, vec[p] + (size_t)a * N, (size_t)N * sizeof(ipdx));
                for (int k = 0; k < npick; k++) {
                    const ipdx *q = basis[p] + (size_t)k * N;
                    const ipdx d = ipDot(q, res, N);
                    for (int n = 0; n < N; n++) {
                        res[n].re -= q[n].re * d.re - q[n].im * d.im;
                        res[n].im -= q[n].re * d.im + q[n].im * d.re;
                    }
                }
                fresh = ipDot(res, res, N).re >= IP_PICK_RESIDUAL;
            }
            if (!fresh) {
                continue;
            }
            pick[npick] = a;
            const double score = ipDesignBound(&des, pick, npick + 1, IP_DESIGN_RHO, NULL);
            if (score < bestScore) {
                bestScore = score;
                best = a;
            }
        }
        if (best < 0) {
            break;
        }
        const double sdNow = exp(bestScore) / sqrt(IP_DESIGN_PULSES);
        if (npick - 1 >= IP_PICK_MIN && sdNow > (1.0 - IP_PICK_GAIN) * last) {
            break;
        }
        pick[npick] = best;
        for (int p = 0; p < 2; p++) {
            ipdx *q = basis[p] + (size_t)npick * N;
            memcpy(q, vec[p] + (size_t)best * N, (size_t)N * sizeof(ipdx));
            for (int k = 0; k < npick; k++) {
                const ipdx *b = basis[p] + (size_t)k * N;
                const ipdx d = ipDot(b, q, N);
                for (int n = 0; n < N; n++) {
                    q[n].re -= b[n].re * d.re - b[n].im * d.im;
                    q[n].im -= b[n].re * d.im + b[n].im * d.re;
                }
            }
            const double g = 1.0 / sqrt(ipDot(q, q, N).re);
            for (int n = 0; n < N; n++) {
                q[n].re *= g;
                q[n].im *= g;
            }
        }
        npick++;
        last = sdNow;
        // An ordinary pulse stays far from a useful precision: stop early
        if (npick - 1 == IP_PICK_MIN && sdNow > 5.0 * maxSD) {
            rejected = true;
            break;
        }
    }
    free(res);
    double sd[IP_DESIGN_COUNT] = {NAN, NAN}, sdLow[IP_DESIGN_COUNT] = {NAN, NAN};
    ipDesignBound(&des, pick, npick, IP_DESIGN_RHO, sd);
    ipDesignBound(&des, pick, npick, 0.5, sdLow);
    report[0] = sd[0];
    report[1] = sd[1];
    report[2] = npick - 1;
    const double sdMean = sqrt(sd[0] * sd[1]);
    rejected |= !isfinite(sdMean) || sdMean > maxSD || npick < 2;
    ipDesignFree(&des);
    free(vec[0]); free(vec[1]); free(order);
    for (int b = 0; b < 4; b++) {
        for (int w = 0; w < 3; w++) {
            free(kw[b][w]);
        }
    }
    RKIntrapulseModel *model = NULL;
    if (!rejected) {
        //
        // The model: header, bank, noise covariance and dictionary
        //
        const int D1 = npick, D = 2 * D1;
        model = (RKIntrapulseModel *)malloc(sizeof(RKIntrapulseModel));
        memset(model, 0, sizeof(RKIntrapulseModel));
        RKIntrapulseFileHeader *h = &model->header;
        memcpy(h->magic, "RKIPMDL1", 8);
        h->version = 1;
        h->headerSize = RKIntrapulseFileHeaderSize;
        snprintf(h->name, sizeof(h->name), "%s", au->name);
        snprintf(h->kind, sizeof(h->kind), "auto");
        snprintf(model->filename, sizeof(model->filename), "(measured)");
        h->L = L;
        h->N = N;
        h->offset = OFF;
        h->D = D;
        h->D1 = D1;
        h->nv = 401;
        h->ns = 5;
        // The estimate rests on the H-V coherence when it degrades quickly as the coherence drops (differential guides)
        h->flags = sdLow[1] > 1.5 * sd[1] ? RKIntrapulseModelFlagHVCheck : 0;
        h->fs = (float)fs;
        h->wavelength = (float)au->wavelength;
        h->v0 = -50.0f;
        h->dv = 0.25f;
        static const float sgrid[5] = {0.5f, 1.0f, 2.0f, 4.0f, 8.0f};
        memcpy(h->sgrid, sgrid, sizeof(sgrid));
        h->N0[0] = (float)au->n0[0];
        h->N0[1] = (float)au->n0[1];
        h->mfGain[0] = (float)gH;
        h->mfGain[1] = (float)gV;
        h->mfGain[2] = (float)gHV.re;
        h->mfGain[3] = (float)gHV.im;
        h->qFull = L + 50;
        h->fitStep = 5;
        h->qMomentMin = 45;
        h->velocitySign = -1.0f;
        static const float snrEdges[5] = {10.0f, 20.0f, 30.0f, 40.0f, 99.0f}, hetEdges[4] = {-99.0f, -3.0f, 3.0f, 99.0f};
        memcpy(h->snrEdges, snrEdges, sizeof(snrEdges));
        memcpy(h->hetEdges, hetEdges, sizeof(hetEdges));
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 3; j++) {
                h->bias[i][j] = 0.0f;
                h->spread[i][j] = 4.0f;
            }
        }
        h->referencePulseCount = 64.0f;
        h->spreadPulseExponent = 0.0f;
        h->snrMin = 10.0f;
        h->cohMin = 0.5f;
        h->vipMax = 49.5f;
        h->overlapDB = 25.0f;
        h->fNearFull = 0.5f;
        h->fNearInner = 0.9f;
        h->rhoMin = 0.85f;
        h->rhoSNR = 20.0f;
        h->rhoCount = 30;
        h->clip = 4.0f;
        h->pseudoClip = 4.0f;
        h->heterogeneityHalfWidth = (float)L;
        // Pooling footprints: the angle swept in 64 pulses plays the role of the dwell of the offline processing
        const float rawKm = 1.0e-3f * 0.5f * 299792458.0f / (float)fs;
        const float dw = MIN(MAX(64.0f * au->degreesPerPulse, 0.5f), 4.0f);
        h->sigmaAz = 3.0f * dw;
        h->maxAz = 8.0f * dw + 1.0e-3f;
        h->sigmaRange = 2.0f;
        h->maxRange = 34.0f * h->fitStep * rawKm + 1.0e-4f;
        h->sigmaAzWide = 6.0f * dw;
        h->maxAzWide = 15.0f * dw + 1.0e-3f;
        h->sigmaRangeWide = 4.0f;
        h->maxRangeWide = 60.0f * h->fitStep * rawKm + 1.0e-4f;
        h->innerHalfAz = 3.0f * dw + 1.0e-3f;
        h->innerHalfRange = 1.0f;
        h->innerMinCount = 5;
        h->innerFraction[0] = 0.75f;
        h->innerFraction[1] = 0.5f;
        h->innerIterations = 300;
        model->T = ipTri(D);
        const size_t counts[] = {L, L, (size_t)N * D1, (size_t)N * D1, (size_t)D * D, (size_t)h->nv * h->ns * IP_NP * model->T};
        RKComplex **targets[] = {&model->templateH, &model->templateV, &model->GH, &model->GV, &model->Qn, &model->K};
        for (int k = 0; k < 6; k++) {
            if (posix_memalign((void **)targets[k], RKMemoryAlignSize, counts[k] * sizeof(RKComplex))) {
                RKLog("Error. Unable to allocate memory for the intrapulse model.\n");
                exit(EXIT_FAILURE);
            }
            memset(*targets[k], 0, counts[k] * sizeof(RKComplex));
        }
        for (int n = 0; n < L; n++) {
            model->templateH[n] = (RKComplex){(RKFloat)t[0][n].re, (RKFloat)t[0][n].im};
            model->templateV[n] = (RKComplex){(RKFloat)t[1][n].re, (RKFloat)t[1][n].im};
        }
        for (int p = 0; p < 2; p++) {
            RKComplex *G = p == 0 ? model->GH : model->GV;
            for (int n = 0; n < N; n++) {
                for (int d = 0; d < D1; d++) {
                    const ipdx v = basis[p][(size_t)d * N + n];
                    G[n * D1 + d] = (RKComplex){(RKFloat)v.re, (RKFloat)v.im};
                }
            }
            // Noise covariance of the bank outputs for unit raw noise (measured correlation over a few samples)
            for (int a = 0; a < D1; a++) {
                for (int b = 0; b < D1; b++) {
                    const ipdx *ga = basis[p] + (size_t)a * N, *gb = basis[p] + (size_t)b * N;
                    double sr = 0.0, si = 0.0;
                    for (int i = 0; i < N; i++) {
                        for (int l = -(IP_AUTO_NOISE_LAGS - 1); l <= IP_AUTO_NOISE_LAGS - 1; l++) {
                            const int j = i - l;
                            if (j < 0 || j >= N) {
                                continue;
                            }
                            const ipdx r = l >= 0 ? au->lag[p][l] : (ipdx){au->lag[p][-l].re, -au->lag[p][-l].im};
                            const ipdx x = ipcMul(ipcMulConj(ga[i], r), gb[j]);
                            sr += x.re;
                            si += x.im;
                        }
                    }
                    model->Qn[(p * D1 + a) * D + (p * D1 + b)] = (RKComplex){(RKFloat)sr, (RKFloat)si};
                }
            }
        }
        ipModelPrepareBank(model);

        //
        // Dictionary. K(v, s) = sum_l exp(-j kappa v x_l) w_s(l) c(l) X(l), with X(l)[a][b] = sum_n conj(g_a(n + l)) g_b(n).
        // The velocity factor is expanded in powers of the lag, so that the sums over the lags are done once per width.
        //
        // Sums: 0 c_HH X_HH   1 c_VV X_VV   2 c_VH X_VH   3 c_VV X_HH   4 c_HH X_VV   5 c_HV X_VH
        const size_t E = (size_t)D1 * D1;
        static const int sumC[6] = {0, 1, 3, 1, 0, 2}, sumX[6] = {0, 1, 2, 0, 1, 2};      // X: 0 HH, 1 VV, 2 VH
        double *mom = (double *)calloc((size_t)IP_TAYLOR * 5 * 6 * E * 2, sizeof(double));
        ipdx *X3 = (ipdx *)malloc(3 * E * sizeof(ipdx));
        double pw[IP_TAYLOR];
        for (int l = -(L - 1); l <= L - 1; l++) {
            const int n0 = MAX(0, -l), n1 = MIN(N, N - l);
            for (int x = 0; x < 3; x++) {
                const ipdx *ga = basis[x == 0 ? 0 : 1], *gb = basis[x == 1 ? 1 : 0];
                for (int a = 0; a < D1; a++) {
                    for (int b = 0; b < D1; b++) {
                        X3[x * E + a * D1 + b] = ipDot(ga + (size_t)a * N + n0 + l, gb + (size_t)b * N + n0, n1 - n0);
                    }
                }
            }
            const double xl = (double)l / (double)(N - 1);
            pw[0] = 1.0;
            for (int k = 1; k < IP_TAYLOR; k++) {
                pw[k] = pw[k - 1] * xl;
            }
            for (int s = 0; s < 5; s++) {
                const double z = kappa * sgrid[s] * l / fs, ws = exp(-0.5 * z * z);
                for (int q = 0; q < 6; q++) {
                    const ipdx cl = c[sumC[q]][l + N - 1];
                    const ipdx *Xq = X3 + sumX[q] * E;
                    for (size_t e = 0; e < E; e++) {
                        const ipdx v = ipcMul(cl, Xq[e]);
                        const double vr = ws * v.re, vi = ws * v.im;
                        double *dst = mom + ((((size_t)s * 6 + q) * E + e) * IP_TAYLOR) * 2;
                        for (int k = 0; k < IP_TAYLOR; k++) {
                            dst[2 * k] += pw[k] * vr;
                            dst[2 * k + 1] += pw[k] * vi;
                        }
                    }
                }
            }
        }
        free(X3);
        ipdx coef[IP_TAYLOR];
        ipdx *val = (ipdx *)malloc(6 * E * sizeof(ipdx));
        for (uint32_t iv = 0; iv < h->nv; iv++) {
            // (-j a)^k / k!, a = kappa v (N - 1) / fs
            const double a = kappa * (h->v0 + iv * h->dv) * (double)(N - 1) / fs;
            coef[0] = (ipdx){1.0, 0.0};
            for (int k = 1; k < IP_TAYLOR; k++) {
                coef[k] = (ipdx){coef[k - 1].im * a / k, -coef[k - 1].re * a / k};
            }
            for (int s = 0; s < 5; s++) {
                for (size_t qe = 0; qe < 6 * E; qe++) {
                    const double *src = mom + (((size_t)s * 6 * E + qe) * IP_TAYLOR) * 2;
                    double sr = 0.0, si = 0.0;
                    for (int k = 0; k < IP_TAYLOR; k++) {
                        sr += coef[k].re * src[2 * k] - coef[k].im * src[2 * k + 1];
                        si += coef[k].re * src[2 * k + 1] + coef[k].im * src[2 * k];
                    }
                    val[qe] = (ipdx){sr, si};
                }
                RKComplex *Kp = model->K + ((size_t)iv * h->ns + s) * IP_NP * model->T;
                for (int i = 0; i < D1; i++) {
                    for (int j = 0; j < D1; j++) {
                        const size_t e = (size_t)i * D1 + j;
                        if (j <= i) {
                            // H-H and V-V blocks (lower triangles)
                            const uint32_t hh = ipTri(i) + j, vv = ipTri(i + D1) + (j + D1);
                            Kp[0 * model->T + hh] = (RKComplex){(RKFloat)val[0 * E + e].re, (RKFloat)val[0 * E + e].im};
                            Kp[1 * model->T + vv] = (RKComplex){(RKFloat)val[1 * E + e].re, (RKFloat)val[1 * E + e].im};
                            Kp[4 * model->T + hh] = (RKComplex){(RKFloat)val[3 * E + e].re, (RKFloat)val[3 * E + e].im};
                            Kp[4 * model->T + vv] = (RKComplex){(RKFloat)val[4 * E + e].re, (RKFloat)val[4 * E + e].im};
                        }
                        // V-H block (row V, column H)
                        const uint32_t vh = ipTri(i + D1) + j;
                        Kp[2 * model->T + vh] = (RKComplex){(RKFloat)val[2 * E + e].re, (RKFloat)val[2 * E + e].im};
                        Kp[3 * model->T + vh] = (RKComplex){(RKFloat)val[2 * E + e].im, (RKFloat)(-val[2 * E + e].re)};
                        Kp[4 * model->T + vh] = (RKComplex){(RKFloat)val[5 * E + e].re, (RKFloat)val[5 * E + e].im};
                    }
                }
            }
        }
        free(val);
        free(mom);
    }
    free(basis[0]); free(basis[1]);
    for (int p = 0; p < 2; p++) {
        free(t[p]); free(S[p]); free(hv[p]);
    }
    for (int b = 0; b < 4; b++) {
        free(c[b]);
    }
    return model;
}

#pragma endregion

#pragma region Automatic Set-up

static void ipModelWrite(const RKIntrapulseModel *model, const char *filename) {
    // Same layout as the model files of the first version (validation only)
    FILE *fid = fopen(filename, "wb");
    if (fid == NULL) {
        return;
    }
    const RKIntrapulseFileHeader *h = &model->header;
    fwrite(h, sizeof(RKIntrapulseFileHeader), 1, fid);
    fwrite(model->templateH, sizeof(RKComplex), h->L, fid);
    fwrite(model->templateV, sizeof(RKComplex), h->L, fid);
    fwrite(model->GH, sizeof(RKComplex), (size_t)h->N * h->D1, fid);
    fwrite(model->GV, sizeof(RKComplex), (size_t)h->N * h->D1, fid);
    fwrite(model->Qn, sizeof(RKComplex), (size_t)h->D * h->D, fid);
    fwrite(model->K, sizeof(RKComplex), (size_t)h->nv * h->ns * IP_NP * model->T, fid);
    fclose(fid);
}

static void *ipAutoBuilder(void *in) {
    IPAuto *au = (IPAuto *)in;
    RKIntrapulseEngine *ctx = au->ctx;
    const double t0 = ipNow();
    RKIntrapulseModel *model = ipAutoBuildModel(au, ctx->params.maxPredictedSD, au->report);
    const double dt = ipNow() - t0;
    pthread_mutex_lock(&ctx->mutex);
    if (model && ctx->modelCount < RKIntrapulseMaximumModelCount) {
        au->model = ctx->modelCount;
        ctx->models[ctx->modelCount++] = model;
        au->state = IP_AUTO_READY;
    } else {
        if (model) {
            RKIntrapulseModelFree(model);
            model = NULL;
        }
        au->state = IP_AUTO_REJECTED;
    }
    pthread_mutex_unlock(&ctx->mutex);
    if (model) {
        RKLog("%s Waveform '%s' set up from its measured pulse in %.1f s. Predicted SD %.1f / %.1f m/s (10 / 20 dB, 64 pulses).\n",
              ctx->name, au->name, dt, au->report[0], au->report[1]);
        RKIntrapulseModelSummary(model);
        if (ctx->params.diagnosticFile[0]) {
            char path[RKMaximumPathLength + RKNameLength + 8];
            snprintf(path, sizeof(path), "%s.%s.ipm", ctx->params.diagnosticFile, au->name);
            ipModelWrite(model, path);
        }
    } else {
        RKLog("%s Waveform '%s' carries no usable intrapulse velocity (predicted SD %.0f / %.0f m/s after %d pieces, %.1f s). Left unchanged.\n",
              ctx->name, au->name, au->report[0], au->report[1], (int)au->report[2], dt);
    }
    return NULL;
}

// The model of the ray's waveform, set up from the measured pulse. Returns the model index, or -1 while the waveform
// is being measured or set up, and for waveforms without intrapulse information. *entry: the waveform record.
static int ipAutoModel(RKIntrapulseEngine *ctx, const RKConfig *config, RKPulse **pulses, const int M, IPAuto **entry) {
    *entry = NULL;
    const RKWaveform *wf = config->waveform;
    const char *name = config->waveformName;
    if ((name == NULL || name[0] == '\0') && wf) {
        name = wf->name;
    }
    const int L = (int)pulses[0]->header.pulseWidthSampleCount;
    const double fs = wf && wf->fs > 0.0 ? wf->fs : 0.5 * 299792458.0 / pulses[0]->header.gateSizeMeters;
    const int rawCount = (int)(pulses[0]->header.gateCount + pulses[0]->header.pulseWidthSampleCount) - 1;
    if (wf && wf->count > 1) {
        return -1;                                                          // pulse-to-pulse groups (hops): not supported
    }
    if (L < 32 || L > 4000 || !(fs > 0.0) || rawCount < L + 2 * IP_OFF + 60 + IP_FAR_GATES || config->prt[0] <= 0.0f ||
        (config->prt[1] > 0.0f && fabsf(config->prt[1] - config->prt[0]) > 1.0e-7f)) {
        return -1;
    }
    // Identity of the waveform (FNV-1a): a waveform uploaded again under the same name with other samples is a new one
    uint32_t hash = 2166136261u;
    #define IP_HASH(ptr, len) for (size_t _i = 0; _i < (size_t)(len); _i++) { hash = (hash ^ ((const uint8_t *)(ptr))[_i]) * 16777619u; }
    if (name) {
        IP_HASH(name, strlen(name));
    }
    IP_HASH(&L, sizeof(int));
    IP_HASH(&fs, sizeof(double));
    if (wf && wf->samples[0] && wf->depth > 0) {
        // Up to 512 samples spread over the waveform (this runs for every ray)
        const uint32_t step = MAX(wf->depth / 512, 1);
        IP_HASH(&wf->depth, sizeof(uint32_t));
        for (uint32_t i = 0; i < wf->depth; i += step) {
            IP_HASH(&wf->samples[0][i], sizeof(RKComplex));
        }
    }
    #undef IP_HASH
    pthread_mutex_lock(&ctx->mutex);
    IPAuto *au = NULL;
    for (int k = 0; k < ctx->autoCount; k++) {
        if (ctx->autos[k].hash == hash) {
            au = &ctx->autos[k];
            break;
        }
    }
    if (au == NULL) {
        if (ctx->autoCount < IP_AUTO_MAX) {
            au = &ctx->autos[ctx->autoCount++];
        } else {
            // Table full: only a record still waiting for pulses (a waveform seen briefly) can be taken over. Records of
            // waveforms that were set up or found unsuitable stay until the module is turned off.
            for (int k = 0; k < IP_AUTO_MAX; k++) {
                IPAuto *x = &ctx->autos[k];
                if (x->state == IP_AUTO_MEASURING && (au == NULL || x->lastUsed < au->lastUsed)) {
                    au = x;
                }
            }
            if (au == NULL) {
                pthread_mutex_unlock(&ctx->mutex);
                if (!ctx->tableWarned) {
                    ctx->tableWarned = true;
                    RKLog("%s Warning. Too many waveforms in this session: '%s' is left unchanged. Turn the intrapulse velocity off and on ('di 0', 'di 1') to start afresh.\n",
                          ctx->name, name ? name : "");
                }
                return -1;
            }
            free(au->acc[0]);
            free(au->acc[1]);
        }
        memset(au, 0, sizeof(IPAuto));
        snprintf(au->name, sizeof(au->name), "%s", name && name[0] ? name : "waveform");
        au->hash = hash;
        au->state = IP_AUTO_MEASURING;
        au->L = L;
        au->fs = fs;
        au->wavelength = ctx->engine->radarDescription->wavelength;
        au->acc[0] = (double *)calloc((size_t)2 * L, sizeof(double));
        au->acc[1] = (double *)calloc((size_t)2 * L, sizeof(double));
        au->n0[0] = au->n0[1] = INFINITY;
        au->model = -1;
        au->ctx = ctx;
        RKLog("%s New waveform '%s' (%d samples at %.2f MHz). Measuring the transmitted pulse ...\n", ctx->name, au->name, L, 1.0e-6 * fs);
    }
    *entry = au;
    au->lastUsed = ++ctx->autoTick;
    const int state = au->state, model = au->model;
    pthread_mutex_unlock(&ctx->mutex);
    if (state != IP_AUTO_MEASURING) {
        return state == IP_AUTO_READY ? model : -1;
    }
    // This ray's share of the measurement: sums of the first L samples, far-range noise and its correlation
    double sum[2][2 * L];
    double n0[2], energy[2] = {0.0, 0.0};
    ipdx lag[2][IP_AUTO_NOISE_LAGS];
    for (int p = 0; p < 2; p++) {
        memset(sum[p], 0, sizeof(sum[p]));
        double si = 0.0, sq = 0.0;
        for (int m = 0; m < M; m++) {
            const RKInt16C *X = RKGetInt16CDataFromPulse(pulses[m], p);
            for (int n = 0; n < L; n++) {
                sum[p][2 * n] += X[n].i;
                sum[p][2 * n + 1] += X[n].q;
                energy[p] += (double)X[n].i * X[n].i + (double)X[n].q * X[n].q;
            }
            const RKInt16C *F = X + rawCount - IP_FAR_GATES;
            for (int n = 0; n < IP_FAR_GATES; n++) {
                si += F[n].i;
                sq += F[n].q;
            }
        }
        const double dr = si / ((double)M * IP_FAR_GATES), di = sq / ((double)M * IP_FAR_GATES);
        for (int l = 0; l < IP_AUTO_NOISE_LAGS; l++) {
            double sr = 0.0, sj = 0.0;
            for (int m = 0; m < M; m++) {
                const RKInt16C *F = RKGetInt16CDataFromPulse(pulses[m], p) + rawCount - IP_FAR_GATES;
                for (int n = 0; n + l < IP_FAR_GATES; n++) {
                    const double ar = F[n + l].i - dr, ai = F[n + l].q - di, br = F[n].i - dr, bi = F[n].q - di;
                    sr += ar * br + ai * bi;
                    sj += ai * br - ar * bi;
                }
            }
            const double cnt = (double)M * (IP_FAR_GATES - l);
            lag[p][l] = (ipdx){sr / cnt, sj / cnt};
        }
        n0[p] = lag[p][0].re;
    }
    float swept = fabsf(pulses[M - 1]->header.elevationDegrees - pulses[0]->header.elevationDegrees);
    swept = MAX(swept, ipAngleDifference(pulses[M - 1]->header.azimuthDegrees, pulses[0]->header.azimuthDegrees));
    bool start = false;
    pthread_mutex_lock(&ctx->mutex);
    // (the record may have been taken over by another waveform since it was found: check its identity again)
    if (au->state == IP_AUTO_MEASURING && au->hash == hash && au->L == L) {
        for (int p = 0; p < 2; p++) {
            for (int n = 0; n < 2 * L; n++) {
                au->acc[p][n] += sum[p][n];
            }
            au->energy[p] += energy[p];
            if (n0[p] > 0.0 && n0[p] < au->n0[p]) {
                au->n0[p] = n0[p];
                for (int l = 0; l < IP_AUTO_NOISE_LAGS; l++) {
                    au->lag[p][l] = (ipdx){lag[p][l].re / n0[p], lag[p][l].im / n0[p]};
                }
            }
        }
        au->pulses += M;
        au->angleSum += swept;
        au->anglePulses += M - 1;
        if (au->pulses >= IP_AUTO_PULSES && isfinite(au->n0[0]) && isfinite(au->n0[1])) {
            // The transmitted pulse must repeat from pulse to pulse: the energy of the average over the average energy
            // is 1 for identical pulses. A lower value means mixed waveforms (a change during the measurement) or no
            // stable pulse in these samples; then the measurement starts over.
            double coherence = 1.0;
            for (int p = 0; p < 2; p++) {
                double e = 0.0;
                for (int n = 0; n < 2 * L; n++) {
                    e += au->acc[p][n] * au->acc[p][n];
                }
                coherence = MIN(coherence, e / ((double)au->pulses * MAX(au->energy[p], 1.0)));
            }
            if (coherence < 0.9) {
                if (ctx->warnings++ < 5) {
                    RKLog("%s Waveform '%s': the first %d samples do not repeat from pulse to pulse (%.2f). Measuring again ...\n",
                          ctx->name, au->name, L, coherence);
                }
                for (int p = 0; p < 2; p++) {
                    memset(au->acc[p], 0, (size_t)2 * L * sizeof(double));
                    au->energy[p] = 0.0;
                }
                au->pulses = 0;
            } else {
                au->degreesPerPulse = au->anglePulses ? (float)(au->angleSum / au->anglePulses) : 0.0f;
                au->state = IP_AUTO_BUILDING;
                start = true;
            }
        }
    }
    pthread_mutex_unlock(&ctx->mutex);
    if (start) {
        if (pthread_create(&au->tid, NULL, ipAutoBuilder, au)) {
            RKLog("%s Error. Unable to start the set-up of waveform '%s'.\n", ctx->name, au->name);
            pthread_mutex_lock(&ctx->mutex);
            au->state = IP_AUTO_REJECTED;
            pthread_mutex_unlock(&ctx->mutex);
        } else {
            au->threadStarted = true;
        }
    }
    return -1;
}

#pragma endregion

#pragma region Stage A

void RKIntrapulseProcessRay(RKMomentEngine *engine, const uint32_t io, RKMomentScratch *space, RKPulse **pulses, const uint16_t count) {
    RKIntrapulseEngine *ctx = (RKIntrapulseEngine *)engine->intrapulse;
    if (ctx == NULL || count < 4) {
        return;
    }
    pthread_mutex_lock(&ctx->mutex);
    if (ctx->detaching) {
        pthread_mutex_unlock(&ctx->mutex);
        return;
    }
    ctx->busy++;
    pthread_mutex_unlock(&ctx->mutex);

    RKIntrapulseRay *rec = ipClaim(ctx, io);
    const RKConfig *config = space->config;
    int mi = rec ? ipModelForConfig(ctx, config) : -1;
    IPAuto *au = NULL;
    if (rec && mi < 0 && ctx->params.automatic) {
        mi = ipAutoModel(ctx, config, pulses, count, &au);
    }
    const RKIntrapulseModel *model = mi >= 0 ? ctx->models[mi] : NULL;
    const RKIntrapulseFileHeader *h = model ? &model->header : NULL;
    const double t0 = ipNow();

    // Requirements: one PRT, the model's sampling rate, one filter origin
    if (model) {
        if ((config->prt[1] > 0.0f && fabsf(config->prt[1] - config->prt[0]) > 1.0e-7f) ||
            (config->waveform && fabs(config->waveform->fs - h->fs) > 1.0) || config->prt[0] <= 0.0f) {
            if (ctx->warnings++ < 5) {
                RKLog("%s Warning. Ray skipped: model '%s' needs fs = %.0f Hz and a single PRT.\n", ctx->name, h->name, h->fs);
            }
            model = NULL;
        }
    }
    if (model == NULL) {
        pthread_mutex_lock(&ctx->mutex);
        ctx->busy--;
        pthread_mutex_unlock(&ctx->mutex);
        return;
    }

    const int D = (int)h->D, D1 = (int)h->D1, N = (int)h->N, L = (int)h->L, OFF = (int)h->offset;
    const int M = count;
    const int stride = MAX(1, engine->radarDescription->pulseToRayRatio);
    const RKFilterAnchor *anchor = config->waveform ? &config->waveform->filterAnchors[0][0] : NULL;
    const int rawOffset = anchor ? (int)anchor->inputOrigin - (int)anchor->outputOrigin : 0;
    const int nGates = space->gateCount;
    const int rawCount = (int)(pulses[0]->header.gateCount + pulses[0]->header.pulseWidthSampleCount) - 1;
    const float va = 0.25f * engine->radarDescription->wavelength / config->prt[0];
    const float sign = h->velocitySign;
    const float rawKm = 1.0e-3f * 0.5f * 299792458.0f / h->fs;
    const int nj = rawCount - N + OFF >= h->qFull ? (rawCount - N + OFF - h->qFull) / h->fitStep + 1 : 0;
    if (nGates <= 0 || nj <= 0 || rawCount < IP_FAR_GATES + N) {
        pthread_mutex_lock(&ctx->mutex);
        ctx->busy--;
        pthread_mutex_unlock(&ctx->mutex);
        return;
    }
    ipRayReserve(rec, nj, nGates);
    rec->model = mi;
    rec->va = va;
    rec->pulseCount = M;
    rec->nGates = nGates;
    rec->stride = stride;
    rec->rawOffset = rawOffset;
    rec->nj = nj;
    rec->qFull = h->qFull;
    rec->fitStep = h->fitStep;
    rec->L = L;
    rec->rawKm = rawKm;

    // Per ray gate: SNR (dB), signal power, raw index
    float *snrH = rec->snr;
    for (int g = 0; g < nGates; g++) {
        const float s = space->SNR[0][g];
        snrH[g] = s > 0.0f ? 10.0f * log10f(s) : NAN;
    }
    #define IP_RAW(g)        ((g) * stride + rawOffset)
    #define IP_GATE(q)       (MIN(MAX((int)lrintf((float)((q) - rawOffset) / (float)stride), 0), nGates - 1))
    #define IP_SNRV(g)       (space->SNR[1][g] > 0.0f ? 10.0f * log10f(space->SNR[1][g]) : NAN)

    // H-V check (differential guide): median RhoHV over strong gates
    rec->qcBad = false;
    if (h->flags & RKIntrapulseModelFlagHVCheck) {
        float *buf = rec->vOuter;                                           // scratch use before the finisher needs it
        int n = 0;
        for (int g = 0; g < nGates; g++) {
            if (snrH[g] >= h->rhoSNR && IP_SNRV(g) >= h->rhoSNR && isfinite(space->RhoHV[g])) {
                buf[n++] = space->RhoHV[g];
            }
        }
        if (n >= h->rhoCount) {
            // median (partial selection is not worth it here)
            for (int a = 1; a < n; a++) {
                float v = buf[a];
                int b = a - 1;
                while (b >= 0 && buf[b] > v) {
                    buf[b + 1] = buf[b];
                    b--;
                }
                buf[b + 1] = v;
            }
            const float median = n % 2 ? buf[n / 2] : 0.5f * (buf[n / 2 - 1] + buf[n / 2]);
            rec->qcBad = median < h->rhoMin;
        }
    }

    // DC and raw noise from the far end of the record
    double dcr[2], dci[2];
    float noise[2];
    for (int p = 0; p < 2; p++) {
        double si = 0.0, sq = 0.0, s2 = 0.0;
        double seg[4] = {0.0, 0.0, 0.0, 0.0};
        for (int m = 0; m < M; m++) {
            const RKInt16C *X = RKGetInt16CDataFromPulse(pulses[m], p) + rawCount - IP_FAR_GATES;
            for (int n = 0; n < IP_FAR_GATES; n++) {
                si += X[n].i;
                sq += X[n].q;
                const double e = (double)X[n].i * X[n].i + (double)X[n].q * X[n].q;
                s2 += e;
                seg[n * 4 / IP_FAR_GATES] += e;
            }
        }
        const double n = (double)M * IP_FAR_GATES;
        dcr[p] = si / n;
        dci[p] = sq / n;
        const double dc2 = dcr[p] * dcr[p] + dci[p] * dci[p];
        double smin = seg[0];
        for (int k = 1; k < 4; k++) {
            smin = MIN(smin, seg[k]);
        }
        noise[p] = (float)(smin / (n / 4) - dc2);
        (void)s2;
    }
    float scale[2];
    if (au) {
        // Measured set-up: the raw noise follows the quietest far-range estimate (weather at the far end of the record
        // can only raise an estimate), with a slow release so that a change of the receiver is followed eventually
        pthread_mutex_lock(&ctx->mutex);
        for (int p = 0; p < 2; p++) {
            au->n0[p] = MIN(noise[p] > 0.0f ? (double)noise[p] : au->n0[p], au->n0[p] * 1.00001);
            scale[p] = 1.0f / sqrtf((float)au->n0[p]);
        }
        pthread_mutex_unlock(&ctx->mutex);
    } else {
        for (int p = 0; p < 2; p++) {
            const float n0 = ctx->params.noiseFromModel || !(noise[p] > 0.0f) ? h->N0[p] : noise[p];
            scale[p] = 1.0f / sqrtf(n0);
        }
    }
    if (ctx->params.noiseFromModel && au == NULL) {
        const float r0 = 10.0f * log10f(noise[0] / h->N0[0]), r1 = 10.0f * log10f(noise[1] / h->N0[1]);
        if ((fabsf(r0) > 1.5f || fabsf(r1) > 1.5f) && ctx->warnings < 5) {
            ctx->warnings++;
            RKLog("%s Warning. Far-range noise differs from the model by %+.1f / %+.1f dB (H / V).\n", ctx->name, r0, r1);
        }
    }

    // Decision gates: screens, PP velocity, near-range share
    const float half = h->heterogeneityHalfWidth;
    float *hlogJ = rec->refJ;                                               // scratch use before the outer decision
    for (int j = 0; j < nj; j++) {
        const int q = h->qFull + j * h->fitStep;
        const int gj = IP_GATE(q);
        rec->vppJ[j] = space->V[0][gj];
        rec->vipJ[j] = NAN;
        rec->fitJ[j] = 0;
        rec->decJ[j] = 0;
        // Gates whose echo [qg, qg + L) overlaps the window [a, b)
        const int a = q - OFF, b = a + N;
        int g0 = (int)ceilf((float)(a - L + 1 - rawOffset) / stride), g1 = (int)floorf((float)(b - 1 - rawOffset) / stride);
        g0 = MAX(g0, 0);
        g1 = MIN(g1, nGates - 1);
        double tot = 0.0, near = 0.0;
        for (int g = g0; g <= g1; g++) {
            const int qg = IP_RAW(g);
            if (qg < h->qMomentMin) {
                continue;
            }
            const float s = isfinite(snrH[g]) ? powf(10.0f, 0.1f * MIN(MAX(snrH[g], -20.0f), 80.0f)) : 0.0f;
            const int ov = MIN(qg + L, b) - MAX(qg, a);
            if (ov <= 0) {
                continue;
            }
            tot += (double)s * ov;
            if (qg < h->qFull) {
                near += (double)s * ov;
            }
        }
        rec->fnearJ[j] = (float)(near / MAX(tot, 1.0e-12));
        // Heterogeneity: triangular window mean of the signal power over the gate's power
        double pw = 0.0, sw = 0.0;
        const int k0 = MAX((int)ceilf((q - half - rawOffset) / stride), 0), k1 = MIN((int)floorf((q + half - rawOffset) / stride), nGates - 1);
        for (int g = k0; g <= k1; g++) {
            const float wgt = 1.0f - fabsf((float)(IP_RAW(g) - q)) / half;
            if (wgt <= 0.0f) {
                continue;
            }
            const float P = space->S[0][g] + space->S[1][g];
            pw += wgt * (isfinite(P) ? MAX(P, 0.0f) : 0.0f);
            sw += wgt;
        }
        const float Pg = space->S[0][gj] + space->S[1][gj];
        hlogJ[j] = 10.0f * log10f(MAX((float)(pw / MAX(sw, 1.0e-9)), 1.0e-12f) / MAX(isfinite(Pg) ? Pg : 0.0f, 1.0e-12f));
    }

    // Fits. The trace term uses the Cholesky factor of S (D x D, triangular): D^3 / 6 operations per candidate
    // whatever the pulse count. With fewer pulses than D, S is singular and a 1e-9 relative jitter is added.
    const bool triangular = true;
    const int cols = D;
    const int candidates = ((int)h->nv + 1) * (int)h->ns + 64;
    IPWork *w = ipWorkForThread(D, M, candidates);
    if (w->QnpModel != model) {
        for (int i = 0; i < D; i++) {
            for (int jj = 0; jj <= i; jj++) {
                w->Qnp[ipTri(i) + jj].re = model->Qn[i * D + jj].i;
                w->Qnp[ipTri(i) + jj].im = model->Qn[i * D + jj].q;
            }
        }
        w->QnpModel = model;
    }
    const float spreadExp = isfinite(ctx->params.spreadPulseExponent) ? ctx->params.spreadPulseExponent : h->spreadPulseExponent;
    const float spreadScale = powf(h->referencePulseCount / (float)M, spreadExp);
    const double gH = h->mfGain[0], gV = h->mfGain[1], gHVr = h->mfGain[2], gHVi = h->mfGain[3];
    const RKComplex *Qn = model->Qn;
    int nsrc = 0;
    uint32_t fits = 0;
    for (int j = 0; j < nj; j += MAX(1, (int)ctx->params.fitEvery)) {
        const int q = h->qFull + j * h->fitStep;
        const int gj = IP_GATE(q);
        if (!(snrH[gj] >= h->snrMin) || !(IP_SNRV(gj) >= h->snrMin)) {
            continue;
        }
        const int s0 = q - OFF;
        if (s0 < 0 || s0 + N > rawCount) {
            continue;
        }
        // Bank projections of every pulse: y_d = sum_n conj(G[n][d]) x[n], x = (raw - dc) / sqrt(N0)
        const int nvec = (int)model->bankVectors;
        typedef float ipv8 __attribute__((vector_size(32), aligned(32)));
        for (int m = 0; m < M; m++) {
            ipcx *y = w->Y + (size_t)m * D;
            for (int p = 0; p < 2; p++) {
                const RKInt16C *X = RKGetInt16CDataFromPulse(pulses[m], p) + s0;
                const ipv8 *Gr = (const ipv8 *)model->bankRe[p], *Gi = (const ipv8 *)model->bankIm[p];
                ipv8 ar[RKIntrapulseMaximumBank / 8], ai[RKIntrapulseMaximumBank / 8];
                for (int v = 0; v < nvec; v++) {
                    ar[v] = Gr[0] - Gr[0];
                    ai[v] = ar[v];
                }
                const float dr = (float)dcr[p], di = (float)dci[p], sc = scale[p];
                for (int n = 0; n < N; n++) {
                    const float xr = ((float)X[n].i - dr) * sc, xi = ((float)X[n].q - di) * sc;
                    const ipv8 *gr = Gr + (size_t)n * nvec, *gi = Gi + (size_t)n * nvec;
                    for (int v = 0; v < nvec; v++) {
                        ar[v] += gr[v] * xr + gi[v] * xi;
                        ai[v] += gr[v] * xi - gi[v] * xr;
                    }
                }
                for (int d = 0; d < D1; d++) {
                    y[p * D1 + d].re = ar[d / 8][d % 8];
                    y[p * D1 + d].im = ai[d / 8][d % 8];
                }
            }
        }
        // Sample covariance S = mean y y^H (double)
        for (int a = 0; a < D; a++) {
            for (int c = 0; c <= a; c++) {
                double sr = 0.0, si = 0.0;
                for (int m = 0; m < M; m++) {
                    const ipcx ya = w->Y[(size_t)m * D + a], yc = w->Y[(size_t)m * D + c];
                    sr += (double)ya.re * yc.re + (double)ya.im * yc.im;
                    si += (double)ya.im * yc.re - (double)ya.re * yc.im;
                }
                w->S[a * D + c].re = sr / M;
                w->S[a * D + c].im = si / M;
                w->S[c * D + a].re = sr / M;
                w->S[c * D + a].im = -si / M;
            }
        }
        // Lag-1 coherence and initial parameters from the matched-filter coordinates (0 and D1)
        double r1r = 0.0, r1i = 0.0;
        for (int m = 1; m < M; m++) {
            for (int c = 0; c < 2; c++) {
                const ipcx a = w->Y[(size_t)m * D + c * D1], b = w->Y[(size_t)(m - 1) * D + c * D1];
                r1r += (double)a.re * b.re + (double)a.im * b.im;
                r1i += (double)a.im * b.re - (double)a.re * b.im;
            }
        }
        const double SH = w->S[0].re - Qn[0].i;
        const double SV = w->S[D1 * D + D1].re - Qn[D1 * D + D1].i;
        const double cr = w->S[D1].re - Qn[D1].i, ci = w->S[D1].im - Qn[D1].q;
        const double coh1 = hypot(r1r, r1i) / ((M - 1) * MAX(SH + SV, 1.0e-9));
        const double gg = gHVr * gHVr + gHVi * gHVi;
        double p[IP_NP];
        p[0] = MAX(SH / gH, 1.0e-6);
        p[1] = MAX(SV / gV, 1.0e-6);
        p[2] = (cr * gHVr + ci * gHVi) / gg;                                // Re(CHV / gHV)
        p[3] = (ci * gHVr - cr * gHVi) / gg;                                // Im(CHV / gHV)
        p[4] = 1.0e-3 * sqrt(MAX(SH, 0.0) * MAX(SV, 0.0) / (gH * gV));
        const double cm = hypot(p[2], p[3]), lim = 0.999 * sqrt(p[0] * p[1]);
        if (cm > lim) {
            p[2] *= lim / cm;
            p[3] *= lim / cm;
        }
        // Factor of S
        if (triangular) {
            ipdx *A = w->gR;
            double tr = 0.0;
            for (int a = 0; a < D; a++) {
                tr += w->S[a * D + a].re;
            }
            memcpy(A, w->S, (size_t)D * D * sizeof(ipdx));
            for (int a = 0; a < D; a++) {
                A[a * D + a].re += 1.0e-9 * tr / D;
            }
            if (!ipCholeskyFull(A, D)) {
                continue;
            }
            for (int c = 0; c < D; c++) {
                for (int i = 0; i < D; i++) {
                    w->F[(size_t)c * D + i].re = i >= c ? (ipr)A[i * D + c].re : 0;
                    w->F[(size_t)c * D + i].im = i >= c ? (ipr)A[i * D + c].im : 0;
                }
            }
        } else {
            const ipr sm = (ipr)(1.0 / sqrt((double)M));
            for (int m = 0; m < M; m++) {
                for (int i = 0; i < D; i++) {
                    w->F[(size_t)m * D + i].re = w->Y[(size_t)m * D + i].re * sm;
                    w->F[(size_t)m * D + i].im = w->Y[(size_t)m * D + i].im * sm;
                }
            }
        }
        float vfree = NAN, sfree = NAN;
        rec->fitJ[j] |= IP_FIT_TRIED;
        fits++;
        if (!ipFit(model, &ctx->params, w->S, w->F, cols, triangular, p, w, &vfree, &sfree)) {
            continue;
        }
        rec->vipJ[j] = vfree;
        if (!(fabsf(vfree) < h->vipMax) || !(coh1 >= h->cohMin)) {
            continue;
        }
        rec->fitJ[j] |= IP_FIT_GOOD;
        // Range-overlap screen: strongest echo overlapping the window relative to the gate
        const int a = s0, b = s0 + N;
        int g0 = MAX((int)ceilf((float)(a - L + 1 - rawOffset) / stride), 0), g1 = MIN((int)floorf((float)(b - 1 - rawOffset) / stride), nGates - 1);
        float smax = -99.0f;
        for (int g = g0; g <= g1; g++) {
            if (IP_RAW(g) >= h->qMomentMin) {
                smax = MAX(smax, isfinite(snrH[g]) ? snrH[g] : -99.0f);
            }
        }
        const float own = isfinite(snrH[gj]) ? snrH[gj] : -99.0f;
        if (smax - own >= h->overlapDB || rec->qcBad || !isfinite(rec->vppJ[j]) || rec->fnearJ[j] > ctx->params.nearMax) {
            continue;
        }
        // Calibrated pseudo-likelihood over the candidates of the gate's own PP velocity (RadarKit sign)
        const int ib = ipBin(h->snrEdges, 5, isfinite(snrH[gj]) ? snrH[gj] : 10.0f);
        const int jb = ipBin(h->hetEdges, 4, isfinite(hlogJ[j]) ? hlogJ[j] : 0.0f);
        const float bias = h->bias[ib][jb], spread = h->spread[ib][jb] * spreadScale;
        const float vt = sign * (vfree - bias);
        float Lk[IP_K], lmax = -INFINITY;
        for (int k = 0; k < IP_K; k++) {
            const float x = (vt - (rec->vppJ[j] + 2.0f * va * (float)(k - IP_K0))) / spread;
            Lk[k] = -MIN(0.5f * x * x, h->pseudoClip);
            lmax = MAX(lmax, Lk[k]);
        }
        float *l = rec->srcL + (size_t)nsrc * IP_K;
        for (int k = 0; k < IP_K; k++) {
            l[k] = MAX(Lk[k] - lmax, -h->clip);
        }
        rec->srcJ[nsrc] = j;
        rec->srcV[nsrc] = rec->vppJ[j];
        rec->srcW[nsrc] = MIN(MAX((1.0f - rec->fnearJ[j]) / (1.0f - h->fNearFull), 0.0f), 1.0f);
        rec->fitJ[j] |= IP_FIT_SOURCE;
        nsrc++;
    }
    rec->nsrc = nsrc;
    rec->fitCount = fits;
    rec->sourceCount = nsrc;
    rec->fitSeconds = ipNow() - t0;
    rec->active = true;

    #undef IP_RAW
    #undef IP_GATE
    #undef IP_SNRV

    pthread_mutex_lock(&ctx->mutex);
    ctx->busy--;
    pthread_mutex_unlock(&ctx->mutex);
}

void RKIntrapulseRayDone(RKMomentEngine *engine, const uint32_t io, RKRay *ray) {
    RKIntrapulseEngine *ctx = (RKIntrapulseEngine *)engine->intrapulse;
    if (ctx == NULL) {
        ray->header.s |= RKRayStatusReady;
        return;
    }
    pthread_mutex_lock(&ctx->mutex);
    if (ctx->detaching) {
        pthread_mutex_unlock(&ctx->mutex);
        ray->header.s |= RKRayStatusReady;
        return;
    }
    ctx->busy++;
    pthread_mutex_unlock(&ctx->mutex);
    RKIntrapulseRay *rec = ipClaim(ctx, io);
    if (rec == NULL) {
        ray->header.s |= RKRayStatusReady;
    } else {
        const bool rhi = (ray->header.marker & RKMarkerScanTypeMask) == RKMarkerScanTypeRHI;
        rec->ray = ray;
        rec->configIndex = ray->header.configIndex;
        rec->marker = ray->header.marker;
        rec->startAngle = rhi ? ray->header.startElevation : ray->header.startAzimuth;
        rec->endAngle = rhi ? ray->header.endElevation : ray->header.endAzimuth;
        rec->angle = ipCenterAngle(rec->startAngle, rec->endAngle);
        if (!(ray->header.s & RKRayStatusProcessed)) {
            rec->active = false;
        }
        pthread_mutex_lock(&ctx->mutex);
        rec->doneTime = ipNow();
        ctx->lastDoneTime = rec->doneTime;
        rec->state = IP_RAY_DONE;
        pthread_mutex_unlock(&ctx->mutex);
    }
    pthread_mutex_lock(&ctx->mutex);
    ctx->busy--;
    pthread_mutex_unlock(&ctx->mutex);
}

#pragma endregion

#pragma region Stage B

static inline RKIntrapulseRay *ipRec(RKIntrapulseEngine *ctx, const uint64_t seq) {
    RKIntrapulseRay *rec = &ctx->rays[seq % RKIntrapulseRingDepth];
    return rec->seq == seq ? rec : NULL;
}

// True if ray b (after a, both done) starts a different sweep or configuration than a
static inline bool ipBreak(const RKIntrapulseRay *a, const RKIntrapulseRay *b) {
    return (b->marker & RKMarkerSweepBegin) || b->configIndex != a->configIndex || b->model != a->model || b->active != a->active;
}

// Collect the rays around seq (same sweep, done or later stage, within maxAngle). Returns the count.
static int ipNeighbors(RKIntrapulseEngine *ctx, const uint64_t seq, const float maxAngle, const int minState,
                       RKIntrapulseRay **out, float *dangle, const int capacity) {
    RKIntrapulseRay *r = ipRec(ctx, seq);
    int n = 0;
    out[n] = r;
    dangle[n++] = 0.0f;
    // Backward
    RKIntrapulseRay *prev = r;
    for (uint64_t s = seq; s > 0 && seq - s < RKIntrapulseKeepBehind - 1 && n < capacity; s--) {
        if (prev->marker & RKMarkerSweepBegin) {
            break;
        }
        RKIntrapulseRay *b = ipRec(ctx, s - 1);
        if (b == NULL || b->state < IP_RAY_DONE || ipBreak(b, prev)) {
            break;
        }
        const float d = ipAngleDifference(b->angle, r->angle);
        if (d > maxAngle) {
            break;
        }
        out[n] = b;
        dangle[n++] = d;
        prev = b;
    }
    // Forward
    prev = r;
    for (uint64_t s = seq + 1; s < seq + RKIntrapulseRingDepth / 2 && n < capacity; s++) {
        RKIntrapulseRay *f = ipRec(ctx, s);
        if (f == NULL || f->state < minState || ipBreak(prev, f)) {
            break;
        }
        const float d = ipAngleDifference(f->angle, r->angle);
        if (d > maxAngle) {
            break;
        }
        out[n] = f;
        dangle[n++] = d;
        prev = f;
    }
    return n;
}

// True when the rays after seq cover maxAngle (or the sweep ended) with at least minState
static bool ipLookaheadReady(RKIntrapulseEngine *ctx, const uint64_t seq, const float maxAngle, const int minState, const bool flush) {
    RKIntrapulseRay *r = ipRec(ctx, seq), *prev = r;
    for (uint64_t s = seq + 1; s < seq + RKIntrapulseRingDepth - RKIntrapulseKeepBehind; s++) {
        RKIntrapulseRay *f = ipRec(ctx, s);
        if (f == NULL || f->state < IP_RAY_DONE) {
            return flush;
        }
        if (ipBreak(prev, f) || ipAngleDifference(f->angle, r->angle) > maxAngle) {
            return true;
        }
        if (f->state < minState) {
            return flush;
        }
        prev = f;
    }
    return true;
}

// Gaussian weights of the pooling footprint: per neighbor ray (angle) and per decision-gate offset (range)
static int ipPoolWeights(const float *dangle, const int count, const float sigmaAz, const float maxAz, const float sigmaR,
                         const float maxR, const float stepKm, double *wa, double *wr) {
    for (int r = 0; r < count; r++) {
        wa[r] = dangle[r] > maxAz ? 0.0 : exp(-0.5 * (dangle[r] / sigmaAz) * (dangle[r] / sigmaAz));
    }
    const int agt = MIN((int)floorf(maxR / stepKm + 1.0e-4f), 255);
    for (int d = 0; d <= agt; d++) {
        const double dr = (double)d * stepKm;
        wr[d] = exp(-0.5 * (dr / sigmaR) * (dr / sigmaR));
    }
    return agt;
}

// Pooled interval decision of one decision gate (poolx.pool); returns the decided velocity or NAN
static float ipPool(const RKIntrapulseModel *model, RKIntrapulseRay **nb, const double *wa, const int count, const int j,
                    const float vt, const float va, const int agt, const double *wr) {
    const RKIntrapulseFileHeader *h = &model->header;
    double tot[IP_K] = {0.0}, wsum = 0.0;
    for (int r = 0; r < count; r++) {
        const RKIntrapulseRay *s = nb[r];
        if (wa[r] == 0.0 || !s->active || s->nsrc == 0) {
            continue;
        }
        // sources are in increasing decision gate order
        int lo = 0, hi = s->nsrc;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (s->srcJ[mid] < j - agt) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        for (int n = lo; n < s->nsrc && s->srcJ[n] <= j + agt; n++) {
            const double w = wa[r] * wr[abs(s->srcJ[n] - j)] * s->srcW[n];
            const float *l = s->srcL + (size_t)n * IP_K;
            for (int k = 0; k < IP_K; k++) {
                const float vk = vt + 2.0f * va * (float)(k - IP_K0);
                const float kn = rintf((vk - s->srcV[n]) / (2.0f * va));
                const float val = fabsf(kn) <= IP_K0 ? l[(int)kn + IP_K0] : -h->clip;
                tot[k] += w * val;
            }
            wsum += w;
        }
    }
    if (!(wsum > 0.0)) {
        return NAN;
    }
    int kp = 0;
    for (int k = 1; k < IP_K; k++) {
        if (tot[k] > tot[kp]) {
            kp = k;
        }
    }
    return vt + 2.0f * va * (float)(kp - IP_K0);
}

static void ipOuterDecision(RKIntrapulseEngine *ctx, const uint64_t seq) {
    RKIntrapulseRay *r = ipRec(ctx, seq);
    if (!r->active) {
        return;
    }
    const RKIntrapulseModel *model = ctx->models[r->model];
    const RKIntrapulseFileHeader *h = &model->header;
    RKIntrapulseRay *nb[RKIntrapulseRingDepth];
    float dangle[RKIntrapulseRingDepth];
    const int count = ipNeighbors(ctx, seq, MAX(h->maxAz, h->maxAzWide), IP_RAY_DONE, nb, dangle, RKIntrapulseRingDepth);
    const float stepKm = r->fitStep * r->rawKm;
    const float va = r->va;
    const float targetSNR = isnan(ctx->params.targetSNR) ? h->snrMin : ctx->params.targetSNR;
    double wa[RKIntrapulseRingDepth], waWide[RKIntrapulseRingDepth], wr[256], wrWide[256];
    const int agt = ipPoolWeights(dangle, count, h->sigmaAz, h->maxAz, h->sigmaRange, h->maxRange, stepKm, wa, wr);
    const int agtWide = ipPoolWeights(dangle, count, h->sigmaAzWide, h->maxAzWide, h->sigmaRangeWide, h->maxRangeWide, stepKm, waWide, wrWide);
    for (int j = 0; j < r->nj; j++) {
        r->refJ[j] = NAN;
        const float vt = r->vppJ[j];
        if (!isfinite(vt)) {
            continue;
        }
        float v = ipPool(model, nb, wa, count, j, vt, va, agt, wr);
        if (isfinite(v)) {
            r->decJ[j] |= (r->fitJ[j] & IP_FIT_SOURCE) ? IP_DEC_OWN : IP_DEC_POOLED;
        } else {
            v = ipPool(model, nb, waWide, count, j, vt, va, agtWide, wrWide);
            if (isfinite(v)) {
                r->decJ[j] |= IP_DEC_WIDE;
            }
        }
        r->refJ[j] = v;
    }
    // Ray gates: inner flag and the decision of the nearest decision gate (within 3 raw samples)
    const RKRay *ray = r->ray;
    const float *V = RKGetFloatDataFromRay((RKRay *)ray, RKProductIndexV);
    const int nGates = MIN(r->nGates, ray->header.gateCount);
    for (int g = 0; g < nGates; g++) {
        const int q = g * r->stride + r->rawOffset;
        r->vPP[g] = V[g];
        r->vOuter[g] = NAN;
        if (q < r->qFull) {
            r->inner[g] = 1;
            continue;
        }
        const int j = MIN((int)lrintf((float)(q - r->qFull) / r->fitStep), r->nj - 1);
        r->inner[g] = r->fnearJ[j] >= ctx->params.nearInner;
        if (r->inner[g] || abs(r->qFull + j * r->fitStep - q) > 3) {
            continue;
        }
        if (isfinite(V[g]) && r->snr[g] >= targetSNR && isfinite(r->refJ[j])) {
            r->vOuter[g] = V[g] + 2.0f * va * rintf((r->refJ[j] - V[g]) / (2.0f * va));
        }
    }
    for (int g = nGates; g < r->nGates; g++) {
        r->inner[g] = 0;
        r->vOuter[g] = NAN;
        r->vPP[g] = NAN;
    }
}

// Consensus fill of the gates without a usable window (inner_fill.consensus2d) around ray seq; commits ray seq
static void ipInnerFill(RKIntrapulseEngine *ctx, const uint64_t seq) {
    RKIntrapulseRay *r = ipRec(ctx, seq);
    const int nGatesR = r->nGates;
    for (int g = 0; g < nGatesR; g++) {
        r->vFinal[g] = r->vOuter[g];
    }
    if (!r->active) {
        return;
    }
    const RKIntrapulseFileHeader *h = &ctx->models[r->model]->header;
    RKIntrapulseRay *nb[RKIntrapulseRingDepth];
    float dangle[RKIntrapulseRingDepth];
    int count = ipNeighbors(ctx, seq, MAX(ctx->params.innerWindow, h->innerHalfAz), IP_RAY_OUTER, nb, dangle, RKIntrapulseRingDepth);
    // Order the window by sequence
    for (int a = 1; a < count; a++) {
        RKIntrapulseRay *x = nb[a];
        float d = dangle[a];
        int b = a - 1;
        while (b >= 0 && nb[b]->seq > x->seq) {
            nb[b + 1] = nb[b];
            dangle[b + 1] = dangle[b];
            b--;
        }
        nb[b + 1] = x;
        dangle[b + 1] = d;
    }
    const int ng = (int)lrintf(h->innerHalfRange / (r->stride * r->rawKm));
    const float va = r->va;
    const float targetSNR = isnan(ctx->params.targetSNR) ? h->snrMin : ctx->params.targetSNR;
    const float fillSNR = isnan(ctx->params.fillSNR) ? h->snrMin : ctx->params.fillSNR;
    // Working values: every ray of the window starts from its outer decisions (the fills of rays already published
    // are not reused, so that an interval error cannot travel from ray to ray along the scan); only ray seq is committed.
    float *val[RKIntrapulseRingDepth];
    float *Vg[RKIntrapulseRingDepth];
    uint8_t *cand[RKIntrapulseRingDepth];
    int nG[RKIntrapulseRingDepth];
    bool any = false;
    for (int w = 0; w < count; w++) {
        RKIntrapulseRay *x = nb[w];
        nG[w] = MIN(x->nGates, x->ray->header.gateCount);
        val[w] = (float *)malloc((size_t)MAX(nG[w], 1) * sizeof(float));
        cand[w] = (uint8_t *)calloc((size_t)MAX(nG[w], 1), sizeof(uint8_t));
        Vg[w] = RKGetFloatDataFromRay(x->ray, RKProductIndexV);
        // The V product of a published ray already holds its final velocities; candidates need the pulse-pair values
        Vg[w] = x->state == IP_RAY_FINAL ? x->vPP : Vg[w];
        for (int g = 0; g < nG[w]; g++) {
            // Weak gates neither vote nor pass a decision on; they are assigned last (below)
            const bool strong = x->active && x->snr[g] >= fillSNR;
            val[w][g] = strong ? x->vOuter[g] : NAN;
            if (x->active && x->inner[g] && isfinite(Vg[w][g]) && strong && x->snr[g] >= targetSNR && !isfinite(val[w][g])) {
                cand[w][g] = 1;
                any = true;
            }
        }
    }
    if (any) {
        // Rays within innerHalfAz of each window ray
        int *nbrCount = (int *)calloc(count, sizeof(int)), *nbr = (int *)malloc((size_t)count * count * sizeof(int));
        for (int w = 0; w < count; w++) {
            for (int u = 0; u < count; u++) {
                if (ipAngleDifference(nb[u]->angle, nb[w]->angle) <= h->innerHalfAz) {
                    nbr[w * count + nbrCount[w]++] = u;
                }
            }
        }
        // Jacobi iterations; a candidate is re-evaluated only when a gate in its neighborhood changed (same result as
        // evaluating every candidate every iteration, at a fraction of the cost)
        uint8_t *dirty[RKIntrapulseRingDepth];
        for (int w = 0; w < count; w++) {
            dirty[w] = (uint8_t *)malloc((size_t)MAX(nG[w], 1));
        }
        int upCap = 4096, nup = 0;
        int *upW = (int *)malloc(sizeof(int) * upCap), *upG = (int *)malloc(sizeof(int) * upCap);
        float *upV = (float *)malloc(sizeof(float) * upCap);
        for (int stage = 0; stage < (ctx->params.innerMajority ? 2 : 1); stage++) {
            const float frac = h->innerFraction[stage];
            for (int w = 0; w < count; w++) {
                memcpy(dirty[w], cand[w], (size_t)nG[w]);
            }
            for (int it = 0; it < h->innerIterations; it++) {
                nup = 0;
                for (int w = 0; w < count; w++) {
                    for (int g = 0; g < nG[w]; g++) {
                        if (!dirty[w][g] || isfinite(val[w][g])) {
                            continue;
                        }
                        dirty[w][g] = 0;
                        int hist[9] = {0}, n = 0;
                        for (int a = 0; a < nbrCount[w]; a++) {
                            const int u = nbr[w * count + a];
                            const float *vu = val[u];
                            for (int e = MAX(g - ng, 0); e <= MIN(g + ng, nG[u] - 1); e++) {
                                if ((u == w && e == g) || !isfinite(vu[e])) {
                                    continue;
                                }
                                n++;
                                const int k = (int)rintf((vu[e] - Vg[w][g]) / (2.0f * va));
                                if (k >= -4 && k <= 4) {
                                    hist[k + 4]++;
                                }
                            }
                        }
                        if (n < h->innerMinCount) {
                            continue;
                        }
                        int best = -1;
                        float share = 0.0f;
                        for (int k = 0; k < 9; k++) {
                            const float sh = (float)hist[k] / (float)n;
                            if (sh > share) {
                                share = sh;
                                best = k;
                            }
                        }
                        if (best >= 0 && share >= frac) {
                            if (nup >= upCap) {
                                upCap *= 2;
                                upW = realloc(upW, sizeof(int) * upCap);
                                upG = realloc(upG, sizeof(int) * upCap);
                                upV = realloc(upV, sizeof(float) * upCap);
                            }
                            upW[nup] = w;
                            upG[nup] = g;
                            upV[nup] = Vg[w][g] + 2.0f * va * (float)(best - 4);
                            nup++;
                        }
                    }
                }
                if (nup == 0) {
                    break;
                }
                for (int a = 0; a < nup; a++) {
                    const int w = upW[a], g = upG[a];
                    val[w][g] = upV[a];
                    for (int b = 0; b < nbrCount[w]; b++) {
                        const int u = nbr[w * count + b];
                        for (int e = MAX(g - ng, 0); e <= MIN(g + ng, nG[u] - 1); e++) {
                            dirty[u][e] |= cand[u][e];
                        }
                    }
                }
            }
        }
        free(upW);
        free(upG);
        free(upV);
        for (int w = 0; w < count; w++) {
            free(dirty[w]);
        }
        free(nbr);
        free(nbrCount);
    }
    for (int w = 0; w < count; w++) {
        if (nb[w] != r) {
            continue;
        }
        // Rays within innerHalfAz of this ray
        int nbrR[RKIntrapulseRingDepth], nbrRCount = 0;
        for (int u = 0; u < count; u++) {
            if (ipAngleDifference(nb[u]->angle, r->angle) <= h->innerHalfAz) {
                nbrR[nbrRCount++] = u;
            }
        }
        for (int g = 0; g < nG[w]; g++) {
            if (r->snr[g] >= fillSNR) {
                r->vFinal[g] = val[w][g];
                continue;
            }
            // Weak gate: outside the fill region it keeps its pooled decision; inside, it takes the majority interval
            // of the decided gates around it and passes nothing on
            r->vFinal[g] = r->vOuter[g];
            if (!r->inner[g] || !isfinite(Vg[w][g]) || !(r->snr[g] >= targetSNR)) {
                continue;
            }
            int hist[9] = {0}, n = 0;
            for (int a = 0; a < nbrRCount; a++) {
                const int u = nbrR[a];
                const float *vu = val[u];
                for (int e = MAX(g - ng, 0); e <= MIN(g + ng, nG[u] - 1); e++) {
                    if (!isfinite(vu[e])) {
                        continue;
                    }
                    n++;
                    const int k = (int)rintf((vu[e] - Vg[w][g]) / (2.0f * va));
                    if (k >= -4 && k <= 4) {
                        hist[k + 4]++;
                    }
                }
            }
            if (n < h->innerMinCount) {
                continue;
            }
            int best = 4;
            for (int k = 0; k < 9; k++) {
                if (hist[k] > hist[best]) {
                    best = k;
                }
            }
            if ((float)hist[best] >= h->innerFraction[1] * (float)n) {
                r->vFinal[g] = Vg[w][g] + 2.0f * va * (float)(best - 4);
            }
        }
    }
    for (int w = 0; w < count; w++) {
        free(val[w]);
        free(cand[w]);
    }
}

static void ipWriteRay(RKIntrapulseEngine *ctx, RKIntrapulseRay *r) {
    RKRay *ray = r->ray;
    float *V = RKGetFloatDataFromRay(ray, RKProductIndexV);
    uint8_t *u = RKGetUInt8DataFromRay(ray, RKProductIndexV);
    const int nGates = MIN(r->nGates, ray->header.gateCount);
    float *vpp = NULL;
    if (ctx->diagnostic) {
        vpp = (float *)malloc(sizeof(float) * MAX(nGates, 1));
        memcpy(vpp, V, sizeof(float) * nGates);
    }
    uint64_t good = 0, decided = 0, changed = 0, inner = 0, wide = 0;
    if (r->active) {
        const float snrMin = isnan(ctx->params.targetSNR) ? ctx->models[r->model]->header.snrMin : ctx->params.targetSNR;
        for (int g = 0; g < nGates; g++) {
            if (!isfinite(V[g])) {
                continue;
            }
            good += r->snr[g] >= snrMin;
            if (!isfinite(r->vFinal[g])) {
                continue;
            }
            decided++;
            inner += r->inner[g];
            if (fabsf(r->vFinal[g] - V[g]) > 0.5f * r->va) {
                changed++;
            }
            V[g] = r->vFinal[g];
            // Same 8-bit mapping as makeRayFromScratch (RKV2LHMAC)
            u[g] = (uint8_t)(MIN(MAX(V[g], -32.0f), 31.75f) * 4.0f + 128.0f);
        }
        for (int j = 0; j < r->nj; j++) {
            wide += (r->decJ[j] & IP_DEC_WIDE) != 0;
        }
    }
    if (ctx->diagnostic) {
        // One record per ray: header, then decision-gate and ray-gate arrays (validation only)
        uint32_t hdr[16] = {0};
        hdr[0] = 0x52504B49;                                                // 'IKPR'
        hdr[1] = r->rayIndex;
        hdr[2] = (uint32_t)r->seq;
        hdr[3] = (uint32_t)nGates;
        hdr[4] = (uint32_t)(r->active ? r->nj : 0);
        hdr[5] = r->pulseCount;
        hdr[6] = (uint32_t)r->qFull;
        hdr[7] = (uint32_t)r->fitStep;
        hdr[8] = (uint32_t)r->stride;
        hdr[9] = (uint32_t)r->rawOffset;
        hdr[10] = r->active;
        hdr[11] = r->qcBad;
        float fh[8] = {r->startAngle, r->endAngle, r->angle, r->va, (float)r->fitSeconds, (float)r->fitCount, (float)r->nsrc, 0.0f};
        fwrite(hdr, sizeof(hdr), 1, ctx->diagnostic);
        fwrite(fh, sizeof(fh), 1, ctx->diagnostic);
        const int nj = (int)hdr[4];
        if (nj > 0) {
            fwrite(r->vipJ, sizeof(float), nj, ctx->diagnostic);
            fwrite(r->vppJ, sizeof(float), nj, ctx->diagnostic);
            fwrite(r->refJ, sizeof(float), nj, ctx->diagnostic);
            fwrite(r->fnearJ, sizeof(float), nj, ctx->diagnostic);
            fwrite(r->fitJ, sizeof(uint8_t), nj, ctx->diagnostic);
            fwrite(r->decJ, sizeof(uint8_t), nj, ctx->diagnostic);
        }
        fwrite(vpp, sizeof(float), nGates, ctx->diagnostic);
        fwrite(V, sizeof(float), nGates, ctx->diagnostic);
        if (r->active) {
            fwrite(r->snr, sizeof(float), nGates, ctx->diagnostic);
            fwrite(r->inner, sizeof(uint8_t), nGates, ctx->diagnostic);
        }
        free(vpp);
    }
    pthread_mutex_lock(&ctx->mutex);
    ctx->rayCount++;
    ctx->activeRayCount += r->active;
    ctx->fitCount += r->fitCount;
    ctx->sourceCount += r->sourceCount;
    ctx->fitSeconds += r->fitSeconds;
    ctx->gateCount += good;
    ctx->decidedGateCount += decided;
    ctx->changedGateCount += changed;
    ctx->innerGateCount += inner;
    ctx->wideGateCount += wide;
    pthread_mutex_unlock(&ctx->mutex);
}

static void *ipFinisher(void *in) {
    RKIntrapulseEngine *ctx = (RKIntrapulseEngine *)in;
    RKMomentEngine *engine = ctx->engine;
    const uint32_t depth = engine->radarDescription->rayBufferDepth;
    RKLog("%s Started.   ring = %d rays\n", ctx->name, RKIntrapulseRingDepth);
    while (ctx->wantActive) {
        bool progress = false;
        if (ctx->resetRequest) {
            // The moment engine was stopped and its ray index restarts: forget every ray in progress
            pthread_mutex_lock(&ctx->mutex);
            for (int k = 0; k < RKIntrapulseRingDepth; k++) {
                ctx->rays[k].state = IP_RAY_EMPTY;
                ctx->rays[k].seq = UINT64_MAX;
            }
            ctx->finSeq = (ctx->finSeq / RKIntrapulseRingDepth + 2) * RKIntrapulseRingDepth;
            ctx->outSeq = ctx->finSeq;
            ctx->finIdx = *engine->rayIndex;
            ctx->lastDoneTime = 0.0;
            ctx->resetRequest = false;
            pthread_mutex_unlock(&ctx->mutex);
            continue;
        }
        const bool flush = ctx->detaching || !(engine->state & RKEngineStateWantActive) ||
                           (ctx->lastDoneTime > 0.0 && ipNow() - ctx->lastDoneTime > ctx->params.lookaheadTimeout);
        // Outer decision of the next ray
        pthread_mutex_lock(&ctx->mutex);
        RKIntrapulseRay *r = ipRec(ctx, ctx->outSeq);
        uint64_t seq = ctx->outSeq;
        bool doOuter = false;
        if (r && r->state == IP_RAY_DONE) {
            const RKIntrapulseFileHeader *h = r->active ? &ctx->models[r->model]->header : NULL;
            doOuter = h == NULL || ipLookaheadReady(ctx, seq, MAX(h->maxAz, h->maxAzWide), IP_RAY_DONE, flush);
        }
        pthread_mutex_unlock(&ctx->mutex);
        if (doOuter) {
            const double t0 = ipNow();
            ipOuterDecision(ctx, seq);
            ctx->finisherSeconds += ipNow() - t0;
            pthread_mutex_lock(&ctx->mutex);
            r->state = IP_RAY_OUTER;
            ctx->outSeq++;
            pthread_mutex_unlock(&ctx->mutex);
            progress = true;
        }
        // Inner fill, write and publish the next ray
        pthread_mutex_lock(&ctx->mutex);
        seq = ctx->finSeq;
        r = ipRec(ctx, seq);
        bool doFinal = false, skip = false;
        if (r && r->state == IP_RAY_OUTER) {
            const RKIntrapulseFileHeader *h = r->active ? &ctx->models[r->model]->header : NULL;
            doFinal = h == NULL || ipLookaheadReady(ctx, seq, MAX(ctx->params.innerWindow, h->innerHalfAz), IP_RAY_OUTER, flush);
        } else if (r == NULL || r->state == IP_RAY_EMPTY) {
            // Not claimed: published by the moment engine itself (attached or detached in between)
            RKRay *ray = RKGetRayFromBuffer(engine->rayBuffer, ctx->finIdx);
            skip = (ray->header.s & RKRayStatusReady) != 0;
        }
        pthread_mutex_unlock(&ctx->mutex);
        if (doFinal) {
            const double t0 = ipNow();
            ipInnerFill(ctx, seq);
            ipWriteRay(ctx, r);
            ctx->finisherSeconds += ipNow() - t0;
            pthread_mutex_lock(&ctx->mutex);
            r->state = IP_RAY_FINAL;
            r->ray->header.s |= RKRayStatusReady;
            ctx->finSeq++;
            ctx->finIdx = RKNextModuloS(ctx->finIdx, depth);
            pthread_mutex_unlock(&ctx->mutex);
            progress = true;
        } else if (skip) {
            pthread_mutex_lock(&ctx->mutex);
            if (ctx->outSeq == ctx->finSeq) {
                ctx->outSeq++;
            }
            ctx->finSeq++;
            ctx->finIdx = RKNextModuloS(ctx->finIdx, depth);
            pthread_mutex_unlock(&ctx->mutex);
            progress = true;
        }
        if (!progress) {
            if (ctx->detaching && ctx->busy == 0) {
                // Everything handed to the finisher has been published
                RKIntrapulseRay *n = ipRec(ctx, ctx->finSeq);
                if (n == NULL || n->state < IP_RAY_DONE) {
                    break;
                }
            }
            usleep(500);
        }
    }
    RKLog("%s Stopped.\n", ctx->name);
    return NULL;
}

#pragma endregion

#pragma region Life Cycle

RKIntrapulseEngine *RKIntrapulseAttach(RKMomentEngine *engine, const RKIntrapulseParameters *params) {
    if (engine->intrapulse) {
        return (RKIntrapulseEngine *)engine->intrapulse;
    }
    RKIntrapulseEngine *ctx = (RKIntrapulseEngine *)calloc(1, sizeof(RKIntrapulseEngine));
    snprintf(ctx->name, sizeof(ctx->name), "%s<IntrapulseVelocity>%s",
             rkGlobalParameters.showColor ? RKGetBackgroundColorOfIndex(RKEngineColorMomentEngine) : "",
             rkGlobalParameters.showColor ? RKNoColor : "");
    ctx->engine = engine;
    if (params) {
        ctx->params = *params;
    } else {
        RKIntrapulseParametersDefault(&ctx->params);
    }
    ctx->rays = (RKIntrapulseRay *)calloc(RKIntrapulseRingDepth, sizeof(RKIntrapulseRay));
    pthread_mutex_init(&ctx->mutex, NULL);
    ctx->finIdx = *engine->rayIndex;
    ctx->finSeq = RKIntrapulseRingDepth;                                    // start at one full ring so that seq - 1 is valid
    ctx->outSeq = ctx->finSeq;
    if (ctx->params.diagnosticFile[0]) {
        ctx->diagnostic = fopen(ctx->params.diagnosticFile, "wb");
        if (ctx->diagnostic == NULL) {
            RKLog("%s Warning. Unable to open %s\n", ctx->name, ctx->params.diagnosticFile);
        }
    }
    ctx->wantActive = true;
    if (pthread_create(&ctx->tidFinisher, NULL, ipFinisher, ctx)) {
        RKLog("%s Error. Unable to start the finisher.\n", ctx->name);
        free(ctx->rays);
        free(ctx);
        return NULL;
    }
    RKLog("%s On (%s). Waveforms are set up from their measured pulse; those without intrapulse information are left unchanged.\n",
          ctx->name, engine->name);
    engine->intrapulse = ctx;
    return ctx;
}

int RKIntrapulseAddModel(RKIntrapulseEngine *ctx, RKIntrapulseModel *model) {
    if (ctx == NULL || model == NULL) {
        return RKResultFailedToSetWaveform;
    }
    pthread_mutex_lock(&ctx->mutex);
    if (ctx->modelCount >= RKIntrapulseMaximumModelCount) {
        pthread_mutex_unlock(&ctx->mutex);
        RKLog("%s Error. Too many models.\n", ctx->name);
        return RKResultTooBig;
    }
    ctx->models[ctx->modelCount++] = model;
    pthread_mutex_unlock(&ctx->mutex);
    RKIntrapulseModelSummary(model);
    return RKResultSuccess;
}

void RKIntrapulseShowStatistics(RKIntrapulseEngine *ctx) {
    if (ctx == NULL) {
        return;
    }
    for (int k = 0; k < ctx->autoCount; k++) {
        const IPAuto *au = &ctx->autos[k];
        if (au->state == IP_AUTO_READY) {
            RKLog("%s Waveform '%s' (%d samples): intrapulse velocity applied. Predicted SD %.1f / %.1f m/s.\n",
                  ctx->name, au->name, au->L, au->report[0], au->report[1]);
        } else {
            RKLog("%s Waveform '%s' (%d samples): %s.\n", ctx->name, au->name, au->L,
                  au->state == IP_AUTO_REJECTED ? "no intrapulse information, left unchanged" : "not enough pulses to measure it");
        }
    }
    RKLog("%s rays %s (with model %s)   fits %s (%.2f ms/ray worker time)   sources %s   finisher %.2f ms/ray\n", ctx->name,
          RKUIntegerToCommaStyleString(ctx->rayCount), RKUIntegerToCommaStyleString(ctx->activeRayCount),
          RKUIntegerToCommaStyleString(ctx->fitCount), ctx->activeRayCount ? 1.0e3 * ctx->fitSeconds / ctx->activeRayCount : 0.0,
          RKUIntegerToCommaStyleString(ctx->sourceCount), ctx->rayCount ? 1.0e3 * ctx->finisherSeconds / ctx->rayCount : 0.0);
    RKLog(">%s gates %s   decided %.2f %%   changed interval %.2f %%   inner fill %s\n", ctx->name,
          RKUIntegerToCommaStyleString(ctx->gateCount),
          ctx->gateCount ? 100.0 * ctx->decidedGateCount / ctx->gateCount : 0.0,
          ctx->gateCount ? 100.0 * ctx->changedGateCount / ctx->gateCount : 0.0,
          RKUIntegerToCommaStyleString(ctx->innerGateCount));
}

int RKIntrapulseDetach(RKMomentEngine *engine) {
    RKIntrapulseEngine *ctx = (RKIntrapulseEngine *)engine->intrapulse;
    if (ctx == NULL) {
        return RKResultSuccess;
    }
    pthread_mutex_lock(&ctx->mutex);
    ctx->detaching = true;
    pthread_mutex_unlock(&ctx->mutex);
    engine->intrapulse = NULL;
    usleep(100000);
    while (ctx->busy > 0) {
        usleep(1000);
    }
    pthread_join(ctx->tidFinisher, NULL);
    ctx->wantActive = false;
    for (int k = 0; k < ctx->autoCount; k++) {
        if (ctx->autos[k].threadStarted) {
            pthread_join(ctx->autos[k].tid, NULL);
        }
        free(ctx->autos[k].acc[0]);
        free(ctx->autos[k].acc[1]);
    }
    RKIntrapulseShowStatistics(ctx);
    if (ctx->diagnostic) {
        fclose(ctx->diagnostic);
    }
    for (int k = 0; k < RKIntrapulseRingDepth; k++) {
        ipRayFree(&ctx->rays[k]);
    }
    free(ctx->rays);
    for (int k = 0; k < ctx->modelCount; k++) {
        RKIntrapulseModelFree(ctx->models[k]);
    }
    pthread_mutex_destroy(&ctx->mutex);
    free(ctx);
    return RKResultSuccess;
}

void RKIntrapulseReset(RKMomentEngine *engine) {
    RKIntrapulseEngine *ctx = (RKIntrapulseEngine *)engine->intrapulse;
    if (ctx == NULL) {
        return;
    }
    pthread_mutex_lock(&ctx->mutex);
    ctx->resetRequest = true;
    pthread_mutex_unlock(&ctx->mutex);
    for (int k = 0; k < 2000 && ctx->resetRequest; k++) {
        usleep(1000);
    }
}

int RKSetIntrapulseVelocity(RKRadar *radar, const bool enabled) {
    if (radar->momentEngine == NULL) {
        RKLog("Error. No moment engine.\n");
        return RKResultNoMomentEngine;
    }
    if (!enabled) {
        return RKIntrapulseDetach(radar->momentEngine);
    }
    return RKIntrapulseAttach(radar->momentEngine, NULL) ? RKResultSuccess : RKResultFailedToSetWaveform;
}

#pragma endregion
