//
//  RKIntrapulse.h
//  RadarKit
//
//  Intrapulse-guided velocity estimation for pulse-compression waveforms that transmit the same
//  frequency twice within the pulse (differential-guide or repeated-burst designs).
//
//  For each ray, a coarse but unambiguous velocity is fitted from the fast time of every pulse
//  (profile maximum likelihood of the same-pulse covariance). The intrapulse velocities are pooled
//  over neighboring rays and range gates to select the Nyquist interval of the pulse-pair velocity,
//  which is then changed only by an exact multiple of 2 va. Gates without a usable fast-time window
//  (inside the transmitter leakage, or windows dominated by near-range echo) take their interval
//  from a 2-D consensus of their already-decided neighbors.
//
//  Nothing has to be prepared for a waveform. The module measures the transmitted pulse in the raw
//  samples of the radar (the first samples of every pulse), builds its receive filters and its
//  covariance model from that measurement, and predicts how precise the intrapulse velocity of the
//  waveform is. Waveforms that carry no usable intrapulse information (any ordinary pulse) are left
//  alone: their rays are published unchanged. This takes a few seconds the first time a waveform is
//  met; the result is kept while the module is on.
//
//  On / off: RKSetIntrapulseVelocity(radar, true / false), or the DSP command 'di 1' / 'di 0'.
//  RKGoLive() turns it on (RKIntrapulseDefaultOn). When it is off, RadarKit runs exactly as without
//  this module. When it is on, the V product of the rays of an intrapulse waveform holds the
//  intrapulse-guided velocity; gates without a decision keep the pulse-pair velocity. Rays are
//  published (RKRayStatusReady) by an in-order finisher thread once enough neighboring rays are
//  available (about 50-60 degrees of scan).
//
//  Created by David Schvartzman, Boonleng Cheong and Robert Palmer, 11/19/2026.
//

#ifndef __RadarKit_Intrapulse__
#define __RadarKit_Intrapulse__

#include <RadarKit/RKFoundation.h>
#include <RadarKit/RKScratch.h>

#define RKIntrapulseCandidateCount           7                         // Nyquist interval candidates k = -3, ..., 3
#define RKIntrapulseDefaultOn                true                      // RKGoLive() turns the intrapulse velocity on
#define RKIntrapulseMaximumModelCount        32                        // Waveform models kept while the module is on
#define RKIntrapulseMaximumWidthCount        8                         // Spectrum width grid of a model
#define RKIntrapulseMaximumBank              64                        // Bank coordinates per channel
#define RKIntrapulseParameterCount           5                         // PH, PV, Re CHV, Im CHV, cross-polar term
#define RKIntrapulseFileHeaderSize           4096
#define RKIntrapulseRingDepth                512                       // Ray records kept by the finisher
#define RKIntrapulseKeepBehind               128                       // Finalized rays kept for neighbors

typedef struct rk_moment_engine RKMomentEngine;
typedef struct rk_radar RKRadar;

typedef uint32_t RKIntrapulseModelFlag;
enum {
    RKIntrapulseModelFlagNone                = 0,
    RKIntrapulseModelFlagHVCheck             = 1                       // Drop rays whose median H-V correlation is low
};

//
// Description of the model of one waveform. The module fills it in when it sets a waveform up. (It is also the header of
// the model files of the first version, which RKIntrapulseModelInitFromFile() still reads for validation.)
// All fields are 4-byte, little endian.
//
typedef union rk_intrapulse_file_header {
    struct {
        char             magic[8];                                     // "RKIPMDL1"
        uint32_t         version;                                      // 1
        uint32_t         headerSize;                                   // RKIntrapulseFileHeaderSize
        char             name[128];                                    // Waveform name this model applies to ("" = any)
        char             kind[32];                                     // Receive bank kind, e.g., hc67, hvb67bl
        uint32_t         L;                                            // Transmit template length (raw samples)
        uint32_t         N;                                            // Fast-time window length (raw samples)
        uint32_t         offset;                                       // Template offset inside the window
        uint32_t         D;                                            // Bank dimension, H and V together
        uint32_t         D1;                                           // Bank dimension of each channel
        uint32_t         nv;                                           // Velocity grid size
        uint32_t         ns;                                           // Width grid size
        uint32_t         flags;                                        // RKIntrapulseModelFlag
        float            fs;                                           // Raw sampling rate (Hz)
        float            wavelength;                                   // Wavelength used to build the model (m)
        float            v0;                                           // First velocity of the grid (m/s, model sign)
        float            dv;                                           // Velocity grid step (m/s)
        float            sgrid[RKIntrapulseMaximumWidthCount];         // Width grid (m/s)
        float            N0[2];                                        // Raw noise variance of H and V (ADU^2)
        float            mfGain[4];                                    // Matched-filter gains gH, gV, Re gHV, Im gHV
        int32_t          qFull;                                        // First raw index with a full window (leakage + guard)
        int32_t          fitStep;                                      // Decision grid step (raw samples)
        int32_t          qMomentMin;                                   // First raw index of gates used in window screens
        float            velocitySign;                                 // RadarKit V = velocitySign x model velocity
        float            snrEdges[5];                                  // Calibration table: SNR bin edges (dB)
        float            hetEdges[4];                                  // Calibration table: window heterogeneity bin edges (dB)
        float            bias[4][3];                                   // Bias of the intrapulse velocity (m/s, model sign)
        float            spread[4][3];                                 // Robust standard deviation (m/s)
        float            referencePulseCount;                          // Pulses per dwell of the calibration
        float            spreadPulseExponent;                          // spread x (reference / pulses)^exponent
        float            snrMin;                                       // Minimum SNR of a fit (dB, H and V)
        float            cohMin;                                       // Minimum lag-1 coherence of a fit
        float            vipMax;                                       // Fits at the grid edge are discarded (m/s)
        float            overlapDB;                                    // Range-overlap screen (dB)
        float            fNearFull;                                    // Near-range share where a fit's weight starts to fall
        float            fNearInner;                                   // Near-range share above which a gate has no window
        float            rhoMin;                                       // H-V check: minimum median RhoHV of a ray
        float            rhoSNR;                                       // H-V check: SNR of the gates used (dB)
        int32_t          rhoCount;                                     // H-V check: minimum number of gates
        float            clip;                                         // Clip of the pooled terms
        float            pseudoClip;                                   // Clip of the per-fit pseudo-likelihood
        float            heterogeneityHalfWidth;                       // Half width of the heterogeneity window (raw samples)
        float            sigmaAz;                                      // Pooling: angular sigma (deg)
        float            maxAz;                                        // Pooling: angular truncation (deg)
        float            sigmaRange;                                   // Pooling: range sigma (km)
        float            maxRange;                                     // Pooling: range truncation (km)
        float            sigmaAzWide;                                  // Wide pooling (no source in the footprint)
        float            maxAzWide;                                    //
        float            sigmaRangeWide;                               //
        float            maxRangeWide;                                 //
        float            innerHalfAz;                                  // Consensus fill: angular half width (deg)
        float            innerHalfRange;                               // Consensus fill: range half width (km)
        int32_t          innerMinCount;                                // Consensus fill: minimum decided neighbors
        float            innerFraction[2];                             // Consensus fill: strict, then simple majority
        int32_t          innerIterations;                              // Consensus fill: maximum iterations per stage
    };
    char bytes[RKIntrapulseFileHeaderSize];
} RKIntrapulseFileHeader;

typedef struct rk_intrapulse_model {
    RKIntrapulseFileHeader           header;
    char                             filename[RKMaximumPathLength];
    uint32_t                         T;                                // Packed size of a D x D Hermitian matrix
    RKComplex                        *templateH;                       // Measured transmit pulse [L]
    RKComplex                        *templateV;                       // [L]
    RKComplex                        *GH;                              // Receive bank of H [N][D1]
    RKComplex                        *GV;                              // Receive bank of V [N][D1]
    RKComplex                        *Qn;                              // Bank-space noise covariance [D][D]
    RKComplex                        *K;                               // Covariance basis [nv][ns][5][T] (lower triangles)
    uint32_t                         bankVectors;                      // Bank coordinates per channel in vectors of 8
    float                            *bankRe[2], *bankIm[2];           // Bank of H and V, [N][bankVectors x 8], zero padded
} RKIntrapulseModel;

//
// Run-time settings
//
typedef struct rk_intrapulse_parameters {
    uint32_t                         fitEvery;                         // Fit every n-th decision gate (1 = every fitStep samples)
    float                            coarseStep;                       // Coarse velocity search step (m/s)
    float                            coarseWidth;                      // Coarse search at the grid width nearest this (m/s); 0: use the mask
    uint32_t                         coarseWidthMask;                  // Widths used in the coarse search (bit n = sgrid[n])
    uint32_t                         passes;                           // Power re-estimations before the final coarse search
    float                            fineHalfWidth;                    // Fine search half width (m/s)
    float                            spreadPulseExponent;              // NAN: use the model's value
    float                            targetSNR;                        // Gates below this SNR keep PP (dB; -INFINITY: every gate)
    float                            fillSNR;                          // Gates below this SNR do not vote in the consensus fill (dB)
    float                            nearMax;                          // Fits with a larger near-range echo fraction are not used
    float                            nearInner;                        // Gates with a larger fraction are left to the consensus fill
    bool                             automatic;                        // Set up every waveform from its measured pulse (no model files)
    float                            maxPredictedSD;                   // Waveforms predicted to be less precise are left alone (m/s, 64 pulses)
    bool                             noiseFromModel;                   // Models read from a file only: raw noise from the file
    float                            lookaheadTimeout;                 // Publish without full lookahead after this (s)
    float                            innerWindow;                      // Consensus fill window on each side of a ray (deg)
    bool                             innerMajority;                    // Run the simple-majority stage after the strict one
    uint8_t                          verbose;                          //
    char                             diagnosticFile[RKMaximumPathLength]; // Optional per-ray dump for validation ("" = none)
} RKIntrapulseParameters;

typedef struct rk_intrapulse_engine RKIntrapulseEngine;

// Model
RKIntrapulseModel *RKIntrapulseModelInitFromFile(const char *filename);
void RKIntrapulseModelFree(RKIntrapulseModel *);
void RKIntrapulseModelSummary(const RKIntrapulseModel *);

// Parameters
void RKIntrapulseParametersDefault(RKIntrapulseParameters *);
void RKIntrapulseParametersOffline(RKIntrapulseParameters *);

// Attach to / detach from a moment engine. Once attached, every waveform is set up from its measured pulse.
RKIntrapulseEngine *RKIntrapulseAttach(RKMomentEngine *, const RKIntrapulseParameters * _Nullable);
int RKIntrapulseDetach(RKMomentEngine *);
void RKIntrapulseShowStatistics(RKIntrapulseEngine *);

// Forget the rays in progress. Call only while the moment engine is stopped (the ray index is about to restart).
void RKIntrapulseReset(RKMomentEngine *);

// Radar level: on / off (the DSP command 'di 1' / 'di 0' calls this)
int RKSetIntrapulseVelocity(RKRadar *, const bool enabled);

// Validation only: use a model built offline for the waveform it names, in place of the automatic set-up
int RKIntrapulseAddModel(RKIntrapulseEngine *, RKIntrapulseModel *);

// Hooks called by the moment engine (only when an intrapulse engine is attached)
void RKIntrapulseProcessRay(RKMomentEngine *, const uint32_t rayIndex, RKMomentScratch *, RKPulse **, const uint16_t pulseCount);
void RKIntrapulseRayDone(RKMomentEngine *, const uint32_t rayIndex, RKRay *);

#endif
