# dvrf — software-defined DV-family tape decoder

Input: raw RF from the playback head amplifier (e.g. MISRC capture, 80 MSPS, signed 16-bit).
Output: a `.dv` DIF stream (video, audio, subcode/timecode, VAUX/AAUX), plus diagnostics.

Goals: realtime or faster, streaming-capable, better error recovery than a deck
(soft-decision detection, iterative product-code decoding, multi-pass combining
across re-reads of the same tape area), and abstractions that cover DV SD
(525-60 / 625-50), DVCAM, and later HDV (same physical track format, different payload).

## Requirements (from the project owner)

* Sample-rate and bit-depth agnostic input. Nothing may assume 80 MSPS or 16 bit: sources
  deliver normalized `f32`, and all DSP is parameterized by samples-per-channel-bit
  (`fs / 41.85 MHz`, typically 1.6–4). The 80 MSPS capture is just the first test vector.
* 525-60 (NTSC) and 625-50 (PAL) both first-class; DVCAM and HDV later via `TrackFormat`.
* Once working: maximize error recovery on real captures, then optimize throughput with
  benchmarks (target ≥ realtime: 41.85 Mbit/s of channel bits).

## Crates

| crate | role |
|---|---|
| `dvrf-core` | Everything format- and signal-related. Pure computation, no file I/O, no threads required. Streaming API: push sample blocks, pull events. |
| `dvrf-io`   | Sample sources (raw `.s16`, later MISRC live) and sinks (`.dv` writer, JSON/CSV reports). |
| `dvrf-cli`  | `dvrf` binary: `decode`, `analyze`, … |

`dvrf-core` modules:

```
format/   physical + logical format description (TapeFormat trait), sync patterns,
          randomizer, sector/sync-block layout tables, ID field parsing.
ecc/      GF(2^8)/GF(2^4) arithmetic, Reed-Solomon (errors + erasures), ID BCH(12,8).
phy/      read channel: DC/HPF, resampling, sync search, timing recovery,
          adaptive fractionally-spaced equalizer, Viterbi (generalized PR target,
          soft output), I-NRZI + 24/25 deframing -> raw sync blocks with per-byte reliability.
track/    sync blocks -> per-track product code (inner/outer RS), iterative decoding,
          multi-pass TrackStore keyed by absolute track number.
dif/      track data -> DIF sequences -> DIF frames (80-byte blocks) for .dv output.
pipeline  glue: Decoder { push(&[i16]) -> events }.
```

## Data flow

```
i16 samples (80 MSPS)
  -> HPF / DC removal
  -> head-switch gap detection (envelope)          -> track boundaries (coarse)
  -> sync search (matched filter on sync F/G, D/E) -> sync block anchors (coarse timing)
  -> timing recovery (sync-anchored + decision-directed fine loop)
  -> fractionally spaced FIR equalizer to learned GPR target (LMS/LS adapted on verified data)
  -> Viterbi (2^M states, SOVA reliabilities)      -> NRZ magnetization a_k (+ LLR)
  -> I-NRZI decode d_k = a_k ^ a_{k-2}; drop 24/25 extra bits; de-randomize
  -> RawSyncBlock { sector, bytes, byte_reliability, position }
  -> ID BCH check/correct, inner RS(85,77) errors+erasures (erasures from soft info)
  -> TrackBuffer (by sector) -> outer RS (video RS(149,138), audio RS(14,9)) erasure decode
  -> iterate inner/outer; merge with earlier passes of the same absolute track
  -> DIF sequence (1 per track) -> DIF frame (10 seqs @525-60, 12 @625-50) -> .dv
```

### Input domains (2026-11-30)

The read channel expects the raw head read-back (transition/derivative domain; the GPR
target is learned there). A capture from a deck's post-equalization testpoint (Sony DSR-1500)
is already integrated to the NRZ/magnetization domain (bimodal histogram, ≈ ±10000 on s16):
fed as is, syncs are found but 0 rows decode clean. Mapping it back with a difference over
≈ one channel bit, `y[n] = (x[n] - x[n-k]) / 2`, `k = max(1, round(fs / 41.85 MHz))` (= 2 at
80 MSPS; k = 1 was clearly worse, 1389 vs 1752/1759 complete video tracks), decodes it as well
as a head capture (6 s PAL slice: 1752/1759 complete video, 94.4 % raw clean). The /2 keeps it in
i16 without clipping; all downstream thresholds are relative (segmenter dip depth vs. running
level, normalized sync correlation, adaptive EQ), so the level change is harmless.
`phy::input` holds the `Differentiator` (state carried across chunks) and the detector; the CLI
applies it to every sample before the decoder (`--input head|nrz|auto`, default auto).
Auto: kurtosis E[y⁴]/E[y²]² of the ~150 kHz high-passed signal on 25 ms (2 M samples at
80 MSPS) after `--skip`; blocks with RMS < 4 LSB are skipped (up to 16 tries, 0.25 s apart).
Below 2.2 → nrz. Measured: testpoint 1.91; head RF 2.50 (NTSC DV), 2.97 (PAL LP), 2.80 (HDV).

### Sync re-acquisition after timing jumps (2026-11-30)

On the DSR-1500 testpoint capture ~60 of 18 561 tracks decoded clean up to some sync block and
then lost everything after it: the read jumps several bits mid-track and the flywheel (±2.5 bits
around fit + last residual) never found the sync again. After two misses in a row the flywheel
now scans ±60 bits (`REACQ_BITS`) and takes a hit only if its ID names that very sync block
(not subcode; `DVRF_NOREACQ=1` disables). Testpoint minute: failed video rows 4548 -> 79, video
now identical to the deck's FireWire DV on all 1501 aligned frames; PAL LP 375 -> 81; NTSC
unchanged. Known gap: auto input detection measures the first block with RMS >= 4 LSB, so a
capture that starts with deck noise but no RF (transport still settling, RMS ~2700) is judged
`head` (kurtosis ~32): use `--skip` or `--input nrz` there.

## Physical layer facts (IEC 61834-1/-2, verified on the sample capture)

* Channel bit rate 41.85 Mbit/s (both systems). 525-60: 10 tracks/frame, 299.7 tracks/s
  (one track per 3.3367 ms); 625-50: 12 tracks/frame, 300 tracks/s.
* Modulation: randomize (x^7+x^3+1, Fibonacci LFSR, MSB first, seed 0b0010100 at byte 2,
  giving 29h 7Dh 50h B7h 9Ch ACh …), then 24/25 code + interleaved NRZI
  (a_k = a_{k-2} XOR d_k). One extra (pilot-control) bit precedes every 3 bytes.
  Read-back is polarity agnostic because d_k = a_k XOR a_{k-2}.
* Sync block = 30 codewords × 25 bits = 750 channel bits = 90 bytes:
  codeword 0 = 17-bit pre-modulated sync pattern + byte 2 (8 bits, no extra bit);
  codewords 1..29 = 1 extra bit + bytes 3k..3k+2.
  Subcode sync block = 12 bytes = 100 bits.
* Sync patterns (NRZ domain a_k, MSB first): F = 00011111111110001, G = !F
  (audio/video); D = 00000111111111101, E = !D (subcode / APT saving area).
* Byte layout of a sync block: 0-1 sync, 2 ID0, 3 ID1, 4 IDP, 5..81 data (77),
  82..89 inner parity (8). Subcode: 0-1 sync, 2-4 ID, 5-9 data, 10-11 parity.
* ID parity: BCH(12,8) g=x^4+x+1, two interleaved codewords (see ecc::bch).
* Track pilots F0/F1/F0/F2 (f1 = fch/90 = 465 kHz, f2 = fch/60 = 697.5 kHz).
* 525-60 track layout (bits): ITI 3600 | G1 625 | PR1 500 | audio 14×750 | PO1 550 | G2 700 |
  PR2 500 | video 149×750 | PO2 975 | G3 1550 | PR3 1200 | subcode 12×100 | PO3 1325 | OM 1250.
  Total excluding OM = 134 975 bits. Pre-/post-sync blocks are 6 bytes (50 bits).
* Audio sector sync blocks 0..16 (0,1 pre-sync; 2..15 data; 16 post-sync):
  SB 2..10 = AAUX (bytes 5..9) + audio (10..81); SB 11..15 = outer parity.
* Video sector sync blocks 17..168 (17,18 pre-sync; 19..167 data; 168 post-sync):
  SB 19,20,156 = VAUX; 21..155 = video (135 = DIF video blocks); 157..167 = outer parity.
* ECC: GF(256) poly x^8+x^4+x^3+x^2+1 (0x11D), α = 02h, generator roots α^0..α^(n-k-1).
  Inner RS(85,77) over bytes 5..89 (ID excluded). Outer video RS(149,138) per byte column
  over SB 19..167; outer audio RS(14,9) over SB 2..15. Subcode RS(14,10) over GF(16)
  (x^4+x+1) on the nibbles of bytes 5..11.
* Codeword polynomial order: first byte on tape = highest power.

## Sample capture characteristics (rfA_ntsc-test-1)

80 MSPS, ~1.9 samples/bit. In-band SNR ≈ 22–24 dB after equalization. Channel response in the
transition domain is roughly [0.15 0.27 0.56 1.17 0.61 0.16] (long leading tail = phase
distortion), so a learned 5-tap GPR target (≈ [0.3 0.7 1 0.7 0.3]) beats PR4/EPR4 by a wide margin
(Python prototype: 91/168 error-free video sync blocks before RS vs 42 with PR4).
Bit timing is stable: sync spacing 750 ± 0.4 bits.

## Performance principles

* Process in track-sized chunks (≈ 270 k samples ≈ 540 KB of i16) that stay in L2.
* No per-sample allocation; reuse buffers. f32 DSP. Viterbi state metrics in fixed arrays,
  survivor memory as bit-packed u32/u64 with bounded traceback window.
* Parallelism by track (tracks are independent after segmentation) via a worker pool in
  the CLI/io layer — the core stays single-threaded and deterministic.

### Threads and data flow (2026-11-24)

```
reader thread   file read -> i16 (S16 as is, 8-bit << 8, F32 x 32768), 1 M-sample chunks
                (buffers recycled via Decoder::take_spare)
main thread     Decoder::push_owned: chunks kept as Arc<Vec<i16>> (no copies), spans -> jobs,
                in-order delta merge, bootstrap (head/family groups in parallel, results identical)
segmenter       TrackSegmenter on its own thread (span sequence is a pure function of the input)
workers (-j)    per track: gather span (i16), 16-lane high-pass (-> f32), read_track_isolated,
                inner/outer ECC
output thread   CLI: DV assembly (reuses the worker's decoded track when a pass maps to one
                track), HDV outer RS + demux + TS mux, file writing, statistics. HDV rate reports
                return with a fixed lag (reports caused by push k are applied before push k+2).
```

Kernels (x86-64-v3: AVX2/FMA baseline in `.cargo/config.toml`; portable fallbacks everywhere,
`unsafe` is limited to `#[target_feature]` calls and bounds-checked SIMD loads/stores):
* Fused resampler + equalizer (`phy/fused.rs`): both are linear, so per bit-instant phase
  (1/64 sample) they collapse into one ~32-tap FIR on the input samples, built per (equalizer
  taps, samples/bit rounded to 1/1000) and cached per thread (results never depend on cache
  state). AGC uses the input autocorrelation at lags 0..4 weighted by the phase-averaged
  interpolation kernel (`Interpolator::power_weights`), which equals the mean square of the
  T/2 samples; plain input energy over-counts out-of-band noise and hurt low-SNR bootstrap.
  T/2 samples are interpolated only for blocks that train. `DVRF_TWOSTEP=1` = old path.
* Viterbi hard decisions: u16 metrics, 16 states per AVX2 register (32..128 states): y and
  the branch outputs quantized so |y - o| <= 255, branch metric (y - o)^2 >> 4, saturating
  adds, renormalized every 8 steps; y clamped at 1.5x the largest branch output (also makes
  the metric robust to noise spikes: fewer failures at low SNR). Same BER as f32 within
  0.5 % (`int_metrics_ber`). `DVRF_VITF32=1` = f32 path. SOVA (soft retries) stays f32:
  SIMD ACS for 8..128 states, bit-exact with the scalar path.
* Resampler (training / two-step path): 8 outputs per step, vectorized index math, 8×8
  transpose so each output is summed in the scalar order (bit-exact).
* LS training: rows built in place from precomputed transitions, 4×8 register tiles over the
  upper triangle (bit-exact). Training on fewer blocks was tried and measurably hurt quality.
* Sync correlator: 64 positions per register block, f64 running window energies.
* High-pass: biquad split into 16 interleaved lanes, each lane after the first starts
  `Biquad::warmup_samples()` early (start transient < e^-24); AVX2 middle section (i16 load +
  convert, 8×8 transposes, two 8-lane recursions), bit-exact with the scalar lanes.
* RS: erasure-only decodes skip the Chien search (roots = erasures), incremental log-domain
  Chien otherwise; validity checks use the remainder (`is_valid`) instead of full syndromes.
* Sync probing: once one anchor is validated, off-grid correlation peaks are deferred, and
  only probed if fewer than 4 on-grid anchors were found (on HDV each failed probe is a full
  block decode). Block MSE (refinement metric) is computed only when a block is retried.

`DVRF_PROF=1 dvrf analyze ...` prints a per-stage profile (summed over threads, `prof.rs`).
`DVRF_SNR_SEED=n` picks another `--snr` noise realization. Compare changes over several seeds:
near the decoding cliff results still vary per seed (before the bootstrap acceptance check of
2026-11-25 a whole head regularly failed to lock and results varied 30x).
Kernel micro-benchmarks: `cargo test --release -p dvrf-core bench_ -- --ignored --nocapture`.

## Error recovery strategy

1. Soft-output Viterbi → per-bit reliability → per-byte reliability.
2. Inner RS: errors-only first; if that fails, erasure-assisted (least-reliable bytes) decoding
   (GMD / Chase-style). Flag blocks that fail.
3. Outer RS with erasures = failed inner blocks (11 erasures correctable for video).
4. Iterate: outer-corrected bytes re-validate inner codewords. Iterative product decoding
   (`track/mod.rs`, `DecodeOptions::turbo`): bytes a column decode confirms locate the errors
   of a bad row (its unconfirmed bytes become erasures), every acceptance keeps ≥ 1 spare
   parity symbol or is overrulable (t = 4 inner corrections are "weak"), column decodes do not
   overwrite trusted rows. See "Iterative decoding and ECC feedback" below.
5. ECC feedback to the detector (`ReadChannel::redetect_sector`, SD): blocks the product code
   cannot repair are re-detected with the confirmed bytes, ID and sync as trellis constraints
   and a block-adaptive equalizer fitted on those known bits; repeat with the product decoder.
6. Multi-pass: TrackStore keyed by absolute track number (subcode ABST) keeps the best version of
   every sync block across re-reads; a pass is "done" when all tracks validate. The store can
   report which tracks / time ranges are still bad so a deck controller can rewind and retry.

## Status (2026-11-21)

Working end-to-end: `dvrf decode capture.s16 --fs 80e6 -o out.dv` produces a valid DV stream
(ffmpeg: 0 decode errors; timecode/rec-date subcode, VAUX/AAUX intact).

Sample capture rfA_ntsc-test-1 (11.85 s, 3550 head passes):
* 3549/3550 tracks with complete video after ECC (the missing one is the partial head pass at
  capture start); audio 49686/49700 rows. ~64 % of video sync blocks error-free before ECC.
* `dvrf decode` (2026-11-24, Ryzen 9 5950X, input on SSD): 7.7× realtime at the default
  `-j 24` (7.2× at -j 16, 5.3× at -j 8), 0.88× single-threaded; before the performance pass
  1.9× (single-threaded ~3.6× slower than now). HDV 1080i capture (24.8 s): 7.4× at -j 24, 0.91× at -j 1
  (was 2.45×). -j 32 (SMT) is no faster than -j 24.
* Noise-injection stress (`--snr DB`): 100 % recovery at 16 dB added-noise SNR, 98.7 % of
  tracks complete at 14 dB, cliff at ~12–13 dB. Soft decoding (Chase inner + reliability
  outer erasures) cuts failed rows ~40 % at 14 dB (`--no-chase`, `--no-soft-outer` to compare).

Next steps:
* Train the equalizer from ECC-corrected blocks (not only clean ones) — key for bad tapes.
* Multi-pass: parse ABST from subcode IDs, key `TrackStore` by it, report incomplete ranges.
* ITI sector decode (APT/TIA for the DIF header), pilot-based track parity.
* Noise-predictive Viterbi / longer GPR targets; SOVA speed-up; interpolator cost.
* ~~Determinism of threaded mode~~ done: see "Determinism" below.
* PAL (625-50) sector table verification, DVCAM/LP (crosstalk), HDV payload.

### PAL LP test (rfA_pal-lp-test-2, 2026-11-21)
* Signal 4× lower than the NTSC capture (8.8 vs 35.7 ADC codes in-band). Above 27 MHz (past the
  anti-alias filter) both captures show the same floor (~9–10 dB codes²/bin) = MISRC/ADC noise.
  PAL LP in-band gap noise is only ~2 dB above that floor, i.e. the capture is ADC-noise limited
  (the deck's own preamp noise is ~4–5 dB below it, which is why the deck plays the tape fine).
  Residual SNR after equalization 14.5 dB vs 21 dB (NTSC), ≈3.5 % BER, below the decoding cliff.
  Fix: ~+15–20 dB low-noise analog gain before the MISRC (or a hotter tap point) → ~+5 dB SNR.
* The reference DV (same deck) has errors in only 96/42429 frames: tape and deck are fine.
* Added: decision-directed training fallback when verified-data training starves, training on
  inner-RS-corrected blocks, `--eq-init/--eq-save`.
* Ideas for weak reads: per-head equalizers (heads in different condition), multi-read combining
  (average aligned equalized samples of re-reads: +3 dB per doubling, noise is independent),
  soft iterative product decoding (Chase-Pyndiah, ~1-2 dB), DDNP/NPML (~0.5 dB).

### PAL LP test 2 (rfA_PAL_LP_TEST_2, 2026-11-25)
Reference: the same tape captured over FireWire in 2002 (`2002-11-05_CM990000002772_0002_raw.avi`,
our 494 frames ≈ its frames 223..717). It is not ground truth: the deck flagged 6558 of our
matched video DIF blocks itself (STA ≠ 0) and replaced audio it considered broken (whole
stretches differ even where our audio passes ECC), so it is used for video cross-checks only.
* Audio sits at the head's entry into the tape: there the RF is 6–10 dB weaker (more at high
  frequencies) and the first audio blocks (syb 2–6) are essentially never readable (~5–6 dB
  SNR after equalization, ~30 % bit errors measured against ECC-recovered data; not a timing
  problem). Audio rows come mostly from the product code: tracks with ≤ 7 unreadable rows are
  recovered.
* Changes, LP full capture (old → new): audio rows 42887 → 45812 / 82908, video FAILED rows
  2312 → 414, video DIF blocks lost (vs. reference, all of them good in the reference) 4611 →
  1455; no increase in blocks that differ from the reference while we call them good.
  1. Separate equalizer/target/detector for the SD audio sector (`AuxEq`, swapped in while
     that sector is decoded), trained on every track; its rows also train the main equalizer.
  2. ECC-driven training: the audio product code is decoded inside `read_track` and rows only
     the ECC could repair are re-encoded and trained on (`train_audio_from_ecc`).
  3. Re-encoding for training picks each 24/25 extra bit (the recorder's free pilot-control
     choice, which inverts all later bits of its parity class) by the equalized-sample residual
     instead of copying the detected value (SD only; on HD2 it measurably hurt).
  4. Outer decode tries more erasure counts per column (r−1 … r−4, 2, 0, always with ≥ 1 spare
     parity symbol) and never lets a column decode change an error-free row
     (`DecodeOptions::wide_outer`, `DVRF_NARROWOUTER=1` for the old behaviour).
* Bootstrap robustness (all formats): starting the LP decode at 4 s used to fail completely
  (0.4 % raw clean) because the cold start trained on the periodically weak tracks (track
  index 48–71 of every 144) and the channel never recovered. Now every bootstrap round scores
  the channel on its buffered tracks (`ReadChannel::score_on`) and rejects it below
  `BOOT_ACCEPT`; the next tracks bootstrap again from scratch (≤ 40 attempts), and the held-back
  tracks (`backlog`, ≤ 600) are decoded once a channel is accepted. In auto-detect mode the
  majority format also trains on unattributed tracks, and an untrained head of it on all its
  tracks. Effect: LP from 0/4/9 s all ≈ 88.5 % raw clean; noise stress (6 seeds, 1000 tracks):
  NTSC @16 dB FAILED rows 104675 → 344, HDV @18 dB clean rows 351k → 483k with no head lost
  (3 of 6 seeds lost a whole head before).
* Drift watchdog (`Guard`): keeps the best-performing design per head and reverts to it if the
  running clean fraction falls below half of that (diagnostic: "drift reverts" per head).
* `--pal`/`--hdv` (forced format) marked every track's detected format Unknown, so all tracks
  counted as junk and no timecode/date was reported. Fixed; PAL timecodes print with `:`
  (PC1 bit 6 is the colour-frame flag in 625/50, not drop-frame).
* Cost: about +12 % wall time on SD (training every track), +3 % on HDV.
* Remaining: the periodic weak tracks (48–71 of 144: scattered row losses) and audio rows
  2–6 need more SNR (re-capture with the deck's tracking adjusted, multi-read combining) or
  iterative soft product decoding; audio concealment (interpolating lost samples instead of
  muting) would be the audible improvement.

### Iterative decoding and ECC feedback (2026-11-25)
Diagnosis (PAL LP, offline on dumped sync blocks, `DVRF_BLKDUMP`): in the 4370 tracks whose
audio sector failed, rows syb 2–7 are noise (~50 of 85 bytes wrong, estimated from the
reliabilities) and syb 8 mostly: with six unreadable rows and 5 outer parity symbols the
product code has no redundancy left (the row codes of the noise rows add none: completing the
columns around one more correct row yields row codewords automatically). Decoder-only
iteration therefore gains little on audio (+15 rows); the gain has to come from the detector.
Kept (all SD; HD2 output unchanged, md5 identical):
1. Detector re-run with ECC feedback (`redetect_sector`, after the sector's blocks are read and
   after `train_audio_from_ecc`): product-decode the sector; if rows stay bad, re-detect each
   bad row with a-priori known data bits — bytes confirmed by column decodes (`Sector::ver`),
   the ID (ID0 by majority of the sector's valid IDs, ID1 = syb, IDP computed) and the sync —
   as pruned trellis states (`Viterbi::detect_constrained`, a_k ^ a_{k-2} fixed; SIMD path,
   bit-identical to the generic one in tests). The block gets its own equalizer: LS fit
   (`train_on` with `train_known_only`) on the samples whose bit window is entirely known,
   regularized by the channel's statistics scaled to 10 rows; decided hard first, then soft
   with the fitted design. Up to 3 rounds with the product decoder; a row is re-detected only
   when its confirmed set changed. Decision-directed block fits (all bits) hurt (−4100 rows vs
   known-only), training the audio equalizer on the rows recovered this way hurt (raw clean
   88.3 → 88.0 %). Video only runs when > 10 rows stay bad after inner decoding. Not run for
   decodes whose blocks are discarded (bootstrap scoring / training passes,
   `ReadChannel::skip_redetect`, `force_train`): it never changes the channel state.
2. Iterative product decoder (`turbo`): column-confirmed bytes, re-decode of a bad row with
   its ≤ 7 unconfirmed bytes as erasures (1 spare), confirmed bytes never Chase erasures.
3. Mis-correction guards (measured against truth on noise-injected NTSC, and by replacing rows
   2–7 of complete LP sectors with undecodable rows of failed tracks):
   * t = 4 errors-only inner corrections (0 spare symbols, ~5e-4 false acceptance on noise)
     only after the Chase trials, only if all 4 corrected bytes are among the 40 least
     reliable and the row does not look like noise (≥ 40 bytes with reliability < 0.125); kept
     as weak: a column decode that contradicts it returns the row to the data as read.
   * 2-spare Chase trials (f + 2e = 6) are refused on noise-like rows.
   * Column decodes never change Clean rows (as before) and change inner-corrected rows only
     with ≥ 7 spare symbols (video); an overruled row must be a codeword again afterwards (the
     old decoder relabelled it OuterCorrected after a single column change: at 13 dB SNR
     ~700 wrong rows per 1000 NTSC tracks, all 1 byte off).
   * Bytes written by a column decode with one spare symbol keep their reliability (a false
     codeword written as certain keeps attracting later decodes of the column).
Results (baseline = commit 6a7457b → now):
* PAL LP full capture: video FAILED 414 → 375, complete video tracks 5916 → 5918; audio rows
  45812 → 51295 / 82908 (+12 %), complete audio sectors 1550 → 2235 (+44 %); vs the 2002
  reference: video DIF blocks lost 1455 → 1417, "wrong" 642 → 632 (one baseline t = 4
  mis-correction completed into 12 wrong rows, track 1204). 25 audio DIF blocks the baseline
  output as good were noise (column-structured garbage around t = 4 mis-corrections); now
  replaced by plausible audio. Contributions: decoder alone −69 audio rows (t = 4 gate, of
  which ~14–18 were baseline mis-corrections), constraints alone +744, + block-adaptive
  known-bit equalizer +4800, video re-detection −11 failed video rows.
* NTSC: output md5 unchanged (FAILED 0). HDV: m2t md5 unchanged.
* Noise stress (6 seeds, 1000 tracks): NTSC 16 dB FAILED 344 → 0, 14 dB 4695 → 0, 13 dB
  55923 → 2893, 12 dB 597944 → 419263; HDV 18 dB unchanged (28476). Wrong rows vs the
  noise-free decode: 14 dB 42 → 0, 13 dB ~700 → 0–1 per 1000 tracks.
* Synthetic garbage stress (LP sectors, rows 2..7 replaced): wrong rows 41 → 0 (6200 trials).
* Cost: LP +18–20 % wall time, NTSC ≈ +3 %, HDV ±0; output identical for -j 1 / 7 / 24.
* Switches: `DVRF_NOTURBO=1` (old product decoder), `DVRF_NOREDETECT=1` (no re-detection),
  `DVRF_NOREDETECTV=1` (audio only), `DVRF_BLKDUMP=file` (CLI: raw SD sync blocks with
  reliabilities, for offline decoder experiments).
* Remaining ideas: HD2 re-detection (needs the failed blocks' samples kept until the
  16-track ECC unit is decoded; under noise the SD gain suggests a large effect); known AAUX /
  VAUX pack bytes as constraints (repeat across tracks; would need cross-track state through
  `TrackDelta`); audio rows 2–7 are beyond the ECC: only more SNR (deck tracking,
  multi-read combining) or concealment helps there. The unrecovered audio rows keep their
  per-row status, so a concealment stage knows exactly which samples are missing.

## Determinism (2026-11-24)

Output is a pure function of the input: identical for any `-j` and any scheduling (verified by
byte-identical `analyze` totals and `.dv` files, -j 1 vs -j 16 vs repeat, HDV and PAL captures).
Bootstrap (training until the equalizer converges) runs inline on the main thread. Afterwards
tracks are decoded in fixed batches of 32 (`pipeline::BATCH`): each track decodes on a private
clone of a frozen read-channel snapshot (`ReadChannel::read_track_isolated`) and returns only a
`TrackDelta` (LS training statistics, rate/sector-offset observations). The main thread merges
the deltas strictly in track-index order into the master channels (`apply_delta`, which also
runs the periodic solve); batch b decodes against the master state after all tracks of batches
< b-1 (one batch of pipelining lag, so threads stay busy). The periodic-training schedule is
keyed by track index, not by per-worker counters. The only RNG is the CLI's `--snr` noise,
which uses a fixed seed.

## Automatic format detection (2026-11-24)

`dvrf analyze|decode` detects the recorded format per track and follows changes within one
capture (`detect.rs`, `pipeline.rs`). `DetectedFormat` = DvSd525 / DvSd625 / Hdv1_720p60/50 /
Hdv2_1080i60/50 / Unknown.
* Steady state is cheap: a track is decoded with the family of the last confident track; only if
  that yields < 12 validated IDs (`SectorStats::id_match`: ID valid *and* equal to the expected
  sync block number) is the other family (SD layout vs HD2 main sector) tried too.
* The equalizer is shared across families (same deck): an untrained family inherits the other's.
* `FormatTracker` (hysteresis, default 20 tracks): junk tracks are neutral; a switch needs N
  consecutive confident tracks of another format; held tracks join the new segment on
  confirmation (`TrackOutput::{detected_format, active_format, segment, format_change}`).
* 525 vs 625: AAUX source pack 50/60 flag (bit 5 of PC3, as in VAUX; bit 6 is ML and is set on many tapes of both systems), else track pair
  >= 5. HD1 vs DV SD: heuristic on the DTV 5_SB-unit TS mapping in the video sector
  (`hd1_packet_count`), pending ITI/TIA (AP2) decoding. HD2 rate: assumed 60 until the payload
  layer calls `Decoder::report_hd2_rate`.
* Untested on real tape: 525 evidence, HD1, HD2/50 (synthetic unit tests only).

## Output files and HDV validation on real tape (2026-11-24)

`dvrf decode <in> [-o base]` writes one file per output segment: `<base>_0001.<ext>`, `_0002`, ...
(`-o` extension is stripped, default base = input without extension). Files are created lazily
on the first byte, so Unknown/junk segments and segments without data consume no number. DV SD ->
`.dv`, HDV HD2 -> `.m2t`, HD1 -> warning, skipped. `SegOut::start` in the CLI is the single hook
for starting a new output segment (format change today; timecode scene splits later). The HD2 path
feeds `Hd2TrackIn` to `M2tWriter` and reports the MPEG `frame_rate_code` (or AUX sfr) back through
`Decoder::report_hd2_rate` (`Hd2Pipeline::rate_system`).

Real capture (rfA_2011-12-31 HDV 1080i/59.94, 24.8 s): the outer interleave of docs/hdv-payload.md
(index read as polynomial power, inner RS over bytes 2..=100) is correct: 386976 codewords with no
erased row have zero syndromes, erasure decoding of the rest never alters a good row. 463 ECC units,
461 with all 16 tracks, only the first (partial) unit is lost; 738 video PES -> 724 frames decode
(the first ~12 precede the first sequence header), 0 TS CC errors, PCR monotonic at 33.3-33.4 ms.
