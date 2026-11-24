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

## Error recovery strategy

1. Soft-output Viterbi → per-bit reliability → per-byte reliability.
2. Inner RS: errors-only first; if that fails, erasure-assisted (least-reliable bytes) decoding
   (GMD / Chase-style). Flag blocks that fail.
3. Outer RS with erasures = failed inner blocks (11 erasures correctable for video).
4. Iterate: outer-corrected bytes re-validate inner codewords.
5. Multi-pass: TrackStore keyed by absolute track number (subcode ABST) keeps the best version of
   every sync block across re-reads; a pass is "done" when all tracks validate. The store can
   report which tracks / time ranges are still bad so a deck controller can rewind and retry.

## Status (2026-11-21)

Working end-to-end: `dvrf decode capture.s16 --fs 80e6 -o out.dv` produces a valid DV stream
(ffmpeg: 0 decode errors; timecode/rec-date subcode, VAUX/AAUX intact).

Sample capture rfA_ntsc-test-1 (11.85 s, 3550 head passes):
* 3549/3550 tracks with complete video after ECC (the missing one is the partial head pass at
  capture start); audio 49686/49700 rows. ~64 % of video sync blocks error-free before ECC.
* 4.1× realtime with 16 threads (0.3× single-threaded).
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
* 525 vs 625: AAUX source pack 50/60 flag (bit 6 of PC3; seen on a 625 capture), else track pair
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
