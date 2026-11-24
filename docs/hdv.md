# HDV support (HD2 1080i)

Status of HDV decoding in `dvrf`, how to use it, what was validated, and what is missing.
Deep-dives: payload layer (ECC unit, SB/PES/AUX demux, TS mux) in [hdv-payload.md](hdv-payload.md);
format detection and determinism in `ARCHITECTURE.md` ("Automatic format detection",
"Determinism", "Output files and HDV validation on real tape"); spec index in `md/INDEX.md`
(IEC 61834-11 = "Part 11").

## What is supported

| format | status |
|---|---|
| HD2 1080i/60 (59.94) | decoded end to end, validated on a real tape capture |
| HD2 1080i/50 | implemented (rate resolved from the MPEG frame_rate_code / AUX sfr), **untested on real tape** |
| HD1 720p/60, 720p/50 | **detected only** (heuristic on the DTV 5_SB-unit TS mapping), not decoded; the segment is skipped with a warning |
| DV SD 525/625 | unchanged, written as `.dv` |

Input: raw RF captures (`--format s16|u8|s8|f32`, default from extension, `--fs` sample rate,
rate-agnostic). Output for HD2: an MPEG-2 transport stream (`.m2t`) with video (PID 0x810),
audio (0x814), AUX-V (0x811), AUX-A (0x815), PAT/PMT/SIT/DIT and PCR (0x134), laid out like the
FireWire capture of a deck (see hdv-payload.md).

## CLI

```
dvrf analyze <capture> [options]     decode, print statistics, write nothing
dvrf decode  <capture> -o <base> [options]
```

Options relevant to HDV (full list: `dvrf` without arguments):

* Autodetect is the default: the format is detected per track and followed through the capture.
* `--hdv` / `--hdv50`: force HD2 1080i/60 or 1080i/50, no autodetect. `--pal` / `--ntsc`: force DV
  SD 625-50 / 525-60.
* `--hysteresis N` (default 20): number of consecutive confident tracks of another format needed
  to start a new segment.
* `-j N`: threads (default = cores, max 16). `--skip SEC`, `--tracks N`, `-v` as for DV.

Output naming: `<base>_0001.m2t` (HDV) or `<base>_0001.dv` (DV SD); a format change starts the
next file (`_0002`, ...). Files are created on the first byte, so junk or empty segments use no
number. `-o` extension is stripped; default base is the input name without extension. The CLI's
`SegOut::start` is the single place that opens a new output segment: splitting on timecode /
recording-date breaks (scenes) is **TODO** and would plug in there.

`analyze`/`decode` print the per-segment format, physical statistics (main rows clean /
inner-corrected / failed, ID mismatches, subcode block statistics, ABST/trp sequence), outer decode
statistics (ECC units, tracks present, rows recovered/lost, codewords), demux statistics (PES
counts, damaged PES, CC jumps) and the first/last subcode timecode and recording date/time.

## Physical format (HD2) in short

* Tape/track geometry as SD at 1080i/60 speed; a track has ITI, a main sector, a subcode sector
  (IEC 61834-11 6.2).
* Main sector: **139 sync blocks of 925 bits** each (111 bytes: 2 sync, ID0..ID2, 96 payload,
  10 inner parity). Sync pattern M0 = 01011111111110000 / M1 = 10100000000001111 (complements),
  recognised in the NRZ (magnetization) domain after the Viterbi/SOVA detector; 24/25 coding and
  interleaved NRZI as for SD; main sector randomized (Table 6).
* Inner code RS(109,99) over bytes 2..=110, i.e. **the ID bytes are inside the codeword**; there is
  **no ID BCH** (unlike SD). Up to 5 symbol errors, or erasure+error decoding with reliabilities.
* Subcode sector is decoded exactly as for SD (ABST, time code, recording date/time packs).
* Outer code and ECC unit: 16 tracks form one unit; RS(139,121) over GF(256) (poly 0x11D, 18
  parity) interleaved over the 16 tracks (1536 codewords per unit). SB 0..17 hold outer parity,
  18..138 data. The spec formula's index `i` is read as the polynomial power; this reading was
  verified on real tape (386976 codewords without erased rows have zero syndromes, and erasure
  decoding never changed a good row). Details and the exact index formula: hdv-payload.md.
* Payload: the 121 data SBs per track carry an SB header (type, PET, CC) and 95 bytes of PES-V,
  PES-A, AUX-A or AUX-V; reassembly and TS muxing are described in hdv-payload.md.

## Validation on the real capture

Capture `rfA_2011-12-31_CM990000000837_test_hdv_1080i_16-bit.s16` (1080i/59.94, 24.8 s, 7394
tracks, 2 heads), compared with the deck's own FireWire recording of the same section.

* Physical: 88.5 % of main rows clean before ECC, 11.1 % corrected by the inner code, 0.4 % failed.
* Outer: 463 ECC units, all decode except the partial first one; 461 had all 16 tracks.
* Output vs deck recording (PES compared byte for byte): video 737/737, audio 1029/1029, AUX-A
  246/246 identical, AUX-V 246/246 identical after the fix below.
* ffmpeg decodes the output; the only message is "Invalid frame dimensions" at the very start,
  before the first sequence header. 0 TS CC errors, PCR monotonic at one frame spacing.
* Speed: 0.44x realtime with 16 threads (57 s for 24.8 s of signal).
* Deterministic: identical output across runs and for any `-j`.

AUX fix (found by this comparison): an AUX group (e.g. AUX-V = frame pack + 2 packs, spanning two
SBs) whose continuation SB was replaced by a corrupted SB with a search header (0xC4) was emitted
truncated (81 instead of 115 bytes), and the CC jump was blamed on the *next* group. Now the CC
jump marks the group that lost the SB (or is about to be closed), the next intact group is kept,
and Search/Reserved headers (they do not occur at normal speed) are treated as lost SBs. The
incomplete group is reported as damaged and dropped, like damaged PES-V/PES-A.

## Format autodetect (summary)

Per track the reader decodes with the family of the last confident track (DV SD layout or HD2
main sector) and tries the other family only when fewer than 12 sync-block IDs validate. A
`FormatTracker` with hysteresis switches the active format; junk tracks are neutral, tracks of a
pending switch are held and joined to the new segment on confirmation. 525 vs 625 comes from the
AAUX 50/60 flag (else the track pair number); HD1 vs SD from the TS mapping in the video sector;
HD2 1080i60 vs 50 is assumed 60 until the payload layer reports the MPEG frame rate. See
`crates/dvrf-core/src/detect.rs` and ARCHITECTURE.md.

## Determinism

Output is a pure function of the input, independent of `-j` and scheduling: bootstrap training runs
inline, then tracks decode in fixed batches of 32 on frozen channel snapshots and their training
deltas are merged in track order (ARCHITECTURE.md, "Determinism").

## Known gaps / next steps

* HD1 (720p) payload: TS extraction from the SD-layout video area is not implemented.
* 1080i/50 on real tape: only synthetic tests so far; same for 525 evidence and HD1 detection.
* AP2 (application ID) from the ITI/TIA sector for exact HD1/SD discrimination; the phy does not
  decode ITI yet.
* Damaged pictures are dropped, not concealed (PES-V with lost SBs is never emitted); decide
  between concealment and dropping per use case.
* Timecode / recording-date scene splitting into separate output files.
* Performance: 0.44x realtime at 16 threads; the read channel dominates.
* Multi-pass recovery for HDV (merging several reads of the same tape by ABST) as for DV.
