# HDV HD2 payload layer: sync-block rows to MPEG-2 transport stream

Code: `crates/dvrf-core/src/hdv/` (pure software), `crates/dvrf-io/src/ts.rs` (file writer),
`crates/dvrf-io/tests/hdv_reference.rs` (integration test against a deck capture).
Spec: IEC 61834-11 §6.2.3, §8.1-8.3, §8.7.

```
Hd2TrackIn (139 rows + good flags)           <- physical layer (inner RS(109,99) already decoded)
  -> EccUnitAssembler    16 tracks -> outer RS(139,121) with erasures -> EccUnit (16 x 121 SBs)
  -> Hd2Demux            SB headers, CC, PES-V / PES-A / AUX-A / AUX-V reassembly -> Hd2Event
  -> TsMux               188-byte packets, PCR from tape position, PAT/PMT/SIT/DIT   -> bytes
```
`Hd2Pipeline::push_track(Hd2TrackIn) -> Vec<u8>` / `finish() -> Vec<u8>` wires the three stages
(`dvrf_io::ts::M2tWriter` writes them to a file).

## Main sync block and ECC unit

* Track = 139 main SBs, 111 bytes each: 0-1 sync, 2 ID0 (Ftyp[7:5], Trp[4:0]), 3 ID1 (= SB number),
  4 ID2 (OWP), 5..=100 payload (96 B), 101..=110 inner parity RS(109,99) over bytes 2..=100.
* SB 0..=17 hold outer parity K17..K0, SB 18..=138 hold data D120..D0 (Figure 8).
  Data SBs: byte 5 = SB header, bytes 6..=100 = 95 data bytes.
* ECC unit = 16 tracks (t = 2 * (Trp mod 8) + pair position; with ABST, t = ABST mod 16, unit =
  ABST div 16). Outer code RS(139,121), GF(256) poly 0x11D, roots alpha^0..17, 1536 codewords.
  Codeword n, array index j (0 = D120 ... 120 = D0, 121..138 = K17..K0):
  byte `b = n mod 96 + 5`, SB `s = 18 + j` (j < 121) or `j - 121`, track
  `t = (n div 96 * 5 + s * 11) mod 16`. This is the spec formula with its index `i` read as the
  polynomial power (i = 138 - j), which makes SB 0..17 parity and SB 18..138 data as in Fig. 8.
  The mapping is a bijection over the 16 x 139 x 96 bytes (unit-tested).
* Rows flagged bad (or in missing tracks) are erasures for the 96 codewords crossing them; up to
  18 per codeword are corrected (two whole missing tracks = 17-18 erasures just fit). A data SB
  is `valid` if its row was good or every codeword crossing it decoded; otherwise it is reported
  invalid and nothing derived from it is trusted.
* `EccUnitAssembler` groups tracks by unit (ABST>>4, else Trp>>3 with wrap handling), tolerates
  missing tracks, either pair order and re-reads (rows merged, good beats bad), drops tracks of
  already finished units, and emits a unit when 16 tracks are in or the next unit starts.
* Logical data order of a unit: tracks t = 0..15, SBs 18..138. The first SB (t=0, SB 18) is the
  AUX-SYS block with the ECCTB pack (keyword 50h); only its DCF bit is interpreted.

## SB header and PES reassembly

Header byte (Table 31): 000 null, 001 AUX (bit4 SBSC, CC), 010 PES-A (bit4 PET, CC), 011 PES-V
(bit4 PET, CC), 110 search (ignored). CC is 4 bit, counted per SB, independently for AUX-A,
AUX-V, PES-A, PES-V. PET = 1: byte 6 = n (1..94), data from byte 7.

* PES-A: length in the PES header (0x488 = one 1152-byte Layer II frame); done when complete.
* PES-V: `PES_packet_length = 0`; a PES ends at a partial SB or when the next PES-V SB starts with
  `00 00 01 E0`. A PES never shares an SB with another one, so this is unambiguous (ES data cannot
  contain 00 00 01 E0).
* AUX group (Pack-Unit order AUX-A, Pack-A, AUX-V, Pack-V): AUX SB = byte 6 `DCF|length`, then
  packs (keyword, 4 bytes) or (keyword, length, data) from byte 7. A group starts with an audio
  (40h) or video (44h) frame pack and continues over further AUX SBs until the next group start or
  a non-AUX SB (packs may span SBs; a group is complete when its packs parse to the byte).
  `AudioFramePack` / `VideoFramePack` (`hdv::pack`) parse ETN, number of AAUs, audio PTS, vbv_delay,
  DTS, picture type... The AUX data are muxed unchanged as private_stream_2 (BFh) PES.
* Loss handling: invalid SBs and CC jumps mark the affected stream's PES damaged; a damaged
  PES/AUX group is reported as `Hd2Event::Damaged` and *never emitted as data*; CC counters keep
  tracking so the stream resynchronises at the next PES start. DCF = 1 emits
  `Hd2Event::Discontinuity`.

## Transport stream (copied from / checked against the reference deck output)

Reference: 1080i/60 recording captured over FireWire (11 GB, first and middle MBs analysed).

| item | reference | here |
|---|---|---|
| program / PMT PID | 100 / 0x81 | same, section bytes verbatim (PAT 20 B, PMT 49 B, SIT 28 B, CRCs valid) |
| PCR PID | 0x134, adaptation-only packets (AF length 183, flags 0x10, cc = 0) | same |
| video | 0x810, type 02, E0, `PES_packet_length` 0, PES starts in a fresh packet | same, PES bytes untouched |
| audio | 0x814, type 03, C0, 1166-byte PES, 7 packets | same |
| AUX-A / AUX-V | 0x815 type A0 / 0x811 type A1, BF PES, one packet each (17 / 115 B payload) | same |
| SIT / DIT | PID 0x1F, 0x1E; registration descriptor `TSHV` in PMT; peak rate 33 Mb/s in SIT | same; DIT = `7E 70 01 FF` |
| last packet of a PES | adaptation stuffing (flags 00, 0xFF fill) | same |
| PSI cadence | PAT/PMT/SIT every ~100 ms, staggered by a third | 95 ms, staggered |
| PCR cadence | every 900900 ticks (one frame, 33.37 ms), ~579.5 packets apart | every 900900 ticks |
| DIT at start | `1E` adaptation packet (discontinuity) + DIT, cc 0/1 | same (also on discontinuities) |

No null packets and no packet-level smoothing of PES in the deck output: packets follow the tape
order (the audio PES of a Pack-Unit is spread over ~7 packets in the deck output; here they are
adjacent).

### Timing

The reference has `PCR/300 = DTS - vbv_delay` at the packet carrying the picture start code with a
mean of -0.2 ms (sd 0.25 ms, spec +-3.3 ms): the PCR clock shares the PTS/DTS time base, there is no
offset. Audio PES start about 0.3 s before their PTS, AUX-V about 3.5 frames before the DTS of its
Pack-V (the stream is in tape order, not re-timed).

Here the packet time comes from the tape: every PES carries the tape position (tracks, fractional;
SB (t, s) is at `t + (s + 0.5) / 139`) of its first and last SB, packets are stamped by linear
interpolation and released through a min-heap in tape order (watermark = earliest open PES, so
interleaving across streams is correct). A shaper enforces `188 * 8 / 33 Mb/s` minimum spacing.
`PCR = 27 MHz * (tape time) + offset`; the offset is set once so that the first packet of the first
picture lands at `DTS - vbv_delay` (vbv_delay parsed from the picture header; 0xFFFF = unknown ->
not used for anchoring). Pictures later in the stream are only measured
(`TsMuxStats::max_timing_err_90k`). If a picture is > 0.5 s off the anchor or an AUX SB carries
DCF, the mux inserts a DIT pair, sets discontinuity_indicator on the next PCR and re-anchors at the
next picture (§8.7.6). Holes of > 5 s restart the PSI/PCR schedule with a discontinuity.
Nothing is released before the first picture has anchored the clock (`finish()` flushes
everything).

Measured on the reference chunks (synthetic tape: Pack-Units placed at `DTS - vbv_delay`, pictures
contiguous within a pack): first picture of a pack within ~0.3 ms, later pictures up to 10 ms early
(artifact of the contiguous placement, mean -4.6 ms), PCR interval max 33.4 ms, PAT/PMT/SIT gaps
100 ms.

## Tests

* `ecc::rs`: RS(139,121) with up to 18 erasures / 9 errors / mixed, 19 erasures rejected, RS(109,99)
  5 errors; all existing DV tests unchanged.
* `hdv::ecc_unit`: interleave bijection, inner codewords valid, clean round trip, one missing track
  + scattered rows, two missing tracks, over-capacity flagged (never hidden), assembler unit
  splitting / duplicate merging / missing tracks.
* `hdv::tests`: synthetic ES -> SBs -> ECC units -> (erase) -> demux -> TS; bit-exact PES, CC,
  PCR/PSI cadence, damaged unit drops PES but leaves the stream consistent, DCF -> DIT + re-anchor.
* `dvrf-io/tests/hdv_reference.rs`: demux a chunk of the reference m2t, regroup into Pack-Units,
  record with `Hd2Encoder`, decode (clean and with one missing track + two erased rows per track
  per unit) and re-mux; video/audio/AUX PES identical to the reference, `ffmpeg -v error -i out.m2t
  -f null -` prints nothing. Set `DVRF_HDV_REF` (and `FFMPEG`); skipped if the file is missing.
