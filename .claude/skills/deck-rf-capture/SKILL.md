---
name: deck-rf-capture
description: Drive the Sony DSR-1500 deck with MarvinCaptureCLI (play, stop, search/slow/reverse modes such as 0.5x reverse) while capturing its RF with mwadc at the same time, plus the deck's own FireWire DV for comparison. Use for new dvrf test captures, baseline comparisons against the deck, and trick-play experiments.
---

# Deck control + simultaneous RF capture

Hardware (2026-11-30):
- **Deck:** Sony DSR-1500. Its post-EQ RF testpoint goes to Magewell Pro Capture card `--device 0`, Component Y jack. Its FireWire goes to a Pinnacle Studio 500-USB.
- **Device:** pass the 500-USB by its serial, `-d FB82AD03128D3000` (recorded 2026-12-01). USB ids such as `usb:2-1` change with the port, so don't use them. The other box on this machine, a 510-USB (serial `0E733500128D3000`), is not the deck's. The user may name a different device later; then use theirs. To list the attached devices and their serials, run `MarvinCaptureCLI.exe --help` (the list is at the end).
- **Tools:**
  - MarvinCaptureCLI: `C:\Users\Jonas\Desktop\MarvinCapture\build\windows-x86_64\dist\MarvinCaptureCLI.exe`
  - mwadc: `C:\Users\Jonas\Desktop\mwadc\dist\mwadc.exe`
- **Where captures go:** `H:\dv-decode-test` (SATA SSD). 80 MSPS s16 is 160 MB/s, about 9.6 GB a minute.

## Deck control (MarvinCaptureCLI)

Arguments run left to right. Transport actions return once the deck accepts them; a `--wait` waits for something to happen. Settings (`--overwrite`, `--log`) must come before the first action.

```powershell
$M = "C:\Users\Jonas\Desktop\MarvinCapture\build\windows-x86_64\dist\MarvinCaptureCLI.exe"
$DEV = "FB82AD03128D3000"                     # the 500-USB's serial, or the device the user names
& $M -d $DEV --list-play-modes            # SPECIFIC INQUIRY of all 40 modes; does not move the tape
& $M -d $DEV --play --wait timecode=00:03:00:00 --stop
& $M -d $DEV --play-mode slow-rev-1 --wait wallclock=00:00:10 --stop
```

`--play-mode NAME` (case-insensitive):

| Group | Names |
|---|---|
| Forward | `next-frame`, `slowest-fwd`, `slow-fwd-6` … `slow-fwd-1`, `x1`, `ff-1` … `ff-6`, `fastest-fwd` |
| Reverse | `prev-frame`, `slowest-rev`, `slow-rev-6` … `slow-rev-1`, `x1-rev`, `fr-1` … `fr-6`, `fastest-rev` |
| Other | `forward`, `forward-pause`, `reverse`, `reverse-pause` |
| Wind | `wind-ff`, `wind-rew`, `wind-hs-rew`, `wind-stop` |

- **Raw operands:** `--avc-play 0xNN` and `--avc-wind 0xNN`.
- **Errors:** a mode the deck refuses or lacks exits with code 3.
- **Timecode in reverse:** after a reverse mode, `timecode=` waits count downward.
- **What the DSR-1500 supports:** all 36 PLAY operands; WIND stop, rewind and fast forward, but not high-speed rewind.

Speeds measured on the DSR-1500:

| Mode | Operand | Speed |
|---|---|---|
| `slow-rev-1` | C3 47 | ≈ 0.5x reverse (≈ 13 frames/s back) |
| `slowest-rev` | C3 41 | ≈ 1/30x reverse |
| `x1-rev` | C3 48 | 1x reverse |
| `slow-fwd-1` | C3 37 | forward counterpart of `slow-rev-1`, presumably ≈ 0.5x (not measured yet) |

Gotchas:
- **Remote mode:** the deck must accept remote control. If PLAY comes back `REJECTED` (AV/C `c3 75`), it is in local mode; ask the user to switch it.
- **RF muting:** the RF testpoint carries only deck noise (RMS ≈ 2700 on s16) whenever the tape is not playing. That covers threading after a stop (several seconds) and the switch between modes (about 1 s). Start the RF capture early and trim later.
- **Timecode separator:** PAL timecode prints with `;` on this deck (it sets the drop-frame bit). Use `:` in waits anyway.
- **Stop the tape when done:** end every deck script with `--stop`, and stop playback whenever it isn't needed (between experiments, while decoding). Don't leave the deck playing or paused. Play the whole tape through only when the user asks for it.
- **Archival tapes:** keep tape movement small. No long winds, no eject.

## Simultaneous RF + DV capture

Start mwadc in the background first, with a duration that covers the whole deck sequence. Then run the deck script, which can also capture the deck's own DV with `--capture`.

```bash
cd /h/dv-decode-test
M=/c/Users/Jonas/Desktop/MarvinCapture/build/windows-x86_64/dist/MarvinCaptureCLI.exe
W=/c/Users/Jonas/Desktop/mwadc/dist/mwadc.exe
($W --device 0 --sample-rate 80 --in1 component-y --in1-adc ADC0 \
    --in1-file rev_rf.s16 --stop-after 00:00:34 --overwrite > rev_rf.log 2>&1 &)
sleep 1
DEV=FB82AD03128D3000   # the 500-USB's serial, or the device the user names
$M -d $DEV --overwrite --log rev_dv.log \
   --play --wait wallclock=00:00:06 \
   --play-mode slow-rev-1 --capture rev05_ref.dv --wait wallclock=00:00:24 --stop
sleep 6; tr '\r' '\n' < rev_rf.log | grep captured   # want "nothing lost"
```

- **Plain baseline:** use `--play --capture base_ref.dv --wait captured=00:01:00 --stop` and mwadc `--stop-after 00:01:15`. The RF must also cover the few seconds the deck takes to start playing; they are muted.
- **mwadc's output:** the RF file always keeps its full length. Lost card frames are filled with the centre code and reported on stderr; check for `nothing lost`.
- **Card frame drops:** the first short capture after the card has been idle sometimes loses card frames. Look at the log, and re-run if needed.
- **Input level:** default gain (31) peaks around ±26,000 with almost no clipping (fraction ≈ 1e-5).
- **Finding where the RF is real:** an RMS timeline shows it, since the RF is muted while the deck is not playing.

```bash
python -c "import numpy as np; x=np.memmap('rev_rf.s16',np.int16,'r'); fs=80e6; print(' '.join(f'{t}:{x[int(t*fs):int(t*fs)+800000].astype(float).std()/1e3:.1f}' for t in range(0,int(len(x)/fs))))"
```

## Decoding

The testpoint signal is already integrated (NRZ domain), and dvrf auto-detects it (`input: nrz`).

```powershell
dvrf decode base_rf.s16 --pal -o base_dvrf          # normal play
dvrf decode rev_rf.s16 --pal --input nrz --skip 17 --scan-agnostic --run-file rev.run -o rev_dvrf
```

- **Auto-detect pitfall:** if the capture starts with muted RF, auto-detection sees deck noise and picks `head` (kurtosis ≈ 32). Pass `--input nrz`, or `--skip` past the muted part.
- **Trick play** (slow, reverse, search) needs `--scan-agnostic`, which places each sync block by its own ID. `--run-file` assembles the output in tape order for any direction of play. `--trickplay F` / `--merge-trick F` save the blocks of one run and merge them into another.
- **Comparing with the deck:** line frames up by subcode timecode, compare payload bytes from 3 on, and deshuffle the audio before judging it. The deck mutes or holds-and-repeats damaged audio, and that is not better than dvrf's output. Details are in memory `dvrf-dsr1500-testpoint` and in `ARCHITECTURE.md`.
