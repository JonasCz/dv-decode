//! End-to-end sanity check: synthetic tape tracks -> DIF frames -> .dv -> ffprobe / ffmpeg.
//! Skipped (passes) when ffprobe/ffmpeg are not on PATH.

use std::process::Command;

use dvrf_core::dif::{self, FrameOptions, VideoFill};
use dvrf_core::format::System;
use dvrf_core::track::{DecodedTrack, RowStatus};
use dvrf_io::dv::DvWriter;

/// A track whose video blocks are empty (DC-only, mid-grey) macro blocks, with VAUX/AAUX
/// SOURCE + SOURCE CONTROL packs for 525-60 / 48 kHz 16-bit stereo and silent audio.
fn grey_track(i: usize) -> DecodedTrack {
    let mut t = DecodedTrack::new();
    t.seq = Some(0);
    t.track_pair = Some((i / 2) as u8);
    for r in 0..t.audio.rows {
        let d = &mut t.audio.data[r];
        d.fill(0);
        d[..5].fill(0xFF);
        let pack: Option<[u8; 5]> = match r {
            3 => Some([0x50, 0xD4, 0x00, 0xC0, 0x80]), // AAUX SOURCE: 1600 smp, 48k, 16 bit
            4 => Some([0x51, 0x1C, 0xCF, 0xF8, 0xFF]), // AAUX SOURCE CONTROL
            _ => None,
        };
        if let Some(p) = pack {
            d[..5].copy_from_slice(&p);
        }
        t.audio.status[r] = RowStatus::Clean;
    }
    for r in 0..t.video.rows {
        let syb = 19 + r;
        let d = &mut t.video.data[r];
        d.fill(0xFF);
        if (21..=155).contains(&syb) {
            dif::write_cm(&mut d[..77], 0, 0, [0x00, 0x06]);
        } else if matches!(syb, 19 | 20 | 156) {
            // VAUX SOURCE (60h, 525-60, STYPE 0) and SOURCE CONTROL (61h)
            d[..10].copy_from_slice(&[0x60, 0xFF, 0xFF, 0x00, 0xFF, 0x61, 0x3F, 0xC8, 0xFC, 0xFF]);
            d[45..55].copy_from_slice(&[0x60, 0xFF, 0xFF, 0x00, 0xFF, 0x61, 0x3F, 0xC8, 0xFC, 0xFF]);
        }
        t.video.status[r] = RowStatus::Clean;
    }
    let fr = if i < 5 { 0x80 } else { 0 };
    for j in 0..12 {
        let mid = if matches!(j, 0 | 6 | 11) { 0 } else { 0x70 };
        t.subcode[j] = Some([fr | mid, j as u8, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
    }
    t
}

fn have(tool: &str) -> bool {
    Command::new(tool).arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

#[test]
fn ffprobe_recognizes_ntsc_dv() {
    if !have("ffprobe") || !have("ffmpeg") {
        eprintln!("ffprobe/ffmpeg not found, skipping");
        return;
    }
    let sys = System::Sd525_60;
    let tracks: Vec<DecodedTrack> = (0..10).map(grey_track).collect();
    let path = std::env::temp_dir().join(format!("dvrf_e2e_{}.dv", std::process::id()));
    let mut w = DvWriter::create(&path).unwrap();
    let mut frame = vec![0u8; dif::frame_bytes(sys)];
    for f in 0..4 {
        let mut refs: Vec<Option<&DecodedTrack>> = tracks.iter().map(Some).collect();
        if f == 3 {
            refs[3] = None; // one lost track: error blocks must still decode
        }
        let rep = dif::build_frame_with(&refs, sys, &FrameOptions { video_fill: VideoFill::ErrorCode, ..Default::default() }, &mut frame);
        assert_eq!(rep.missing_tracks, usize::from(f == 3));
        w.write_frame(&frame).unwrap();
    }
    w.finish().unwrap();

    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,pix_fmt"])
        .args(["-of", "csv=p=0"])
        .arg(&path)
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&out.stdout);
    eprintln!("ffprobe: {s}");
    assert!(s.contains("dvvideo"), "{s}");
    assert!(s.contains("720") && s.contains("480"), "{s}");
    assert!(s.contains("yuv411p"), "{s}");

    // decode all frames to Y; the first must be mid grey
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-f", "rawvideo", "-pix_fmt", "gray", "-"])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.stdout.len(), 4 * 720 * 480, "all 4 frames decode");
    let mean = out.stdout[..720 * 480].iter().map(|&x| x as f64).sum::<f64>() / (720.0 * 480.0);
    eprintln!("mean luma {mean}");
    assert!((100.0..160.0).contains(&mean), "mean luma {mean}");
}

/// Cross-check against a real DIF capture: split each frame into tape tracks with
/// `frame_to_tracks` and rebuild it; everything except the header's DFTIA (ITI data is not
/// available from the tape sectors we decode) must match byte for byte.
/// Run with `DVRF_DV_SAMPLE=path/to/file.dv cargo test -p dvrf-io -- --ignored`.
#[test]
#[ignore]
fn rebuild_real_dv_sample() {
    let Ok(path) = std::env::var("DVRF_DV_SAMPLE") else { return };
    let data = std::fs::read(&path).unwrap();
    let sys = if data[3] & 0x80 != 0 { System::Sd625_50 } else { System::Sd525_60 };
    let fb = dif::frame_bytes(sys);
    let mut out = vec![0u8; fb];
    let mut frames = 0;
    for frame in data.chunks_exact(fb).take(50) {
        let tracks = dif::frame_to_tracks(frame, sys);
        let refs: Vec<Option<&DecodedTrack>> = tracks.iter().map(Some).collect();
        dif::build_frame(&refs, sys, &mut out);
        for (i, (a, b)) in frame.iter().zip(&out).enumerate() {
            let in_seq = i % dif::SEQ_BYTES;
            if in_seq == 4 {
                assert_eq!(a & 0x0F, b & 0x0F, "APT at {i}");
                continue;
            }
            assert_eq!(a, b, "frame {frames} byte {i} (seq {}, block {}, pos {})", i / dif::SEQ_BYTES, in_seq / 80, in_seq % 80);
        }
        frames += 1;
    }
    eprintln!("{frames} frames identical");
}
