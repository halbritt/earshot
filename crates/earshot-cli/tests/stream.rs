//! `earshot stream` end to end: raw frames on standard input, PCM16 on standard output.
use std::f64::consts::PI;
use std::io::Write;
use std::process::{Command, Stdio};

const HOP: usize = 256;

// 64 hops (1.024 s) in the layout of the ReSpeaker description: eight 32-bit channels, a
// 1 kHz tone on the six microphones, and the speaker's loopback on channel 6 in hops 20 to 23.
fn take() -> Vec<u8> {
    let mut raw = Vec::new();
    for f in 0..64 * HOP {
        let tone = (0.25 * (2.0 * PI * 1000.0 * f as f64 / 16000.0).sin() * 2_147_483_647.0) as i32;
        let loopback = if (20..24).contains(&(f / HOP)) { tone } else { 0 };
        for v in [tone, tone, tone, tone, tone, tone, loopback, 0] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    raw
}

fn stream(args: &[&str], raw: Vec<u8>) -> Vec<u8> {
    let array = concat!(env!("CARGO_MANIFEST_DIR"), "/../../arrays/respeaker-core-v2.toml");
    let mut child = Command::new(env!("CARGO_BIN_EXE_earshot"))
        .args(["stream", "--array", array, "--steer", "0"])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&raw));
    let out = child.wait_with_output().unwrap();
    writer.join().unwrap().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    out.stdout
}

#[test]
fn mute_playback_silences_the_devices_own_sound_and_keeps_the_length() {
    let plain = stream(&[], take());
    let muted = stream(&["--mute-playback"], take());
    assert_eq!(plain.len(), 63 * HOP * 2);
    assert_eq!(muted.len(), plain.len());
    // silent from hop 20, the first that plays, to hop 23 + 32; the same sound elsewhere
    let (from, to) = (20 * HOP * 2, 56 * HOP * 2);
    assert!(muted[from..to].iter().all(|&b| b == 0));
    assert!(plain[from..to].iter().any(|&b| b != 0));
    assert_eq!(muted[..from], plain[..from]);
    assert_eq!(muted[to..], plain[to..]);
    assert!(muted[from - HOP * 2..from].iter().any(|&b| b != 0));
    assert!(muted[to..to + HOP * 2].iter().any(|&b| b != 0));
}
