#!/usr/bin/env python3
"""Extract reproducible release-oriented metrics from an audio file and optionally fill a release kit template.

Requires Python 3.10 or later. All processing is local; no network or API is used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if sys.version_info < (3, 10):
    raise SystemExit("Artist Release Kit requires Python 3.10 or later.")

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import lfilter

try:
    from rich.console import Console
    from rich.table import Table
    from rich.progress import Progress, SpinnerColumn, TextColumn
    RICH = True
except ImportError:
    RICH = False

console = Console() if RICH else None

# Streaming platforms typically normalize around this integrated loudness.
# A true-peak ceiling of -1 dBTP or lower is a common delivery target.
LOUDNESS_NOTE = (
    "Streaming platforms typically normalize around -14 LUFS. "
    "A true-peak ceiling of -1 dBTP or lower is a common delivery target."
)


def k_weighting_filters(fs: float):
    """Return (b, a) pairs for the two ITU-R BS.1770-4 K-weighting stages."""
    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = np.tan(np.pi * f0 / fs)
    Vh = 10 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    s1_b = np.array([
        (Vh + Vb * K / Q + K * K) / a0,
        2.0 * (K * K - Vh) / a0,
        (Vh - Vb * K / Q + K * K) / a0,
    ], dtype=np.float64)
    s1_a = np.array([
        1.0,
        2.0 * (K * K - 1.0) / a0,
        (1.0 - K / Q + K * K) / a0,
    ], dtype=np.float64)

    # RLB high-pass. The numerator is left unnormalized so the 48 kHz
    # coefficients match the published ITU-R BS.1770-4 values (b = [1, -2, 1]).
    f0 = 38.13547087602444
    Q = 0.5003270373238773
    K = np.tan(np.pi * f0 / fs)
    a0 = 1.0 + K / Q + K * K
    s2_b = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    s2_a = np.array([
        1.0,
        2.0 * (K * K - 1.0) / a0,
        (1.0 - K / Q + K * K) / a0,
    ], dtype=np.float64)
    return (s1_b, s1_a), (s2_b, s2_a)


def k_weight(x: np.ndarray, fs: float) -> np.ndarray:
    (s1_b, s1_a), (s2_b, s2_a) = k_weighting_filters(fs)
    return lfilter(s2_b, s2_a, lfilter(s1_b, s1_a, x))


def channel_weights(nch: int) -> np.ndarray:
    """ITU-R BS.1770 channel weights. LFE (index 3 in a 5.1 layout) is excluded."""
    w = np.ones(nch, dtype=np.float64)
    if nch == 5:
        w[3] = 1.41
        w[4] = 1.41
    elif nch >= 6:
        w[3] = 0.0
        w[4] = 1.41
        w[5] = 1.41
    return w


def _loudness(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return -0.691 + 10.0 * np.log10(np.maximum(z, 1e-30))


def integrated_lufs(audio: np.ndarray, fs: int) -> float | None:
    """Gated integrated loudness in LUFS (ITU-R BS.1770-4)."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n, nch = x.shape
    hop = int(round(fs * 0.1))
    if hop < 1 or n < hop * 4:
        return None
    n_seg = n // hop
    weights = channel_weights(nch)
    energy = np.zeros(n_seg, dtype=np.float64)
    for ch in range(nch):
        if weights[ch] == 0.0:
            continue
        z = k_weight(x[:, ch], fs)
        seg = z[: n_seg * hop].reshape(n_seg, hop)
        energy += weights[ch] * np.mean(seg * seg, axis=1)
    if n_seg < 4:
        return None
    mom = np.convolve(energy, np.ones(4, dtype=np.float64) / 4.0, mode="valid")
    level = _loudness(mom)
    gated = mom[level > -70.0]
    if gated.size == 0:
        return None
    relative = float(_loudness(np.mean(gated))) - 10.0
    passed = gated[_loudness(gated) > relative]
    if passed.size == 0:
        return None
    return float(_loudness(np.mean(passed)))


def true_peak_dbtp(audio: np.ndarray, fs: int) -> float | None:
    """True peak in dBTP using a 4× (or 2× at ≥ 96 kHz) windowed-sinc interpolator."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n, nch = x.shape
    nch_use = min(nch, 2)
    peak = float(np.max(np.abs(x[:, :nch_use]))) if n else 0.0
    if fs < 96000:
        oversample = 4
    elif fs < 192000:
        oversample = 2
    else:
        oversample = 1
    true_peak = peak
    taps = 24
    if oversample > 1 and n > 2 * taps:
        phases = []
        for phase in range(1, oversample):
            frac = phase / oversample
            coeff = np.empty(2 * taps, dtype=np.float64)
            for k in range(2 * taps):
                d = k - (taps - 1) - frac
                sx = np.pi * d
                sinc = 1.0 if sx == 0.0 else np.sin(sx) / sx
                window = 0.5 + 0.5 * np.cos(np.pi * (d / (taps + 0.5)))
                coeff[k] = sinc * window
            phases.append(coeff)
        for ch in range(nch_use):
            sig = x[:, ch]
            for coeff in phases:
                interp = np.convolve(sig, coeff[::-1], mode="valid")
                true_peak = max(true_peak, float(np.max(np.abs(interp))))
    if true_peak <= 0.0:
        return None
    return float(20.0 * np.log10(true_peak))


def load_multichannel(path: Path) -> tuple[np.ndarray, int]:
    """Load the original channels and sample rate for loudness measurement."""
    try:
        audio, fs = sf.read(str(path), always_2d=True, dtype="float64")
        return np.asarray(audio, dtype=np.float64), int(fs)
    except Exception:
        y, sr = librosa.load(str(path), sr=None, mono=False)
        if y.ndim == 1:
            audio = y[:, None]
        else:
            audio = y.T
        return np.asarray(audio, dtype=np.float64), int(sr)


def format_lufs(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.1f}"


def format_dbtp(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.1f}"


def key_candidates(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    chroma = (chroma - chroma.mean()) / (chroma.std() + 1e-9)
    result = []
    for i, note in enumerate(notes):
        for profile, mode in ((major, 'major'), (minor, 'minor')):
            shifted = np.roll(profile, i)
            shifted = (shifted - shifted.mean()) / (shifted.std() + 1e-9)
            score = float(chroma @ shifted)
            result.append({'key': f'{note} {mode}', 'score': score})
    ranked = sorted(result, key=lambda x: x['score'], reverse=True)
    if ranked:
        top = ranked[0]['score']
        second = ranked[1]['score'] if len(ranked) > 1 else 0
        gap = max(top - second, 0)
        confidence = min(100, max(0, int(50 + gap * 40)))
        for r in ranked:
            r['confidence_pct'] = confidence if r is ranked[0] else max(0, confidence - 15)
    return ranked


def format_duration(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def fill_template(template_path: Path, output_path: Path, metrics: dict, lyrics: str | None, extras: dict):
    text = template_path.read_text(encoding='utf-8')
    top_key = metrics['key_candidates'][0] if metrics.get('key_candidates') else {}
    key_str = top_key.get('key', 'unknown')
    conf = top_key.get('confidence_pct', 0)
    replacements = {
        '{{BPM}}': f"{metrics['tempo_bpm']:.1f}",
        '{{KEY}}': f"{key_str} (est. {conf}%)",
        '{{DURATION}}': format_duration(metrics['duration_seconds']),
        '{{FORMAT}}': Path(metrics['file']).suffix.lstrip('.').upper() or 'AUDIO',
        '{{ORGANIZED_LYRICS}}': lyrics or '{{ORGANIZED_LYRICS}}',
        '{{LUFS}}': format_lufs(metrics.get('integrated_lufs')),
        '{{TRUE_PEAK}}': format_dbtp(metrics.get('true_peak_dbtp')),
        '{{LOUDNESS_NOTE}}': metrics.get('loudness_note') or LOUDNESS_NOTE,
    }
    replacements.update({f'{{{{{k}}}}}' : str(v) for k, v in extras.items()})
    for k, v in replacements.items():
        text = text.replace(k, v)
    output_path.write_text(text, encoding='utf-8')
    return output_path


def analyze(audio_path: Path) -> dict:
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    rms = float(np.mean(librosa.feature.rms(y=y)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    tempo_value = librosa.beat.beat_track(y=y, sr=sr)[0]
    tempo = float(np.asarray(tempo_value).reshape(-1)[0])
    duration = float(librosa.get_duration(y=y, sr=sr))
    keys = key_candidates(y, sr)[:6]

    wide, wide_sr = load_multichannel(audio_path)
    lufs = integrated_lufs(wide, wide_sr)
    true_peak = true_peak_dbtp(wide, wide_sr)

    return {
        'file': str(audio_path),
        'sample_rate_hz': int(sr),
        'duration_seconds': duration,
        'tempo_bpm': tempo,
        'rms_energy': rms,
        'spectral_centroid_hz': centroid,
        'key_candidates': keys,
        'integrated_lufs': None if lufs is None else round(lufs, 2),
        'true_peak_dbtp': None if true_peak is None else round(true_peak, 2),
        'loudness_note': LOUDNESS_NOTE,
    }


def print_table(metrics: dict) -> None:
    table = Table(title="SERTAI Release Metrics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Duration", format_duration(metrics['duration_seconds']))
    table.add_row("Tempo", f"{metrics['tempo_bpm']:.1f} BPM")
    table.add_row("RMS Energy", f"{metrics['rms_energy']:.4f}")
    table.add_row("Spectral Centroid", f"{metrics['spectral_centroid_hz']:.0f} Hz")
    keys = metrics.get('key_candidates') or []
    if keys:
        top = keys[0]
        table.add_row("Estimated Key", f"{top['key']} ({top.get('confidence_pct', 0)}%)")
    table.add_row("Integrated Loudness", f"{format_lufs(metrics.get('integrated_lufs'))} LUFS")
    table.add_row("True Peak", f"{format_dbtp(metrics.get('true_peak_dbtp'))} dBTP")
    console.print(table)
    console.print(f"[dim]{metrics.get('loudness_note') or LOUDNESS_NOTE}[/dim]")


def main():
    parser = argparse.ArgumentParser(description="SERTAI Release Kit — audio analysis")
    parser.add_argument('audio', type=Path, help="Audio file (wav/mp3/flac)")
    parser.add_argument('--json', type=Path, help="Write metrics JSON")
    parser.add_argument('--template', type=Path, help="Release kit template to fill")
    parser.add_argument('--output', type=Path, help="Output filled Markdown")
    parser.add_argument('--lyrics', type=Path, help="Optional lyrics text file")
    parser.add_argument('--artist', default='{{ARTIST}}')
    parser.add_argument('--title', default='{{TITLE}}')
    parser.add_argument('--track-number', default='{{TRACK_NUMBER}}')
    args = parser.parse_args()

    if RICH:
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
            task = progress.add_task("Analyzing audio…", total=None)
            output = analyze(args.audio)
            progress.update(task, description="Done")
    else:
        output = analyze(args.audio)

    text = json.dumps(output, indent=2)
    if args.json:
        args.json.write_text(text + '\n', encoding='utf-8')

    if RICH:
        print_table(output)
    else:
        print(text)

    if args.template and args.output:
        lyrics = args.lyrics.read_text(encoding='utf-8') if args.lyrics and args.lyrics.exists() else None
        extras = {
            'ARTIST': args.artist,
            'TITLE': args.title,
            'TRACK_NUMBER': args.track_number,
        }
        filled = fill_template(args.template, args.output, output, lyrics, extras)
        msg = f"Release kit written to {filled}"
        if RICH:
            console.print(f"[green]{msg}[/green]")
        else:
            print(msg)


if __name__ == '__main__':
    main()
