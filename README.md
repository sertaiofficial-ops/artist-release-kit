# Artist Release Kit

No API, no cloud, and no account. Run one local command and turn a track into a distributor-ready release kit.

Artist Release Kit measures the parts of a song that can be read from the audio file itself, then fills a Markdown release template you can complete and send to a distributor.

## What it measures

From a WAV, FLAC, or MP3 file, the analyzer reports:

- Duration and sample rate
- Tempo (BPM)
- Estimated musical key, with a confidence percentage
- RMS energy and spectral centroid (brightness)
- Integrated loudness in LUFS, using ITU-R BS.1770-4 (K-weighting and gating)
- True peak in dBTP, from 4× oversampled audio (2× at 96 kHz and above)

It also writes a short delivery note: streaming platforms typically normalize around -14 LUFS, and a true-peak ceiling of -1 dBTP or lower is a common target.

## Quick start

Requires **Python 3.10 or later**. Everything runs on your machine.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Basic analysis
python analyze_audio_release.py your-track.wav --json metrics.json

# Fill a release kit
python analyze_audio_release.py your-track.wav \
  --template templates/release_kit_template.md \
  --output release-kit.md \
  --lyrics lyrics.txt \
  --artist "Artist Name" \
  --title "Track Name" \
  --track-number "1"
```

Use the JSON output or the filled Markdown. Creative fields in the template (pitches, captions, descriptions) are left for you to write.

## Example output

The files in [`examples/`](examples/) were produced from a published SERTAI track, *Forest FLY*. Lyrics are not included.

- Filled release kit: [examples/example-release-kit.md](examples/example-release-kit.md)
- Metrics JSON: [examples/metrics.json](examples/metrics.json)

![Release metrics printed in the terminal](examples/terminal.png)

## Requirements

- Python 3.10 or later
- Packages listed in `requirements.txt`: librosa, numpy, scipy, soundfile, and rich
- No network access, API key, or cloud account

## Honest notes

- The reported key is an algorithmic **estimate**, not a guarantee. Confirm it in a DAW when the release depends on it.
- Tempo detection can land on half or double the intended BPM.
- Loudness and true-peak figures follow ITU-R BS.1770-4 and are intended to sit close to a broadcast meter, but they are not a substitute for a certified mastering meter.
- This tool does not write metadata into the audio file and does not upload anything.

## License

[MIT License](LICENSE). © 2026 SERTAI LAB.

**SERTAI LAB** · [sertaiofficial.com](https://sertaiofficial.com)
