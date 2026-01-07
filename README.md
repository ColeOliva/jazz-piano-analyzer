# Jazz Piano Analyzer

A work-in-progress tool for analyzing soft jazz piano recordings - separating chord voicings from melodic lead lines and identifying chord symbols.

## Status: Experimental 🚧

This project is in early development. Core functionality works but accuracy needs refinement:

- **Chord detection**: Working (76-92% confidence), uses register-based separation (C2-C5)
- **Melody detection**: Working, but pitch accuracy needs improvement in overlapping registers
- **Known issues**:
  - Melody notes in C3-C5 range can bleed into chord detection
  - Onset detection may miss some notes or pick up chord tones as melody
  - Confidence scores don't always reflect actual accuracy

## Approach

Uses **register-based separation**:
- **Chords**: Analyzed from C2-C5 (~65-523 Hz) with stability weighting
- **Melody**: Analyzed from C3-C6 (~131-1047 Hz) with onset detection

Jazz chord matching uses 40+ chord templates (maj7, min7, dom7, sus, dim, altered, etc.) with bass note detection via Harmonic Product Spectrum.

## Usage

```bash
# Extract audio segment from YouTube
python extract_audio.py "https://youtu.be/VIDEO_ID" --start 32 --end 55 -o audio/sample.wav

# Analyze chords (C2-C5 register)
python analyze.py audio/sample.wav -o output/

# Analyze melody (C3-C6 register)
python melody_analyzer.py audio/sample.wav -o output/

# Melody with higher onset sensitivity
python melody_analyzer.py audio/sample.wav -o output/ --sensitivity high
```

## Output Files

- `sample_chords.txt` - Chord chart with timestamps and confidence
- `sample_detailed.txt` - Detailed chord analysis with alternatives
- `sample_melody.txt` - Melody note sequence with phrases
- `sample_melody_detailed.txt` - Melody with intervals

## Installation

```bash
pip install -r requirements.txt
```

Requires: librosa, numpy, scipy, matplotlib, yt-dlp (for YouTube extraction)

## Future Improvements

- [ ] Onset-based melody filtering for chord detection
- [ ] Better pitch tracking for melody (hybrid CQT/pYIN)
- [ ] Adjustable register boundaries
- [ ] MIDI export
- [ ] Visualization

## License

MIT
