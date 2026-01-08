# Jazz Piano Analyzer

A tool for analyzing soft jazz piano recordings - separating chord voicings from melodic lead lines and identifying chord symbols.

## Status

**v2.0** - Major improvements to accuracy and robustness:

- Chord detection with onset-based melody filtering (60-90% confidence)
- Melody detection with hybrid CQT/pYIN and octave error correction
- 40+ jazz chord templates (maj7, min7, dom7, sus, dim, altered, extensions)
- Comprehensive test suite (56 tests)

### v2.0 Changes
- Onset-based melody filtering for chord detection
- Hybrid CQT/pYIN pitch tracking for melody
- Octave error correction based on melodic context
- Chord transition smoothing
- Comprehensive edge case handling
- Full test suite with pytest

## Quick Start: YouTube to Analysis

Here's a complete walkthrough from finding a jazz piano clip to viewing your results:

### 1. Find a YouTube Video

Find a solo jazz piano performance. Trio/quartet recordings work too, but solo piano gives cleanest results. Good search terms: "jazz piano solo", "Bill Evans solo", "Oscar Peterson solo piano".

### 2. Extract Audio

```bash
# Extract a 30-second segment starting at 1:05
python extract_audio.py "https://youtu.be/YOUR_VIDEO_ID" --start 65 --end 95 -o audio/my_sample.wav
```

### 3. Analyze Chords

```bash
python analyze.py audio/my_sample.wav -o output/
```

Output:
```
Loading: audio/my_sample.wav
Duration: 30.00s, Sample rate: 22050
Detecting chord boundaries...
Found 15 segments
Analyzing segments (chord register C2-C5, melody filtered)...
  [0:00.00 - 0:02.10] Cmaj7        (81%) [maj7] [M]
  [0:02.10 - 0:04.35] Dm7          (77%) [min] [M]
  [0:04.35 - 0:06.80] G7      /B   (72%) [dom] [M]
  ...
```

The `[M]` marker means melody notes were filtered from that segment.

### 4. Analyze Melody

```bash
python melody_analyzer.py audio/my_sample.wav -o output/
```

Output:
```
Loading: audio/my_sample.wav
Melody range: C3 to C6 (131-1046 Hz)
Pitch method: hybrid
Detecting melody onsets...
Found 45 potential melody notes
Estimating pitches...
    1.20s: E5   (MIDI 76) [92%] cqt
    1.85s: D5   (MIDI 74) [88%] cqt
    2.30s: C5   (MIDI 72) [95%] pyin_corrected
    ...
Grouped into 6 phrases
```

### 5. View Results

Check your output files:

```bash
cat output/sample_chords.txt      # Simple chord chart
cat output/sample_detailed.txt    # Detailed analysis with alternatives
cat output/sample_melody.txt      # Melody sequence and phrases
cat output/sample_melody_detailed.txt  # Intervals and phrase analysis
```

## Approach

Uses register-based separation with melody filtering:
- **Chords**: Analyzed from C2-C5 (~65-523 Hz) with melody note attenuation
- **Melody**: Analyzed from C3-C6 (~131-1047 Hz) with hybrid pitch detection
- **Bass**: Detected via Harmonic Product Spectrum (40-150 Hz)

Jazz chord matching uses 40+ chord templates with:
- Temporal stability weighting
- Bass note detection and root confirmation
- Transition smoothing between chords
- Automatic melody filtering

## Command Reference

### analyze.py

```bash
python analyze.py audio/sample.wav -o output/
```

Options:
- `-o, --output`: Output directory (default: output)
- `--min-confidence`: Confidence threshold (default: 0.25)
- `--min-segment`: Minimum segment duration in seconds (default: 1.5)

### melody_analyzer.py

```bash
python melody_analyzer.py audio/sample.wav -o output/
```

Options:
- `-o, --output`: Output directory (default: output)
- `--sensitivity`: Onset detection: low, normal, high (default: normal)
- `--pyin`: Use pYIN only for pitch estimation (slower, sometimes more accurate)
- `--no-hybrid`: Disable hybrid mode, use CQT only
- `--fmin/--fmax`: Frequency range in Hz

### extract_audio.py

```bash
python extract_audio.py "https://youtu.be/VIDEO_ID" --start 30 --end 60 -o audio/sample.wav
```

Options:
- `--start`: Start time in seconds
- `--end`: End time in seconds
- `-o`: Output file path

## Installation

```bash
pip install -r requirements.txt
```

Requires: librosa, numpy, scipy, yt-dlp

## Testing

```bash
pip install pytest soundfile
pytest tests/ -v
```

## Project Structure

```
jazz-piano-analyzer/
├── analyze.py           # Chord analysis with melody filtering
├── melody_analyzer.py   # Melody extraction with hybrid pitch
├── chord_templates.py   # 40+ jazz chord templates
├── extract_audio.py     # YouTube audio extraction
├── requirements.txt
├── pytest.ini
└── tests/
    └── test_analyzer.py # 56 unit/integration tests
```

## License

MIT
