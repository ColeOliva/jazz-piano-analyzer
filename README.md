# Jazz Piano Analyzer

A tool for analyzing soft jazz piano recordings - separating sustained chord voicings from melodic lead lines and identifying chord symbols.

## Problem

Standard music transcription tools produce "MIDI bloat" when processing soft, sustained jazz piano because they:
- Trigger note events on every detected onset
- Don't distinguish between comping (chords) and lead voice (melody)
- Are trained on classical piano, not jazz voicings

## Approach

This tool uses a **separation-first** strategy:

1. **Stable/Transient Separation** - Separate sustained harmonic content (chords) from transient melodic content (lead voice)
2. **Chord Analysis** - Match stable components against jazz chord templates using chroma features
3. **Melody Extraction** - Transcribe only the transient/melodic component

## Usage

```bash
# Extract audio segment from YouTube
python extract_audio.py "https://youtu.be/VIDEO_ID" --start 32 --end 55 -o audio/sample.wav

# Analyze
python analyze.py audio/sample.wav -o output/
```

## Output

- `chords.txt` - Chord chart with timestamps
- `melody.mid` - MIDI file of lead voice only (optional)
- `analysis.png` - Visualization of separation

## Installation

```bash
pip install -r requirements.txt
```

## License

MIT
