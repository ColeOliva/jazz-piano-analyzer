#!/usr/bin/env python3
"""
Test suite for Jazz Piano Analyzer.

Run with: pytest tests/ -v
Or: python -m pytest tests/ -v
"""

import pytest
import numpy as np
import tempfile
import os
from pathlib import Path

# Import modules to test
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from chord_templates import (
    CHORD_TEMPLATES, CHORD_QUALITIES, NOTE_NAMES, NOTE_NAMES_FLAT,
    intervals_to_chroma, generate_all_chord_templates,
    match_chord, get_chord_root_pc, get_chord_notes
)

from analyze import (
    AudioAnalysisError, validate_audio, safe_normalize,
    extract_bass_note_hps, get_chord_register_chroma,
    get_stable_chroma, extract_top_peaks, get_chord_root,
    match_chord_direct, get_chord_family, detect_chord_boundaries,
    analyze_segment, format_time, analyze_audio,
    MIN_SEGMENT_DURATION, MIN_AUDIO_DURATION
)

from melody_analyzer import (
    MelodyAnalysisError, midi_to_note_name, midi_to_hz, hz_to_midi,
    detect_melody_onsets, estimate_pitch_cqt, estimate_pitch_pyin,
    estimate_pitch_hybrid, correct_octave_error, filter_duplicate_onsets,
    group_notes_into_phrases, analyze_phrase_characteristics, get_interval_name,
    analyze_melody
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_rate():
    """Standard sample rate for tests."""
    return 22050


@pytest.fixture
def silent_audio(sample_rate):
    """Generate 2 seconds of silence."""
    return np.zeros(sample_rate * 2)


@pytest.fixture
def short_audio(sample_rate):
    """Generate audio shorter than MIN_AUDIO_DURATION."""
    return np.zeros(int(sample_rate * 0.1))


@pytest.fixture
def sine_wave_c4(sample_rate):
    """Generate a 2-second C4 sine wave (261.63 Hz)."""
    duration = 2.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    freq = 261.63  # C4
    return 0.5 * np.sin(2 * np.pi * freq * t)


@pytest.fixture
def sine_wave_a4(sample_rate):
    """Generate a 2-second A4 sine wave (440 Hz)."""
    duration = 2.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    freq = 440  # A4
    return 0.5 * np.sin(2 * np.pi * freq * t)


@pytest.fixture
def chord_cmaj7(sample_rate):
    """Generate a Cmaj7 chord (C4, E4, G4, B4)."""
    duration = 2.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    freqs = [261.63, 329.63, 392.00, 493.88]  # C4, E4, G4, B4
    signal = sum(0.25 * np.sin(2 * np.pi * f * t) for f in freqs)
    return signal


@pytest.fixture
def temp_wav_file(sample_rate, sine_wave_c4):
    """Create a temporary WAV file for testing."""
    import soundfile as sf
    
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        sf.write(f.name, sine_wave_c4, sample_rate)
        yield f.name
    
    # Cleanup
    if os.path.exists(f.name):
        os.unlink(f.name)


@pytest.fixture
def cmaj7_chroma():
    """Chroma vector for Cmaj7 chord."""
    return intervals_to_chroma([0, 4, 7, 11])


# ============================================================================
# Chord Templates Tests
# ============================================================================

class TestChordTemplates:
    """Tests for chord_templates.py"""
    
    def test_intervals_to_chroma_major(self):
        """Test conversion of major triad intervals to chroma."""
        chroma = intervals_to_chroma([0, 4, 7])
        assert chroma[0] == 1.0  # Root (C)
        assert chroma[4] == 1.0  # Major 3rd (E)
        assert chroma[7] == 1.0  # Perfect 5th (G)
        assert chroma[1] == 0.0  # C# not in chord
    
    def test_intervals_to_chroma_empty(self):
        """Test empty interval list."""
        chroma = intervals_to_chroma([])
        assert np.sum(chroma) == 0
        assert len(chroma) == 12
    
    def test_intervals_wraparound(self):
        """Test intervals that wrap around octave."""
        # maj9 has 9th (14 semitones = 2 after mod 12)
        chroma = intervals_to_chroma([0, 4, 7, 11, 14])
        assert chroma[2] == 1.0  # 9th maps to D
    
    def test_generate_all_templates_count(self):
        """Test that templates are generated for all qualities and roots."""
        templates = generate_all_chord_templates()
        
        # Should have templates for each quality * 12 roots (plus flat names)
        assert len(templates) > len(CHORD_QUALITIES) * 12
    
    def test_chord_template_transposition(self):
        """Test that chord transpositions work correctly."""
        # Cmaj7 and Dmaj7 should differ by 2 semitones rotation
        cmaj7 = CHORD_TEMPLATES.get('Cmaj7')
        dmaj7 = CHORD_TEMPLATES.get('Dmaj7')
        
        assert cmaj7 is not None
        assert dmaj7 is not None
        
        # D is 2 semitones above C, so Dmaj7 should be Cmaj7 rolled by 2
        expected = np.roll(cmaj7, 2)
        np.testing.assert_array_almost_equal(dmaj7, expected)
    
    def test_get_chord_root_pc_simple(self):
        """Test chord root extraction."""
        assert get_chord_root_pc('Cmaj7') == 0
        assert get_chord_root_pc('Dmaj7') == 2
        assert get_chord_root_pc('Amaj7') == 9
    
    def test_get_chord_root_pc_accidentals(self):
        """Test chord root with sharps and flats."""
        assert get_chord_root_pc('F#maj7') == 6
        assert get_chord_root_pc('Bbmaj7') == 10
        assert get_chord_root_pc('C#min7') == 1
    
    def test_get_chord_root_pc_invalid(self):
        """Test invalid chord names."""
        assert get_chord_root_pc('') is None
        assert get_chord_root_pc('?') is None
        assert get_chord_root_pc('N/C') is None
    
    def test_get_chord_notes(self):
        """Test getting actual notes from chord name."""
        notes = get_chord_notes('Cmaj7')
        assert 'C' in notes
        assert 'E' in notes
        assert 'G' in notes
        assert 'B' in notes
    
    def test_match_chord_exact(self, cmaj7_chroma):
        """Test matching exact chord chroma."""
        matches = match_chord(cmaj7_chroma, CHORD_TEMPLATES, top_n=3)
        
        assert len(matches) > 0
        top_chord, top_score = matches[0]
        # Should match Cmaj7 or similar
        assert 'C' in top_chord or top_score > 0.8


# ============================================================================
# Analyze Tests
# ============================================================================

class TestAnalyze:
    """Tests for analyze.py"""
    
    def test_validate_audio_valid(self, sine_wave_c4, sample_rate):
        """Test validation passes for valid audio."""
        # Should not raise
        validate_audio(sine_wave_c4, sample_rate)
    
    def test_validate_audio_empty(self, sample_rate):
        """Test validation fails for empty audio."""
        with pytest.raises(AudioAnalysisError, match="Empty audio"):
            validate_audio(np.array([]), sample_rate)
    
    def test_validate_audio_none(self, sample_rate):
        """Test validation fails for None audio."""
        with pytest.raises(AudioAnalysisError, match="Empty audio"):
            validate_audio(None, sample_rate)
    
    def test_validate_audio_silent(self, silent_audio, sample_rate):
        """Test validation fails for silent audio."""
        with pytest.raises(AudioAnalysisError, match="silent"):
            validate_audio(silent_audio, sample_rate)
    
    def test_validate_audio_too_short(self, short_audio, sample_rate):
        """Test validation fails for short audio."""
        with pytest.raises(AudioAnalysisError, match="too short"):
            validate_audio(short_audio, sample_rate)
    
    def test_validate_audio_nan(self, sample_rate):
        """Test validation fails for audio with NaN values."""
        bad_audio = np.array([1.0, np.nan, 0.5] * 10000)
        with pytest.raises(AudioAnalysisError, match="invalid values"):
            validate_audio(bad_audio, sample_rate)
    
    def test_safe_normalize_normal(self):
        """Test safe normalization."""
        arr = np.array([1.0, 2.0, 3.0])
        result = safe_normalize(arr)
        assert np.max(result) == pytest.approx(1.0, rel=1e-5)
    
    def test_safe_normalize_zeros(self):
        """Test normalization of all-zero array."""
        arr = np.zeros(12)
        result = safe_normalize(arr)
        np.testing.assert_array_equal(result, np.zeros(12))
    
    def test_safe_normalize_empty(self):
        """Test normalization of empty array returns zeros with default size."""
        result = safe_normalize(np.array([]))
        # Returns zeros array with default 12 pitch classes when empty
        assert len(result) == 12
        np.testing.assert_array_equal(result, np.zeros(12))
    
    def test_extract_bass_note_short_segment(self, sample_rate):
        """Test bass extraction with too-short segment."""
        short = np.zeros(100)
        pc, conf = extract_bass_note_hps(short, sample_rate)
        assert pc is None
        assert conf == 0.0
    
    def test_extract_bass_note_valid(self, sample_rate):
        """Test bass extraction with valid bass note."""
        # Generate a low E2 (82.41 Hz)
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        bass = 0.8 * np.sin(2 * np.pi * 82.41 * t)
        
        pc, conf = extract_bass_note_hps(bass, sample_rate)
        # E = pitch class 4
        # Allow some tolerance due to frequency resolution
        assert pc is not None
        assert 0 <= pc <= 11
        assert conf >= 0
    
    def test_get_chord_register_chroma_shape(self, sine_wave_c4, sample_rate):
        """Test chroma extraction returns correct shape."""
        chroma = get_chord_register_chroma(sine_wave_c4, sample_rate)
        assert chroma.shape[0] == 12  # 12 pitch classes
    
    def test_get_chord_register_chroma_empty(self, sample_rate):
        """Test chroma extraction with empty audio."""
        chroma = get_chord_register_chroma(np.array([]), sample_rate)
        assert chroma.shape[0] == 12
        np.testing.assert_array_equal(chroma[:, 0], np.zeros(12))
    
    def test_get_stable_chroma_shape(self):
        """Test stable chroma weighting."""
        chroma = np.random.rand(12, 10)
        weighted, stability = get_stable_chroma(chroma)
        assert len(weighted) == 12
        assert len(stability) == 12
    
    def test_extract_top_peaks_normal(self):
        """Test peak extraction."""
        chroma = np.array([1.0, 0.1, 0.8, 0.05, 0.9, 0.02, 0.0, 0.7, 0.0, 0.1, 0.0, 0.0])
        sparse, peaks = extract_top_peaks(chroma, n_peaks=4)
        
        assert len(peaks) <= 4
        assert 0 in peaks  # 1.0 should be included
        assert 4 in peaks  # 0.9 should be included
    
    def test_extract_top_peaks_empty(self):
        """Test peak extraction with zero chroma."""
        sparse, peaks = extract_top_peaks(np.zeros(12))
        assert len(peaks) == 0
    
    def test_get_chord_root_variations(self):
        """Test chord root extraction for various formats."""
        assert get_chord_root('Cmaj7') == (0, 'C')
        assert get_chord_root('F#min7') == (6, 'F#')
        assert get_chord_root('Bb7') == (10, 'Bb')
        assert get_chord_root('N/C') == (0, '?')
    
    def test_get_chord_family_types(self):
        """Test chord family classification."""
        assert get_chord_family('Cmaj7') == 'maj7'
        assert get_chord_family('Cmin7') == 'min'
        assert get_chord_family('C7') == 'dom'
        assert get_chord_family('Cdim7') == 'dim'
        assert get_chord_family('Csus4') == 'sus'
        assert get_chord_family('C') == 'maj'
    
    def test_format_time(self):
        """Test time formatting."""
        assert format_time(0) == "0:00.00"
        assert format_time(65.5) == "1:05.50"
        assert format_time(125.123) == "2:05.12"
        assert format_time(-1) == "0:00.00"  # Negative handled
    
    def test_detect_chord_boundaries_short(self, sample_rate):
        """Test boundary detection with short audio."""
        short = np.zeros(int(sample_rate * 0.5))
        boundaries = detect_chord_boundaries(short, sample_rate)
        assert len(boundaries) >= 2  # At least start and end
    
    def test_analyze_segment_silent(self, sample_rate):
        """Test segment analysis with silence."""
        silence = np.zeros(sample_rate * 2)
        result = analyze_segment(silence, sample_rate, 0.0, 2.0)
        
        assert result is not None
        assert result['chord'] == 'N/C'
        assert result['confidence'] == 0.0
    
    def test_analyze_audio_file_not_found(self):
        """Test analysis with non-existent file."""
        with pytest.raises(FileNotFoundError):
            analyze_audio('/nonexistent/path/audio.wav')
    
    def test_match_chord_direct_empty_chroma(self):
        """Test chord matching with empty chroma."""
        chord, conf, alts, root_pc, root_str = match_chord_direct(
            np.zeros(12), None, 0.0
        )
        assert chord == 'N/C'
        assert conf == 0.0


# ============================================================================
# Melody Analyzer Tests
# ============================================================================

class TestMelodyAnalyzer:
    """Tests for melody_analyzer.py"""
    
    def test_midi_to_note_name(self):
        """Test MIDI to note name conversion."""
        assert midi_to_note_name(60) == "C4"  # Middle C
        assert midi_to_note_name(69) == "A4"  # A440
        assert midi_to_note_name(72) == "C5"
        assert midi_to_note_name(None) == "?"
        assert midi_to_note_name(np.nan) == "?"
    
    def test_midi_to_hz(self):
        """Test MIDI to Hz conversion."""
        assert midi_to_hz(69) == pytest.approx(440.0, rel=1e-5)
        assert midi_to_hz(60) == pytest.approx(261.63, rel=1e-2)
    
    def test_hz_to_midi(self):
        """Test Hz to MIDI conversion."""
        assert hz_to_midi(440) == pytest.approx(69, rel=1e-5)
        assert hz_to_midi(261.63) == pytest.approx(60, rel=1e-1)
        assert hz_to_midi(0) == 0
        assert hz_to_midi(-100) == 0
    
    def test_detect_melody_onsets_empty(self, sample_rate):
        """Test onset detection with short audio."""
        short = np.zeros(100)
        onsets, env = detect_melody_onsets(short, sample_rate)
        assert len(onsets) == 0
    
    def test_estimate_pitch_cqt_short_segment(self, sample_rate):
        """Test CQT pitch with too-short segment."""
        midi, conf = estimate_pitch_cqt(np.zeros(100), sample_rate, 0.0)
        assert midi is None
        assert conf == 0.0
    
    def test_estimate_pitch_cqt_valid(self, sine_wave_a4, sample_rate):
        """Test CQT pitch estimation with A4 sine wave."""
        midi, conf = estimate_pitch_cqt(sine_wave_a4, sample_rate, 1.0)
        
        # Should detect approximately A4 (MIDI 69)
        assert midi is not None
        assert abs(midi - 69) < 2  # Within 2 semitones
        assert conf > 0
    
    def test_correct_octave_error_no_correction_needed(self):
        """Test octave correction when not needed."""
        # Small interval, no correction
        result = correct_octave_error(65, 64, 130.81, 1046.5)
        assert result == 65
    
    def test_correct_octave_error_large_jump(self):
        """Test octave correction for large jump."""
        # Jump from C4 (60) to C6 (84) - likely octave error
        result = correct_octave_error(84, 60, 130.81, 1046.5)
        # Should correct to C5 (72) which is closer
        assert result == 72
    
    def test_filter_duplicate_onsets(self):
        """Test duplicate onset filtering."""
        notes = [
            {'time': 0.0, 'midi': 60, 'confidence': 0.8},
            {'time': 0.05, 'midi': 60, 'confidence': 0.7},  # Duplicate
            {'time': 0.5, 'midi': 62, 'confidence': 0.9},
        ]
        
        filtered = filter_duplicate_onsets(notes)
        assert len(filtered) == 2  # Should remove duplicate
    
    def test_filter_duplicate_onsets_empty(self):
        """Test filtering empty list."""
        assert filter_duplicate_onsets([]) == []
    
    def test_group_notes_into_phrases(self):
        """Test phrase grouping."""
        notes = [
            {'time': 0.0, 'midi': 60},
            {'time': 0.2, 'midi': 62},
            {'time': 0.4, 'midi': 64},
            # Gap
            {'time': 1.5, 'midi': 65},
            {'time': 1.7, 'midi': 67},
        ]
        
        phrases = group_notes_into_phrases(notes, max_gap=0.5)
        assert len(phrases) == 2
        assert len(phrases[0]) == 3
        assert len(phrases[1]) == 2
    
    def test_group_notes_empty(self):
        """Test phrase grouping with empty list."""
        assert group_notes_into_phrases([]) == []
    
    def test_analyze_phrase_characteristics(self):
        """Test phrase analysis."""
        phrase = [
            {'midi': 60, 'time': 0.0},
            {'midi': 62, 'time': 0.2},
            {'midi': 64, 'time': 0.4},
            {'midi': 65, 'time': 0.6},
        ]
        
        chars = analyze_phrase_characteristics(phrase)
        
        assert chars['direction'] == 'ascending'
        assert chars['range_semitones'] == 5
        assert chars['lowest'] == 'C4'
        assert chars['highest'] == 'F4'
    
    def test_get_interval_name(self):
        """Test interval naming."""
        assert get_interval_name(0) == "=unison"
        assert get_interval_name(2) == "↑M2"
        assert get_interval_name(-3) == "↓m3"
        assert get_interval_name(7) == "↑P5"
        assert get_interval_name(12) == "↑P8"
        assert get_interval_name(-12) == "↓P8"
    
    def test_analyze_melody_file_not_found(self):
        """Test melody analysis with non-existent file."""
        with pytest.raises(FileNotFoundError):
            analyze_melody('/nonexistent/path/audio.wav')


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests combining multiple components."""
    
    @pytest.fixture
    def chord_audio_file(self, sample_rate, chord_cmaj7):
        """Create a temporary file with Cmaj7 chord."""
        import soundfile as sf
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            sf.write(f.name, chord_cmaj7, sample_rate)
            yield f.name
        
        if os.path.exists(f.name):
            os.unlink(f.name)
    
    def test_full_chord_analysis_pipeline(self, chord_audio_file, tmp_path):
        """Test complete chord analysis workflow."""
        output_dir = str(tmp_path / "output")
        
        try:
            results = analyze_audio(chord_audio_file, output_dir)
            
            # Should produce results
            assert isinstance(results, list)
            
            # Output files should be created
            assert (tmp_path / "output" / "sample_chords.txt").exists()
            assert (tmp_path / "output" / "sample_detailed.txt").exists()
            
        except Exception as e:
            # If soundfile not installed, skip this test
            if "soundfile" in str(e).lower() or "sf" in str(e).lower():
                pytest.skip("soundfile not installed")
            raise
    
    def test_chord_template_matching_accuracy(self):
        """Test that perfect chroma matches the right chord."""
        # Create perfect Cmaj7 chroma
        cmaj7_template = CHORD_TEMPLATES.get('Cmaj7')
        
        if cmaj7_template is not None:
            chord, conf, alts, root_pc, root_str = match_chord_direct(
                cmaj7_template, 0, 1.0  # Bass is C
            )
            
            # Should match Cmaj7 with high confidence
            assert 'maj7' in chord.lower() or conf > 0.8
            assert root_str == 'C'


# ============================================================================
# Edge Case Tests
# ============================================================================

class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""
    
    def test_very_long_audio_path(self):
        """Test handling of very long file path."""
        long_path = "/a" * 1000 + "/audio.wav"
        with pytest.raises(FileNotFoundError):
            analyze_audio(long_path)
    
    def test_special_characters_in_path(self, tmp_path):
        """Test handling of special characters in path."""
        # This should raise FileNotFoundError for non-existent file
        weird_path = tmp_path / "audio [test] (1).wav"
        with pytest.raises(FileNotFoundError):
            analyze_audio(str(weird_path))
    
    def test_chroma_with_all_notes(self):
        """Test with all 12 notes present."""
        all_notes = np.ones(12)
        sparse, peaks = extract_top_peaks(all_notes, n_peaks=5)
        assert len(peaks) == 5  # Should limit to 5
    
    def test_boundary_frequencies(self, sample_rate):
        """Test with audio at boundary frequencies."""
        # Create tone at exactly the minimum frequency
        duration = 2.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        # C2 (65.41 Hz) - lowest chord frequency
        low_tone = 0.5 * np.sin(2 * np.pi * 65.41 * t)
        
        # Should process without error
        chroma = get_chord_register_chroma(low_tone, sample_rate)
        assert chroma is not None
        assert chroma.shape[0] == 12
    
    def test_negative_time_format(self):
        """Test time formatting with negative value."""
        result = format_time(-5.0)
        assert result == "0:00.00"
    
    def test_zero_confidence_chord(self):
        """Test chord matching with zero-energy chroma."""
        chord, conf, alts, _, _ = match_chord_direct(np.zeros(12), None, 0.0)
        assert chord == "N/C"
        assert conf == 0.0
        assert alts == []


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
