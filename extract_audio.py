#!/usr/bin/env python3
"""
Extract audio segment from YouTube video.
"""

import argparse
import subprocess
import os
from pathlib import Path


def extract_audio(url: str, start_time: float, end_time: float, output_path: str):
    """
    Download and extract a segment from a YouTube video.
    
    Args:
        url: YouTube URL
        start_time: Start time in seconds
        end_time: End time in seconds
        output_path: Output file path (.wav)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    duration = end_time - start_time
    
    # Use yt-dlp to download, ffmpeg to extract segment
    temp_file = output_path.parent / "temp_full_audio.wav"
    
    print(f"Downloading audio from {url}...")
    
    # Download audio only
    cmd_download = [
        "yt-dlp",
        "-x",  # Extract audio
        "--audio-format", "wav",
        "--audio-quality", "0",  # Best quality
        "-o", str(temp_file.with_suffix('')),  # yt-dlp adds extension
        url
    ]
    
    subprocess.run(cmd_download, check=True)
    
    # Find the actual downloaded file (yt-dlp might name it differently)
    temp_file_actual = temp_file.with_suffix('.wav')
    if not temp_file_actual.exists():
        # Try to find it
        for f in output_path.parent.glob("temp_full_audio*"):
            temp_file_actual = f
            break
    
    print(f"Extracting segment {start_time}s - {end_time}s...")
    
    # Extract segment with ffmpeg
    cmd_extract = [
        "ffmpeg",
        "-y",  # Overwrite
        "-i", str(temp_file_actual),
        "-ss", str(start_time),
        "-t", str(duration),
        "-ar", "22050",  # Sample rate for librosa
        "-ac", "1",  # Mono
        str(output_path)
    ]
    
    subprocess.run(cmd_extract, check=True)
    
    # Cleanup
    if temp_file_actual.exists():
        temp_file_actual.unlink()
    
    print(f"Saved to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Extract audio segment from YouTube")
    parser.add_argument("url", help="YouTube URL")
    parser.add_argument("--start", "-s", type=float, required=True, help="Start time in seconds")
    parser.add_argument("--end", "-e", type=float, required=True, help="End time in seconds")
    parser.add_argument("--output", "-o", default="audio/sample.wav", help="Output file path")
    
    args = parser.parse_args()
    extract_audio(args.url, args.start, args.end, args.output)


if __name__ == "__main__":
    main()
