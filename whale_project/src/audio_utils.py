"""
Audio utility functions for whale vocalization processing.

This module provides functions for loading, processing, and analyzing
whale vocalizations, with a focus on sperm whale codas.
"""

import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
from scipy import signal
from typing import Tuple, List, Dict, Optional, Union

def load_audio(file_path: str, sr: int = 22050) -> Tuple[np.ndarray, int]:
    """
    Load an audio file and return the audio data and sample rate.
    
    Args:
        file_path: Path to the audio file
        sr: Target sample rate
        
    Returns:
        Tuple containing the audio data and sample rate
    """
    try:
        audio, sr = librosa.load(file_path, sr=sr)
        return audio, sr
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return np.array([]), sr

def detect_clicks(audio: np.ndarray, sr: int, 
                 threshold: float = 0.1,
                 min_distance: int = 100) -> List[int]:
    """
    Detect click locations in whale vocalization recordings.
    
    Args:
        audio: Audio data array
        sr: Sample rate
        threshold: Amplitude threshold for peak detection
        min_distance: Minimum samples between peaks
        
    Returns:
        List of sample indices where clicks were detected
    """
    # Normalize audio
    audio_norm = audio / np.max(np.abs(audio))
    
    # Apply envelope detection
    envelope = np.abs(audio_norm)
    
    # Find peaks in the envelope
    peaks, _ = signal.find_peaks(envelope, 
                               height=threshold, 
                               distance=min_distance)
    
    return peaks

def extract_ici_pattern(click_positions: List[int], sr: int) -> np.ndarray:
    """
    Extract Inter-Click Interval (ICI) pattern from click positions.
    
    Args:
        click_positions: List of sample indices where clicks were detected
        sr: Sample rate
        
    Returns:
        Array of inter-click intervals in seconds
    """
    if len(click_positions) < 2:
        return np.array([])
        
    # Calculate intervals in samples
    intervals_samples = np.diff(click_positions)
    
    # Convert to seconds
    intervals_seconds = intervals_samples / sr
    
    return intervals_seconds

def plot_spectrogram(audio: np.ndarray, sr: int, 
                    title: str = "Spectrogram",
                    n_fft: int = 1024,
                    hop_length: int = 512):
    """
    Plot a spectrogram of the audio data.
    
    Args:
        audio: Audio data array
        sr: Sample rate
        title: Title for the plot
        n_fft: FFT window size
        hop_length: Hop length for STFT
    """
    plt.figure(figsize=(10, 4))
    D = librosa.amplitude_to_db(
        np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)),
        ref=np.max
    )
    
    librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log',
                          hop_length=hop_length)
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()
    
def create_mel_spectrogram(audio: np.ndarray, sr: int, 
                         n_fft: int = 1024,
                         hop_length: int = 512,
                         n_mels: int = 128) -> np.ndarray:
    """
    Create a mel spectrogram from audio data.
    
    Args:
        audio: Audio data array
        sr: Sample rate
        n_fft: FFT window size
        hop_length: Hop length for STFT
        n_mels: Number of mel bands
        
    Returns:
        Mel spectrogram
    """
    # Create mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    
    # Convert to dB scale
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    return mel_spec_db