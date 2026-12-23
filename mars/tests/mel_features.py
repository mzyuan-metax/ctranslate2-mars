"""Whisper log-mel feature extraction in pure NumPy (openai-whisper
compatible): 16 kHz mono audio -> [1, n_mels, 3000] float32 features.

Shared helper for the mars/tests whisper verification scripts.
"""

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
DURATION = 30.0
N_FRAMES = 3000


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(n_mels, fmin=0.0, fmax=SAMPLE_RATE / 2):
    mel_points = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((N_FFT + 1) * hz_points / SAMPLE_RATE).astype(int)
    fb = np.zeros((n_mels, N_FFT // 2 + 1), dtype=np.float64)
    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        for j in range(left, center):
            fb[i - 1, j] = (j - left) / max(center - left, 1)
        for j in range(center, right):
            fb[i - 1, j] = (right - j) / max(right - center, 1)
    enorm = 2.0 / (_mel_to_hz(np.arange(1, n_mels + 1))
                   - _mel_to_hz(np.arange(0, n_mels)))
    fb *= enorm[:, None]
    return fb


def stft_magnitudes(audio):
    window = np.hanning(N_FFT)
    padded = np.pad(audio, N_FFT // 2, mode="reflect")
    n_frames = 1 + (len(padded) - N_FFT) // HOP_LENGTH
    idx = (np.arange(n_frames)[:, None] * HOP_LENGTH
           + np.arange(N_FFT)[None, :])
    frames = padded[idx] * window
    return np.abs(np.fft.rfft(frames, n=N_FFT)) ** 2


def log_mel_spectrogram(audio, n_mels=80):
    """audio: float32 mono waveform in [-1, 1] -> [1, n_mels, 3000] float32."""
    n_window = int(SAMPLE_RATE * DURATION)
    if len(audio) < n_window:
        audio = np.pad(audio.astype(np.float32), (0, n_window - len(audio)))
    else:
        audio = audio[:n_window].astype(np.float32)

    power = stft_magnitudes(audio)                    # [n_frames, 201]
    fb = mel_filterbank(n_mels)                       # [n_mels, 201]
    mels = power @ fb.T                               # [n_frames, n_mels]
    log_spec = np.log10(np.maximum(mels, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0

    n_frames = log_spec.shape[0]
    if n_frames > N_FRAMES:
        log_spec = log_spec[:N_FRAMES]
    elif n_frames < N_FRAMES:
        log_spec = np.pad(log_spec, ((0, N_FRAMES - n_frames), (0, 0)))

    features = np.ascontiguousarray(log_spec.T[None, :, :], dtype=np.float32)  # [1, n_mels, 3000]
    return features