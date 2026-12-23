#!/usr/bin/env python3
"""CPU backend verification: load the Whisper tiny.en model and transcribe
the jfk.wav reference clip on the CPU device.

Usage (on the Mars host, with the ctranslate2 wheel installed):
  python mars/tests/test_whisper_cpu.py [--model-dir DIR] [--audio FILE]
                                        [--compute-type int8]

Exit code 0 = pass.
"""

import argparse
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mel_features import log_mel_spectrogram  # noqa: E402

PROMPT = [["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]]


def load_wav(path):
    with wave.open(path, "rb") as wf:
        assert wf.getnchannels() == 1, "expected mono audio"
        assert wf.getsampwidth() == 2, "expected 16-bit audio"
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, rate


def _decode_bpe(tokens):
    """Decode a Whisper BPE token list: 'Ġ' encodes a leading space and
    '<|...|>' entries are special/control tokens (dropped)."""
    parts = []
    for tok in tokens:
        if tok.startswith("<|") and tok.endswith("|>"):
            continue
        parts.append(tok.replace("Ġ", " "))
    return " ".join("".join(parts).split())


def transcribe(model_dir, audio_path, compute_type, device="cpu"):
    import ctranslate2 as ct2

    audio, sr = load_wav(audio_path)
    assert sr == 16000, f"expected 16 kHz audio, got {sr}"
    # StorageView.from_array requires C-contiguous memory; the mel filterbank
    # projection can leave a non-contiguous view (transpose/slice), so materialise it.
    features = ct2.StorageView.from_array(np.ascontiguousarray(log_mel_spectrogram(audio)))

    model = ct2.models.Whisper(model_dir, device=device, compute_type=compute_type)
    results = model.generate(features, PROMPT, beam_size=1)
    # WhisperGenerationResult.sequences is a per-batch list of BPE token lists;
    # there is no .text attribute — decode the tokens (faster-whisper does the
    # same on the consumer side).
    seqs = results[0].sequences
    tokens = seqs[0] if seqs and isinstance(seqs[0], list) else seqs
    return _decode_bpe(tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir",
                        default=os.path.expanduser("~/ct2-mars-work/assets/tiny.en"))
    parser.add_argument("--audio",
                        default=os.path.expanduser("~/ct2-mars-work/assets/jfk.wav"))
    # NOTE: with the OpenBLAS GEMM backend (this port's configuration), the
    # CPU device only supports float32 — CPU int8/int16 are gated upstream
    # behind the MKL/DNNL/Ruy backends. Use --compute-type to override.
    parser.add_argument("--compute-type", default="float32")
    args = parser.parse_args()

    import ctranslate2 as ct2

    print(f"ctranslate2 {ct2.__version__}")
    print(f"cuda devices: {ct2.get_cuda_device_count()}")

    text = transcribe(args.model_dir, args.audio, args.compute_type)
    print(f"[cpu/{args.compute_type}] transcription: {text!r}")

    text_lower = text.lower()
    assert "fellow" in text_lower and "country" in text_lower, \
        f"unexpected transcription: {text!r}"
    print("CPU whisper test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
