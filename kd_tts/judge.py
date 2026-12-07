"""An automatic 'listener': transcribe synthesized audio and score word errors.

Uses distil-whisper/distil-small.en, itself a distilled student of Whisper, so the
demo's judge is a second real example of knowledge distillation.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import torch
from scipy.signal import resample_poly

ASR_TAG = "distil-whisper/distil-small.en"
_WORD = re.compile(r"[a-z0-9']+")
_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _spell(n: int) -> list[str]:
    """English words for 0..999 (the recognizer writes counts as digits)."""
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [_ONES[n // 100], "hundred"] + (_spell(n % 100) if n % 100 else [])
    return [str(n)]


@lru_cache(maxsize=None)
def _asr():
    from transformers import pipeline

    return pipeline("automatic-speech-recognition", model=ASR_TAG, device="cpu", dtype=torch.float32)


def normalize(text: str) -> list[str]:
    """Lowercase, drop punctuation, split hyphens, spell out numbers 0-999.
    Used for both reference and hypothesis. Homophones (two/to, four/for) are NOT
    merged: that would hide real errors in other sentences."""
    out: list[str] = []
    for w in _WORD.findall(text.lower().replace("-", " ")):
        out += _spell(int(w)) if w.isdigit() else [w]
    return out


def transcribe(wav: np.ndarray, sr: int = 22050) -> str:
    audio = resample_poly(wav, 160, 441) if sr == 22050 else wav  # 22.05 kHz -> 16 kHz
    return _asr()({"raw": audio.astype(np.float32), "sampling_rate": 16000})["text"].strip()


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference), normalize(hypothesis)
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1] / max(len(ref), 1)
