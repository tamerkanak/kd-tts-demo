"""Load the teacher/student TTS models and synthesize with timing on CPU.

Teacher:  Tacotron 2   (autoregressive, frame by frame)
Student:  FastSpeech   (parallel; trained on the teacher's durations AND the
                        teacher's generated mel-spectrograms -> sequence-level KD)
Compare:  FastSpeech 2 (parallel; real recordings as targets, durations from teacher)

All three are ESPnet LJSpeech checkpoints from the same recipe and share one
HiFi-GAN vocoder here, so speed and quality differences come from the acoustic model.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
import time
import types
import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch

SAMPLE_RATE = 22050


def _stub_pyworld() -> None:
    """ESPnet builds a pitch extractor that imports pyworld, which is only used at
    training time. pyworld has no Windows wheel for Python 3.12, so we register a
    stub that fails loudly if anything actually tries to extract pitch."""
    if importlib.util.find_spec("pyworld") is not None:
        return

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError("pyworld is only needed for training-time pitch extraction")

    stub = types.ModuleType("pyworld")
    stub.dio = stub.harvest = stub.stonemask = stub.cheaptrick = stub.d4c = _unavailable
    sys.modules["pyworld"] = stub


_stub_pyworld()
torch.set_num_threads(4)
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)  # ESPnet logs through the root logger

from espnet2.bin.tts_inference import Text2Speech  # noqa: E402
from transformers import FastSpeech2ConformerHifiGan  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


@dataclass(frozen=True)
class ModelInfo:
    key: str
    tag: str
    name: str
    role: str
    how: str


MODELS: dict[str, ModelInfo] = {
    "tacotron2": ModelInfo(
        "tacotron2",
        "espnet/kan-bayashi_ljspeech_tacotron2",
        "Tacotron 2",
        "Öğretmen",
        "Otoregresif: sesi kare kare, her adımda öncekini bekleyerek üretir.",
    ),
    "fastspeech": ModelInfo(
        "fastspeech",
        "espnet/kan-bayashi_ljspeech_fastspeech",
        "FastSpeech",
        "Öğrenci",
        "Paralel: Tacotron 2'nin süreleri ve ürettiği seslerle eğitildi (damıtma).",
    ),
    "fastspeech2": ModelInfo(
        "fastspeech2",
        "espnet/kan-bayashi_ljspeech_fastspeech2",
        "FastSpeech 2",
        "Karşılaştırma",
        "Paralel: hedef olarak gerçek kayıtlar; öğretmenden yalnızca süreler.",
    ),
}
VOCODER_TAG = "espnet/fastspeech2_conformer_hifigan"


@dataclass
class Result:
    key: str
    wav: np.ndarray
    mel: np.ndarray
    acoustic_s: float
    vocoder_s: float
    audio_s: float
    frames: int
    params_m: float
    extras: dict = field(default_factory=dict)

    @property
    def total_s(self) -> float:
        return self.acoustic_s + self.vocoder_s

    @property
    def rtf(self) -> float:
        return self.total_s / self.audio_s if self.audio_s else float("nan")

    @property
    def rtf_acoustic(self) -> float:
        return self.acoustic_s / self.audio_s if self.audio_s else float("nan")


@lru_cache(maxsize=None)
def get_model(key: str) -> Text2Speech:
    return Text2Speech.from_pretrained(model_tag=MODELS[key].tag, device="cpu")


@lru_cache(maxsize=None)
def get_vocoder() -> FastSpeech2ConformerHifiGan:
    # The checkpoint has no mean/scale buffers; they are unused because
    # normalize_before=False, so the "MISSING" note in the load report is harmless.
    return FastSpeech2ConformerHifiGan.from_pretrained(VOCODER_TAG).eval()


@lru_cache(maxsize=None)
def param_count_m(key: str) -> float:
    return sum(p.numel() for p in get_model(key).model.parameters()) / 1e6


def vocode(mel: torch.Tensor) -> tuple[np.ndarray, float]:
    with torch.inference_mode():
        t0 = time.perf_counter()
        wav = get_vocoder()(mel.unsqueeze(0)).squeeze(0).numpy()
        return wav, time.perf_counter() - t0


def tokens(text: str) -> list[str]:
    """Phonemes the models actually read (g2p_en), plus the end-of-sentence token."""
    pre = get_model("fastspeech").preprocess_fn
    ids = pre("<dummy>", dict(text=text))["text"]
    return list(pre.token_id_converter.ids2tokens(ids)) + ["<eos>"]


def acoustic(key: str, text: str, speed: float = 1.0, seed: int | None = 0) -> tuple[dict, float]:
    """Text to mel only (no vocoder). Returns ESPnet's output dict and its run time.

    Tacotron 2 keeps dropout on in its decoder pre-net even at inference (as in the
    original paper), so the teacher is random; a fixed seed makes a run repeatable.
    The parallel students have no such randomness."""
    tts = get_model(key)
    decode_conf = {"alpha": 1.0 / speed} if key != "tacotron2" else None
    if seed is not None:
        torch.manual_seed(seed)
    t0 = time.perf_counter()
    out = tts(text, decode_conf=decode_conf)
    return out, time.perf_counter() - t0


def synthesize(key: str, text: str, speed: float = 1.0, seed: int | None = 0) -> Result:
    """Run one model end to end. speed > 1 talks faster (parallel models only)."""
    return _finish(key, *acoustic(key, text, speed, seed))


def student_with_teacher_durations(text: str, durations: np.ndarray) -> Result:
    """FastSpeech, but its length regulator uses the teacher's durations (the number
    of frames Tacotron 2's attention spent on each phoneme). This is how the student's
    training targets were built. The ESPnet wrapper asks for a reference recording in
    teacher-forcing mode, so we call the inner model directly."""
    fs = get_model("fastspeech")
    ids = torch.from_numpy(fs.preprocess_fn("<dummy>", dict(text=text))["text"])
    with torch.inference_mode():
        t0 = time.perf_counter()
        out = fs.model.tts.inference(
            text=ids, durations=torch.as_tensor(durations), use_teacher_forcing=True
        )
        acoustic_s = time.perf_counter() - t0
        out["feat_gen_denorm"] = fs.model.normalize.inverse(out["feat_gen"].clone()[None])[0][0]
    return _finish("fastspeech", out, acoustic_s)


def _finish(key: str, out: dict, acoustic_s: float) -> Result:
    # The HiFi-GAN expects the models' globally normalized features ("feat_gen");
    # feeding the denormalized log-mel gives near-silent audio. Checked by ASR WER.
    wav, vocoder_s = vocode(out["feat_gen"])
    mel = out["feat_gen_denorm"]  # log10 mel, used only for plotting
    extras = {}
    if out.get("att_w") is not None:
        extras["att_w"] = out["att_w"].numpy()
        extras["focus_rate"] = float(out["focus_rate"])
    if out.get("duration") is not None:
        extras["duration"] = out["duration"].numpy()
    return Result(
        key=key,
        wav=wav,
        mel=mel.numpy(),
        acoustic_s=acoustic_s,
        vocoder_s=vocoder_s,
        audio_s=len(wav) / SAMPLE_RATE,
        frames=int(mel.shape[0]),
        params_m=param_count_m(key),
        extras=extras,
    )


def warm_up() -> None:
    """Load everything and run each model once so the first live click is not slow."""
    get_vocoder()
    for key in MODELS:
        synthesize(key, "Warm up.")
