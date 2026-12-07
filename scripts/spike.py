"""Feasibility check: run the three models once on CPU and save the audio."""
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kd_tts.engine import MODELS, SAMPLE_RATE, synthesize, warm_up  # noqa: E402

OUT = ROOT / "results" / "spike"
OUT.mkdir(parents=True, exist_ok=True)
TEXT = "Knowledge distillation transfers what a slow teacher knows into a fast student."

warm_up()
for key in MODELS:
    r = synthesize(key, TEXT)
    sf.write(OUT / f"{key}.wav", r.wav, SAMPLE_RATE)
    print(
        f"{key:12s} params={r.params_m:5.1f}M frames={r.frames} audio={r.audio_s:4.2f}s "
        f"acoustic={r.acoustic_s:6.3f}s vocoder={r.vocoder_s:6.3f}s RTF={r.rtf:.3f} "
        f"mel[min/mean/max]={r.mel.min():.2f}/{r.mel.mean():.2f}/{r.mel.max():.2f} "
        f"extras={sorted(r.extras)}"
    )
