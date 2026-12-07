"""Search for sentences where the autoregressive teacher's attention fails."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kd_tts.engine import synthesize  # noqa: E402
from kd_tts.judge import transcribe, wer  # noqa: E402

CANDIDATES = [
    "a b c d e f g h i j k l m n o p q r s t u v w x y z",
    "the the the the the the the the the the the the",
    "Buffalo buffalo Buffalo buffalo buffalo buffalo Buffalo buffalo.",
    "Peter Piper picked a peck of pickled peppers, a peck of pickled peppers Peter Piper picked.",
    "She sells sea shells by the sea shore, the shells she sells are sea shells for sure.",
    "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen.",
    "Red lorry, yellow lorry, red lorry, yellow lorry, red lorry, yellow lorry, red lorry, yellow lorry.",
    "Toy boat, toy boat, toy boat, toy boat, toy boat, toy boat, toy boat, toy boat.",
    "Supercalifragilisticexpialidocious is a very long and quite unusual word to say out loud.",
    "In the beginning of the year the committee decided that the committee should meet again "
    "and again until the committee had finally decided what the committee wanted to decide.",
]

for text in CANDIDATES:
    row = []
    for key in ("tacotron2", "fastspeech"):
        r = synthesize(key, text)
        hyp = transcribe(r.wav)
        fr = r.extras.get("focus_rate")
        row.append(f"{key}: wer={wer(text, hyp):.2f} audio={r.audio_s:4.1f}s" + (f" focus={fr:.2f}" if fr else ""))
    print(" | ".join(row), "||", text[:60])
