"""How closely does the student's duration predictor follow the teacher's timing?

For every benchmark sentence and teacher seed, compare frames per phoneme:
teacher = argmax of Tacotron 2's attention, student = FastSpeech's duration predictor.
No vocoder is needed, so this runs in about two minutes on a laptop CPU.
Writes results/durations.md.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kd_tts.engine import get_model, tokens  # noqa: E402
from kd_tts.plots import num  # noqa: E402
from scripts.benchmark import SENTENCES, TEACHER_SEEDS  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    teacher, student = get_model("tacotron2"), get_model("fastspeech")
    rows = []
    for sid, kind, text in SENTENCES:
        phon = tokens(text)
        is_phone = np.array([t[0].isalpha() for t in phon])
        sd = student(text)["duration"].numpy().astype(float)
        for seed in TEACHER_SEEDS:
            torch.manual_seed(seed)
            td = teacher(text)["duration"].numpy().astype(float)
            n = min(len(td), len(sd), len(phon))
            diff = np.abs(td[:n] - sd[:n])[is_phone[:n]]
            rows.append((sid, kind, seed, (diff <= 2).mean(), np.median(diff), diff.max()))
        print(sid, f"within 2 frames: {np.mean([r[3] for r in rows if r[0] == sid]):.2f}", flush=True)

    lines = [
        "## Öğrencinin süreleri öğretmeninkini ne kadar izliyor?",
        "",
        f"Her cümle × {len(TEACHER_SEEDS)} öğretmen tohumu. Ses birimi (fonem) başına kare sayısı: öğretmen için "
        "dikkatin en çok baktığı fonem sayılarak, öğrenci için kendi süre tahmininden. 1 kare ≈ 11,6 ms. "
        "Noktalama ve cümle sonu sayılmadı.",
        "",
        "| Cümle grubu | Fark ≤ 2 kare olan fonem oranı (medyan) | Fonem başına medyan fark (kare) | En büyük fark (kare) |",
        "|---|---|---|---|",
    ]
    for kind, label in (("normal", "Normal"), ("hard", "Zor")):
        rs = [r for r in rows if r[1] == kind]
        lines.append(
            f"| {label} ({len(rs)} öğretmen çalıştırması) | %{num(100 * np.median([r[3] for r in rs]), 0)} | "
            f"{num(np.median([r[4] for r in rs]), 1)} | {int(max(r[5] for r in rs))} |"
        )
    md = "\n".join(lines) + "\n"
    (ROOT / "results" / "durations.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
