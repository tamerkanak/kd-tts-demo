"""Build the static web version of the demo (GitHub Pages) into docs/.

The models cannot run in a browser, so everything the page shows is rendered
ahead of time with the same code the live app uses:
- audio: the benchmark's recordings (results/audio) re-encoded as MP3, plus the
  student speaking with the teacher's durations and at several speeds;
- figures: mel-spectrograms, teacher attention, durations, timing, temperature;
- docs/data.js: metrics and transcripts from results/benchmark.csv.

Run scripts/benchmark.py first. Then:

    python scripts/export_site.py            # everything, about 7 minutes on a 4-thread laptop CPU
    python scripts/export_site.py --guided   # only the guided page's figures, other pairs and tables, ~1 min
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app import HARD, NORMAL, T_CLASSES, T_LOGITS  # noqa: E402
from benchmark import SENTENCES, TEACHER_SEEDS  # noqa: E402
from kd_tts import plots  # noqa: E402
from kd_tts.engine import (  # noqa: E402
    MODELS,
    SAMPLE_RATE,
    acoustic,
    param_count_m,
    student_with_teacher_durations,
    synthesize,
    tokens,
    warm_up,
)

DOCS = ROOT / "docs"
AUDIO, FIG = DOCS / "audio", DOCS / "fig"
DPI = 120
SPEED_SIDS = ("n2", "n3", "n6")
SPEEDS = (0.5, 0.7, 1.0, 1.3, 1.5, 2.0)
TEMPS = [round(1.0 + 0.5 * i, 1) for i in range(19)]  # 1.0 … 10.0, as the app's slider

# Guided page examples. The durations example (n2, teacher seed 4) agrees with the
# student on 86% of sounds, the median over all normal runs in results/durations.md,
# so it is a typical run, not the best one.
GUIDED_NORMAL = ("n2", 0)
GUIDED_DURATIONS = ("n2", 4)

# Button labels: the app's own where it has one, short names for the rest.
LABELS = {text: label for label, text in {**NORMAL, **HARD}.items()}
LABELS_EXTRA = {"n1": "Kısa cümle", "n4": "Hava durumu", "n5": "TTS tanımı"}


@dataclass
class Timing:  # what plots.timing_figure reads from a Result
    acoustic_s: float
    vocoder_s: float

    @property
    def total_s(self) -> float:
        return self.acoustic_s + self.vocoder_s


def save_fig(fig, name: str) -> str:
    fig.savefig(FIG / name, dpi=DPI)
    plt.close(fig)
    return f"fig/{name}"


def save_mp3(wav: np.ndarray, name: str) -> str:
    sf.write(AUDIO / name, np.clip(wav, -1.0, 1.0).astype(np.float32), SAMPLE_RATE, format="MP3")
    return f"audio/{name}"


def fnum(x) -> float | None:
    return None if x in ("", None) else round(float(x), 4)


def load_rows() -> dict[tuple[str, str], list[dict]]:
    rows: dict[tuple[str, str], list[dict]] = {}
    with open(ROOT / "results" / "benchmark.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.setdefault((r["sid"], r["model"]), []).append(r)
    return rows


def run_entry(r: dict) -> dict:
    return {
        "acoustic_s": fnum(r["acoustic_s"]),
        "vocoder_s": fnum(r["vocoder_s"]),
        "audio_s": fnum(r["audio_s"]),
        "rtf": fnum(r["rtf"]),
        "rtf_acoustic": fnum(r["rtf_acoustic"]),
        "frames": int(r["frames"]),
        "focus": fnum(r["focus_rate"]),
        "wer": fnum(r["wer"]),
        "hyp": r["hypothesis"],
    }


def duration_stats(toks: list[str], td: np.ndarray, sd: np.ndarray) -> dict:
    n = min(len(td), len(sd), len(toks))
    is_phone = np.array([t[0].isalpha() for t in toks[:n]])  # same rule as app.inside
    diff = np.abs(td[:n].astype(float) - sd[:n].astype(float))[is_phone]
    return {"within2": round(float((diff <= 2).mean()), 4), "maxdiff": int(diff.max())}


def export_sentence(sid: str, kind: str, text: str, rows: dict) -> dict:
    toks = tokens(text)
    entry = {
        "sid": sid, "kind": kind, "text": text,
        "label": LABELS.get(text, LABELS_EXTRA.get(sid, sid)),
        "runs": {}, "mel": {}, "audio": {},
    }

    # Students: deterministic, so re-running the acoustic model reproduces the
    # benchmark's mel exactly; the recorded audio is reused (no vocoder needed).
    student_dur = None
    for key in ("fastspeech", "fastspeech2"):
        out, _ = acoustic(key, text, seed=None)
        runs = rows[(sid, key)]
        assert out["feat_gen"].shape[0] == int(runs[0]["frames"]), (sid, key)
        e = run_entry(runs[0])  # the first run carries the ASR result
        e["acoustic_s"] = round(st.median(float(r["acoustic_s"]) for r in runs), 4)
        e["vocoder_s"] = round(st.median(float(r["vocoder_s"]) for r in runs), 4)
        entry["runs"][key] = e
        entry["mel"][key] = save_fig(plots.mel_figure(key, out["feat_gen_denorm"].numpy()), f"mel_{sid}_{key}.png")
        wav, _ = sf.read(ROOT / "results" / "audio" / f"{sid}_{key}.wav")
        entry["audio"][key] = save_mp3(wav, f"{sid}_{key}.mp3")
        if key == "fastspeech":
            student_dur = out["duration"].numpy()

    # Teacher: one entry per seed; the seed makes each run repeatable.
    teacher_runs = {int(r["run"]): r for r in rows[(sid, "tacotron2")]}
    entry["runs"]["tacotron2"], entry["mel"]["tacotron2"], entry["audio"]["tacotron2"] = [], [], []
    entry["att"], entry["dur"], entry["borrowed"], entry["dur_stats"] = [], [], [], []
    for seed in TEACHER_SEEDS:
        out, _ = acoustic("tacotron2", text, seed=seed)
        row = teacher_runs[seed]
        assert out["feat_gen"].shape[0] == int(row["frames"]), (sid, seed, "teacher not reproduced")
        tag = f"{sid}_tacotron2_seed{seed}"
        entry["runs"]["tacotron2"].append(run_entry(row))
        entry["mel"]["tacotron2"].append(save_fig(plots.mel_figure("tacotron2", out["feat_gen_denorm"].numpy()), f"mel_{tag}.png"))
        wav, _ = sf.read(ROOT / "results" / "audio" / f"{tag}.wav")
        entry["audio"]["tacotron2"].append(save_mp3(wav, f"{tag}.mp3"))
        entry["att"].append(save_fig(
            plots.attention_figure(out["att_w"].numpy(), float(out["focus_rate"]), toks), f"att_{sid}_seed{seed}.png"
        ))

        td = out["duration"].numpy()
        entry["dur"].append(save_fig(plots.durations_figure(toks, td, student_dur), f"dur_{sid}_seed{seed}.png"))
        borrowed = student_with_teacher_durations(text, td)
        entry["borrowed"].append(save_mp3(borrowed.wav, f"{sid}_borrowed_seed{seed}.mp3"))
        entry["dur_stats"].append({
            **duration_stats(toks, td, student_dur),
            "teacher_frames": int(out["feat_gen"].shape[0]),
            "student_frames": int(student_dur.sum()),
            "borrowed_frames": borrowed.frames,
        })

    # Timing: median over the benchmark's runs (5 teacher seeds, 3 student repeats).
    med = {
        key: Timing(
            st.median(float(r["acoustic_s"]) for r in rows[(sid, key)]),
            st.median(float(r["vocoder_s"]) for r in rows[(sid, key)]),
        )
        for key in MODELS
    }
    entry["timing"] = {k: {"acoustic_s": round(v.acoustic_s, 4), "vocoder_s": round(v.vocoder_s, 4)} for k, v in med.items()}
    entry["timing_fig"] = save_fig(plots.timing_figure(med), f"timing_{sid}.png")
    return entry


def export_speed() -> dict:
    out = {"sids": list(SPEED_SIDS), "factors": list(SPEEDS), "runs": {}}
    for sid in SPEED_SIDS:
        text = dict((s, t) for s, _, t in SENTENCES)[sid]
        out["runs"][sid] = []
        for f in SPEEDS:
            r = synthesize("fastspeech", text, speed=f)
            out["runs"][sid].append({
                "factor": f, "audio": save_mp3(r.wav, f"{sid}_speed{f:.1f}.mp3"),
                "audio_s": round(r.audio_s, 3), "acoustic_s": round(r.acoustic_s, 4), "vocoder_s": round(r.vocoder_s, 4),
            })
    return out


def export_temperature() -> list[str]:
    figs = []
    for T in TEMPS:
        z = T_LOGITS / T
        p = np.exp(z - z.max())
        p /= p.sum()
        figs.append(save_fig(plots.temperature_figure(T_CLASSES, p, T), f"temp_{T:.1f}.png"))
    return figs


def word_map(text: str, toks: list[str]) -> tuple[list[str], list[int], list[int]]:
    """Words of the sentence, sounds (phonemes) per word, and the word index of every token.

    Punctuation and <eos> belong to the word before them. Checks that g2p on single words gives
    the same phonemes as on the whole sentence, so the word labels cannot drift."""
    words = text.split()
    phones = [[t for t in tokens(w.strip(",.!?;:"))[:-1] if t[0].isalpha()] for w in words]
    assert sum(phones, []) == [t for t in toks if t[0].isalpha()], "per-word g2p differs from the sentence"
    owner, w, left = [], 0, len(phones[0])
    for t in toks:
        if t[0].isalpha():
            while left == 0:
                w, left = w + 1, len(phones[w + 1])
            left -= 1
        owner.append(w)
    return words, [len(p) for p in phones], owner


def export_guided() -> dict:
    """Figures and data for the guided page; the page itself carries the captions."""
    texts = {s: t for s, _, t in SENTENCES}
    sid, seed = GUIDED_NORMAL
    out, _ = acoustic("tacotron2", texts[sid], seed=seed)
    toks = tokens(texts[sid])
    words, counts, owner = word_map(texts[sid], toks)
    # Step 3: which word the teacher is reading at each frame (attention peak, never moving back).
    att = out["att_w"].numpy()
    reading = np.maximum.accumulate(np.array([owner[min(i, len(owner) - 1)] for i in att.argmax(1)]))
    seg = [[0, int(reading[0])]] + [[f, int(reading[f])] for f in range(1, len(reading)) if reading[f] != reading[f - 1]]
    guided = {"read": {"img": save_fig(plots.attention_bleed(att), f"g_attb_{sid}_seed{seed}.png"),
                       "words": words, "frames": int(att.shape[0]), "seg": seg}}
    # Step 1 draws these strips: the teacher's frame by frame, the student's all at once.
    student, _ = acoustic("fastspeech", texts[sid], seed=None)
    guided["mel"] = {
        "tacotron2": save_fig(plots.mel_clean(out["feat_gen_denorm"].numpy()), f"g_mel_{sid}_tacotron2.png"),
        "fastspeech": save_fig(plots.mel_clean(student["feat_gen_denorm"].numpy()), f"g_mel_{sid}_fastspeech.png"),
    }
    guided["frames"] = {"tacotron2": int(out["feat_gen"].shape[0]), "fastspeech": int(student["feat_gen"].shape[0])}

    sid, seed = GUIDED_DURATIONS
    teacher, _ = acoustic("tacotron2", texts[sid], seed=seed)
    student, _ = acoustic("fastspeech", texts[sid], seed=None)
    td, sd, toks = teacher["duration"].numpy(), student["duration"].numpy(), tokens(texts[sid])
    n = min(len(td), len(sd), len(toks))
    is_phone = np.array([t[0].isalpha() for t in toks[:n]])  # same rule as the 86% statistic
    words, counts, _ = word_map(texts[sid], toks)
    guided["dur"] = save_fig(plots.durations_words(td[:n][is_phone], sd[:n][is_phone], words, counts),
                             f"g_durw_{sid}_seed{seed}.png")
    guided["dur_example"] = {"sid": sid, "seed": seed, **duration_stats(toks, td, sd)}
    return guided


def export_pairs() -> dict | None:
    """Whisper -> Distil-Whisper and BERT -> DistilBERT, measured by scripts/other_pairs.py."""
    path = ROOT / "results" / "other_pairs.json"
    if not path.exists():
        return None
    from other_pairs import librispeech

    d = json.loads(path.read_text(encoding="utf-8"))
    asr, mlm = d["asr"], d["mlm"]
    rows = {r["id"]: r for r in asr["rows"]}
    clips = {c["id"]: c for c in librispeech()}
    show = []
    for i, cid in enumerate(asr["show_ids"], start=1):
        c, r = clips[cid], rows[cid]
        sf.write(AUDIO / f"ls_{i}.mp3", c["wav"], c["sr"], format="MP3")
        show.append({"audio": f"audio/ls_{i}.mp3", **{k: r[k] for k in (
            "ref", "audio_s", "teacher_hyp", "student_hyp", "teacher_s", "student_s")}})
    return {
        "asr": {"models": asr["models"], "summary": asr["summary"], "show": show},
        "mlm": {"models": mlm["models"], "summary": mlm["summary"], "show": mlm["show"]},
    }


def write_data(data: dict) -> None:
    (DOCS / "data.js").write_text(
        "// Generated by scripts/export_site.py; do not edit by hand.\nwindow.KD = "
        + json.dumps(data, ensure_ascii=False, indent=1) + ";\n",
        encoding="utf-8",
    )


def read_data() -> dict:
    text = (DOCS / "data.js").read_text(encoding="utf-8")
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def results_html() -> str:
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark").enable("table")
    names = ("benchmark.md", "durations.md", "other_pairs.md")
    parts = [(ROOT / "results" / n).read_text(encoding="utf-8") for n in names if (ROOT / "results" / n).exists()]
    return md.render("\n\n".join(parts))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--guided", action="store_true", help="only redo the guided page's clean figures")
    args = ap.parse_args()
    t0 = time.perf_counter()
    AUDIO.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if args.guided:
        data = read_data()
        data["guided"] = export_guided()
        data["pairs"] = export_pairs()
        data["results_html"] = results_html()
        write_data(data)
        print(f"Rehberli sayfa grafikleri tamam: {time.perf_counter() - t0:.0f} s", flush=True)
        return
    print("Modeller yükleniyor…", flush=True)
    warm_up()

    rows = load_rows()
    meta = json.loads((ROOT / "results" / "benchmark_meta.json").read_text(encoding="utf-8"))
    sentences = []
    for sid, kind, text in SENTENCES:
        sentences.append(export_sentence(sid, kind, text, rows))
        print(f"{sid} tamam ({time.perf_counter() - t0:.0f} s)", flush=True)
    speed = export_speed()
    print(f"hız tamam ({time.perf_counter() - t0:.0f} s)", flush=True)

    data = {
        "meta": {"date": meta["date"], "cpu": "Intel Core i7-7700HQ", "threads": meta["threads"], "torch": meta["torch"]},
        "models": {
            k: {"name": m.name, "role": m.role, "how": m.how, "tag": m.tag,
                "params_m": round(param_count_m(k), 1), "color": plots.COLORS[k]}
            for k, m in MODELS.items()
        },
        "seeds": list(TEACHER_SEEDS),
        "sentences": sentences,
        "speed": speed,
        "temps": TEMPS,
        "temp_figs": export_temperature(),
        "results_html": results_html(),
        "guided": export_guided(),
        "pairs": export_pairs(),
    }
    write_data(data)
    size = sum(p.stat().st_size for p in DOCS.rglob("*") if p.is_file()) / 1e6
    print(f"Bitti: {time.perf_counter() - t0:.0f} s, docs/ = {size:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
