"""Reproducible laptop benchmark: speed and robustness of the teacher vs the students.

Protocol
- fixed sentence set (normal + hard), warm-up before timing
- teacher (Tacotron 2, random at inference) runs with seeds 0..4
- students are deterministic: 3 timing repeats, checked to give identical audio
- runs are interleaved per sentence so laptop heat affects all models alike
- every run is transcribed by the ASR judge and scored with WER

Writes results/benchmark.csv (one row per run), results/benchmark.md (summary for
the slides and the app's results tab) and results/audio/*.wav (fallback clips).

    python scripts/benchmark.py           # full run, ~10 min on a 4-core laptop CPU
    python scripts/benchmark.py --quick   # one sentence, one repeat: smoke test
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics as st
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kd_tts.engine import (  # noqa: E402
    MODELS, SAMPLE_RATE, VOCODER_TAG, param_count_m, synthesize, tokens, warm_up,
)
from kd_tts.judge import ASR_TAG, normalize, transcribe, wer  # noqa: E402
from kd_tts.plots import num  # noqa: E402

SENTENCES = [
    ("n1", "normal", "Good morning."),
    ("n2", "normal", "Hello everyone, today I will show you how a small student model learns from a large teacher."),
    ("n3", "normal", "Knowledge distillation transfers what a slow teacher knows into a fast student."),
    ("n4", "normal", "The weather in Istanbul is cold and rainy today, so please take an umbrella with you."),
    ("n5", "normal", "Text to speech systems turn written words into natural sounding audio, and they are "
                     "used in voice assistants, audiobooks, and navigation apps."),
    ("n6", "normal", "The teacher model speaks one frame at a time, while the student model predicts every "
                     "frame of the sentence at once, which is why it runs much faster on the same computer."),
    ("h1", "hard", "the the the the the the the the the the the the"),
    ("h2", "hard", "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."),
    ("h3", "hard", "Supercalifragilisticexpialidocious is a very long and quite unusual word to say out loud."),
]
TEACHER_SEEDS = range(5)
STUDENT_REPEATS = 3
FAIL_WER = 0.5
FIELDS = ["sid", "kind", "model", "run", "chars", "acoustic_s", "vocoder_s", "total_s", "audio_s",
          "rtf_acoustic", "rtf", "frames", "focus_rate", "skipped", "wer", "hypothesis"]
NUMERIC = {"run", "chars", "acoustic_s", "vocoder_s", "total_s", "audio_s", "rtf_acoustic", "rtf",
           "frames", "focus_rate", "skipped", "wer"}
TEXT_OF = {s: t for s, _, t in SENTENCES}


def skipped_phonemes(phon: list[str], durations) -> int:
    """Phonemes that got zero frames. For the teacher the durations come from its
    attention (argmax per output frame), so a zero means the attention jumped over that
    sound. For the students they come from the duration predictor. Punctuation and
    <eos> are ignored."""
    return int(sum(1 for t, d in zip(phon, durations) if t[0].isalpha() and int(d) == 0))


def run_all(sentences, seeds, repeats, audio_dir: Path) -> list[dict]:
    rows = []
    for sid, kind, text in sentences:
        first_wav = {}
        phon = tokens(text)
        for i in range(max(len(seeds), repeats)):
            for key in MODELS:
                is_teacher = key == "tacotron2"
                if (is_teacher and i >= len(seeds)) or (not is_teacher and i >= repeats):
                    continue
                r = synthesize(key, text, seed=seeds[i] if is_teacher else None)
                row = dict(
                    sid=sid, kind=kind, model=key, run=i, chars=len(text),
                    acoustic_s=r.acoustic_s, vocoder_s=r.vocoder_s, total_s=r.total_s,
                    audio_s=r.audio_s, rtf_acoustic=r.rtf_acoustic, rtf=r.rtf, frames=r.frames,
                    focus_rate=r.extras.get("focus_rate", ""),
                    skipped=skipped_phonemes(phon, r.extras["duration"]), wer="", hypothesis="",
                )
                # Judge every teacher run (it changes with the seed) and the first student run.
                if is_teacher or i == 0:
                    hyp = transcribe(r.wav)
                    row.update(wer=wer(text, hyp), hypothesis=hyp)
                    tag = f"{sid}_{key}" + (f"_seed{seeds[i]}" if is_teacher else "")
                    sf.write(audio_dir / f"{tag}.wav", r.wav, SAMPLE_RATE)
                if not is_teacher:
                    if i == 0:
                        first_wav[key] = r.wav
                    elif not np.array_equal(first_wav[key], r.wav):
                        print(f"WARNING: {key} not deterministic on {sid}", flush=True)
                rows.append(row)
                print(f"{sid} {key:11s} run={i} acoustic={r.acoustic_s:6.3f}s vocoder={r.vocoder_s:6.3f}s "
                      f"audio={r.audio_s:5.2f}s wer={row['wer'] if row['wer'] == '' else f'{row['wer']:.2f}'}",
                      flush=True)
    return rows


def med(xs):
    return st.median(xs) if xs else float("nan")


def summarize(rows: list[dict], meta: dict) -> str:
    keys = list(MODELS)
    normal = [r for r in rows if r["kind"] == "normal"]
    sids = list(dict.fromkeys(r["sid"] for r in rows))  # keep SENTENCES order
    lines = [
        "## Ölçüm sonuçları",
        "",
        f"*{meta['date']} · {meta['cpu']} · torch {meta['torch']}, {meta['threads']} iş parçacığı, "
        f"yalnız CPU · toplam ölçüm süresi {num(meta['wall_s'] / 60, 1)} dk*",
        "",
        f"Protokol: önce ısınma; öğretmen {len(TEACHER_SEEDS)} farklı tohumla, öğrenciler "
        f"{STUDENT_REPEATS} tekrar (her tekrarda birebir aynı ses); modeller her cümlede sırayla "
        f"çalıştırıldı. Vocoder üç model için aynı: `{VOCODER_TAG}`.",
        "",
        "### Hız (normal cümleler, medyan)",
        "",
        "| Model | Rol | Parametre | Akustik model (s) | Vocoder (s) | Toplam (s) | RTF yalnız model | RTF toplam |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in keys:
        rs = [r for r in normal if r["model"] == k]
        lines.append(
            f"| {MODELS[k].name} | {MODELS[k].role} | {num(param_count_m(k), 1)} M | "
            f"{num(med([r['acoustic_s'] for r in rs]), 3)} | {num(med([r['vocoder_s'] for r in rs]))} | "
            f"{num(med([r['total_s'] for r in rs]))} | {num(med([r['rtf_acoustic'] for r in rs]), 3)} | "
            f"{num(med([r['rtf'] for r in rs]))} |"
        )

    def per_sentence_speedup(student: str, field: str) -> list[float]:
        out = []
        for sid in dict.fromkeys(r["sid"] for r in normal):
            t = med([r[field] for r in normal if r["sid"] == sid and r["model"] == "tacotron2"])
            s = med([r[field] for r in normal if r["sid"] == sid and r["model"] == student])
            out.append(t / s)
        return out

    lines += ["", "**Öğretmen / öğrenci süre oranı** (cümle başına medyan oran; köşeli parantezde en düşük–en yüksek cümle):", ""]
    for student in ("fastspeech", "fastspeech2"):
        a, t = per_sentence_speedup(student, "acoustic_s"), per_sentence_speedup(student, "total_s")
        lines.append(
            f"- {MODELS[student].name}: akustik aşamada **{num(med(a), 1)}×** [{num(min(a), 1)}–{num(max(a), 1)}], "
            f"vocoder dahil uçtan uca **{num(med(t), 1)}×** [{num(min(t), 1)}–{num(max(t), 1)}]"
        )

    lines += [
        "",
        "### Anlaşılırlık (otomatik dinleyiciyle kelime hata oranı, WER)",
        "",
        "Kelime ağırlıklı toplam WER: bütün cümlelerdeki hatalı kelimeler / toplam kelime. Öğretmenin her "
        f"cümlesi {len(TEACHER_SEEDS)} tohumun ortalaması. Köşeli parantez: cümleler üzerinden bootstrap %95 "
        "güven aralığı (2000 tekrar). Az cümle olduğu için aralıklar geniş.",
        "",
        "| Cümle grubu | Kelime | Tacotron 2 (öğretmen) | FastSpeech (öğrenci) | FastSpeech 2 | Öğretmen − öğrenci farkı |",
        "|---|---|---|---|---|---|",
    ]
    for kind, label in (("normal", "Normal"), ("hard", "Zor")):
        k_sids = [s for s in sids if s in {r["sid"] for r in rows if r["kind"] == kind}]
        if not k_sids:
            continue
        stats = {m: pooled_wer_ci(rows, m, k_sids) for m in keys}
        diff = pooled_diff_ci(rows, "tacotron2", "fastspeech", k_sids)
        n_words = sum(len(normalize(TEXT_OF[s])) for s in k_sids)
        cells = [f"%{num(100 * v, 1)} [%{num(100 * lo, 0)}–%{num(100 * hi, 0)}]" for v, lo, hi in stats.values()]
        lines.append(
            f"| {label} ({len(k_sids)} cümle) | {n_words} | " + " | ".join(cells)
            + f" | {num(100 * diff[0], 1)} puan [{num(100 * diff[1], 0)}; {num(100 * diff[2], 0)}] |"
        )

    lines += [
        "",
        "### Cümle cümle: öğretmen takılıyor mu?",
        "",
        f"Öğretmen için {len(TEACHER_SEEDS)} tohumun sonucu. \"Bozuk\" = WER > %{int(FAIL_WER * 100)}. "
        "\"Atlanan fonem\" = öğretmenin dikkatinin hiç uğramadığı ses birimi sayısı (öğrencide süre tahmini 0 olan). "
        "Odak oranı = dikkatin ne kadar net tek bir sese baktığı (yüksek = net). Öğrenciler her seferinde aynı sesi "
        "ürettiği için tek değer.",
        "",
        "| Cümle | Tür | Öğretmen WER medyan (aralık) | Öğretmen bozuk | Öğretmen atlanan fonem | Öğretmen odak oranı | FastSpeech WER | FastSpeech atlanan fonem | FastSpeech 2 WER |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sid in sids:
        tr = [r for r in rows if r["sid"] == sid and r["model"] == "tacotron2"]
        fs = [r for r in rows if r["sid"] == sid and r["model"] == "fastspeech" and r["wer"] != ""]
        f2 = [r for r in rows if r["sid"] == sid and r["model"] == "fastspeech2" and r["wer"] != ""]
        tw = [r["wer"] for r in tr]
        sk = [int(r["skipped"]) for r in tr]
        short = TEXT_OF[sid] if len(TEXT_OF[sid]) <= 40 else TEXT_OF[sid][:37] + "…"
        lines.append(
            f"| {short} | {'zor' if tr[0]['kind'] == 'hard' else 'normal'} | "
            f"%{num(100 * med(tw), 0)} (%{num(100 * min(tw), 0)}–%{num(100 * max(tw), 0)}) | "
            f"{sum(w > FAIL_WER for w in tw)}/{len(tw)} | {num(med(sk), 0)} ({min(sk)}–{max(sk)}) | "
            f"{num(med([r['focus_rate'] for r in tr]))} | %{num(100 * fs[0]['wer'], 0)} | {int(fs[0]['skipped'])} | "
            f"%{num(100 * f2[0]['wer'], 0)} |"
        )
    lines += [
        "",
        "### Notlar",
        "",
        f"- Otomatik dinleyici: `{ASR_TAG}` (o da damıtılmış bir model). Metin normalleştirme: küçük harf, "
        "noktalama silinir, tire boşluk olur, 0–999 arası rakamlar İngilizce yazıyla; eş sesli kelimeler "
        "(two/to, four/for) birleştirilmez. Gerçek insan kaydında (12 LibriSpeech örneği) bu dinleyicinin kendi "
        "WER'i ~%6; yani WER'in bir kısmı dinleyicinin hatası.",
        "- Çok kısa seste (Good morning.) ve tekrarlı cümlede (the the the…) dinleyici güvenilmez: kısa seste "
        "uydurabilir, tekrarları birleştirebilir. Orada atlanan fonem ve odak oranı daha iyi gösterge.",
        "- Tek makine, yalnız İngilizce (LJSpeech, tek kadın konuşmacı), ses kalitesi için insan dinleme testi yok.",
    ]
    return "\n".join(lines) + "\n"


def _per_sentence(rows, model, sids):
    """(word errors, reference words) per sentence; teacher runs averaged."""
    out = []
    for sid in sids:
        ws = [r["wer"] for r in rows if r["sid"] == sid and r["model"] == model and r["wer"] != ""]
        n = len(normalize(TEXT_OF[sid]))
        out.append((n * sum(ws) / len(ws), n))
    return np.array(out)


def _boot_idx(n, iters=2000, seed=0):
    return np.random.default_rng(seed).integers(0, n, size=(iters, n))


def pooled_wer_ci(rows, model, sids):
    a = _per_sentence(rows, model, sids)
    idx = _boot_idx(len(sids))
    boot = a[idx, 0].sum(1) / a[idx, 1].sum(1)
    return a[:, 0].sum() / a[:, 1].sum(), *np.percentile(boot, [2.5, 97.5])


def pooled_diff_ci(rows, m1, m2, sids):
    """Paired by sentence: the same bootstrap resample for both models."""
    a, b = _per_sentence(rows, m1, sids), _per_sentence(rows, m2, sids)
    idx = _boot_idx(len(sids))
    boot = a[idx, 0].sum(1) / a[idx, 1].sum(1) - b[idx, 0].sum(1) / b[idx, 1].sum(1)
    point = a[:, 0].sum() / a[:, 1].sum() - b[:, 0].sum() / b[:, 1].sum()
    return point, *np.percentile(boot, [2.5, 97.5])


def load_rows(path: Path) -> list[dict]:
    """Read the CSV back and rescore WER with the current normalizer."""
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        for k in NUMERIC:
            if r.get(k, "") != "":
                r[k] = float(r[k])
        if r["hypothesis"] != "" or r["wer"] != "":
            r["wer"] = wer(TEXT_OF[r["sid"]], r["hypothesis"])
        rows.append(r)
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one normal + one hard sentence, one repeat")
    ap.add_argument("--summary-only", action="store_true", help="rebuild the .md from the existing .csv")
    args = ap.parse_args()
    out = ROOT / "results"
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    csv_path, meta_path = out / f"benchmark{suffix}.csv", out / f"benchmark{suffix}_meta.json"

    if args.summary_only:
        rows, meta = load_rows(csv_path), json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        sentences = SENTENCES[1:2] + SENTENCES[6:7] if args.quick else SENTENCES
        seeds = [0] if args.quick else list(TEACHER_SEEDS)
        repeats = 1 if args.quick else STUDENT_REPEATS
        warm_up()
        transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
        t0 = time.perf_counter()
        rows = run_all(sentences, seeds, repeats, audio_dir)
        meta = dict(
            date=date.today().isoformat(), cpu=platform.processor() or platform.machine(),
            torch=torch.__version__, threads=torch.get_num_threads(), wall_s=time.perf_counter() - t0,
        )
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    md = summarize(rows, meta)
    (out / f"benchmark{suffix}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
