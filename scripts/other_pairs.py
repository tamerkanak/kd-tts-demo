"""Two more well-known teacher -> student pairs, measured on the same laptop CPU.

- Speech recognition: openai/whisper-small.en -> distil-whisper/distil-small.en.
  Model card: "a distilled variant of Whisper small.en"; the encoder is copied from the
  teacher and the decoder keeps 4 of its 12 layers (Gandhi et al., arXiv:2311.00430).
- Text: google-bert/bert-base-uncased -> distilbert/distilbert-base-uncased.
  6 of 12 layers, trained to return the same probabilities as BERT (Sanh et al., 2019).

Test data: the 73 LibriSpeech validation-clean clips cached as
hf-internal-testing/librispeech_asr_dummy (real read speech, CC-BY-4.0).

Protocol (fp32, batch 1, 4 threads, one warm-up pass per model):
- Whisper: greedy decoding; time = model.generate only. WER uses Whisper's own English text
  normalizer on both sides (transformers EnglishTextNormalizer with the model's spelling map:
  lowercase, punctuation removed, "Mr." = "mister", numbers as digits), the normalizer the
  Distil-Whisper paper and the Open ASR Leaderboard use. Teacher and student alternate which
  one runs first on each clip.
- BERT: in each transcript one word is masked: the longest word of 4+ letters that is a
  single token in the shared vocabulary (first one if tied). Top-1 accuracy against the
  hidden word, top-1 agreement with the teacher; time = one forward pass, median of 5.

    python scripts/other_pairs.py             # about 9 minutes; writes results/other_pairs.{json,md}
    python scripts/other_pairs.py --rescore   # recompute WER and tables from the saved transcripts
    python scripts/other_pairs.py --encoder   # (re)measure the encoder's share of Whisper time, ~1 min
"""
from __future__ import annotations

import io
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


torch.set_num_threads(4)
ASR = {"teacher": "openai/whisper-small.en", "student": "distil-whisper/distil-small.en"}
MLM = {"teacher": "google-bert/bert-base-uncased", "student": "distilbert/distilbert-base-uncased"}
SHOW_SENTENCES = [
    "The teacher [MASK] the students a difficult question.",
    "Paris is the [MASK] of France.",
    "I drink a cup of [MASK] every morning.",
    "A small model can [MASK] a lot from a large one.",
]
N_SHOW_CLIPS = 3  # the first clips of 4-10 s are shown on the page (a fixed rule, not hand-picked)
BOOT = 2000


def librispeech() -> list[dict]:
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download("hf-internal-testing/librispeech_asr_dummy", repo_type="dataset",
                                  allow_patterns=["clean/*"]))
    df = pd.read_parquet(next(snap.rglob("*.parquet")))
    clips = []
    for row in df.itertuples():
        wav, sr = sf.read(io.BytesIO(row.audio["bytes"]), dtype="float32")
        clips.append({"id": row.id, "wav": wav, "sr": sr, "text": row.text})
    return clips


def params_m(model) -> float:
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 1)


def pooled(errors: list[float], words: list[int], rng: np.random.Generator) -> dict:
    e, w = np.array(errors), np.array(words)
    idx = rng.integers(0, len(e), size=(BOOT, len(e)))
    boot = e[idx].sum(1) / w[idx].sum(1)
    return {"wer": e.sum() / w.sum(), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))}


# ------------------------------------------------------------------ speech recognition
def word_errors(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1]


def summarize_asr(rows: list[dict], base: dict) -> dict:
    """WER with Whisper's English normalizer; base carries sizes and layer counts."""
    from transformers import WhisperTokenizer

    norm = WhisperTokenizer.from_pretrained(ASR["teacher"]).normalize
    for x in rows:
        ref = norm(x["ref"]).split()
        x["words"] = len(ref)
        for r in ASR:
            x[f"{r}_errors"] = word_errors(ref, norm(x[f"{r}_hyp"]).split())
    rng = np.random.default_rng(0)
    return {
        **{k: base[k] for k in ("params_m", "decoder_layers", "encoder_layers", "encoder_share") if k in base},
        "median_s": {r: st.median(x[f"{r}_s"] for x in rows) for r in ASR},
        "speedup_median": st.median(x["teacher_s"] / x["student_s"] for x in rows),
        "total_s": {r: sum(x[f"{r}_s"] for x in rows) for r in ASR},
        "wer": {r: pooled([x[f"{r}_errors"] for x in rows], [x["words"] for x in rows], rng) for r in ASR},
        "clips": len(rows), "audio_total_s": round(sum(x["audio_s"] for x in rows), 1),
        "normalizer": "transformers EnglishTextNormalizer (Whisper)",
    }


def encoder_share(clips: list[dict]) -> dict:
    """Share of each model's generate time spent in the encoder, the part Distil-Whisper copies unchanged.

    Median over the first 5 clips of 4-10 s; separate from the main loop so its timings stay untouched."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    sample = [c for c in clips if 4 <= len(c["wav"]) / c["sr"] <= 10][:5]
    out = {}
    for role, tag in ASR.items():
        proc = WhisperProcessor.from_pretrained(tag)
        model = WhisperForConditionalGeneration.from_pretrained(tag, dtype=torch.float32).eval()
        feats = [proc(c["wav"], sampling_rate=c["sr"], return_tensors="pt").input_features for c in sample]
        enc, total = [], []
        with torch.inference_mode():
            model.generate(feats[0], max_new_tokens=220)  # warm-up
            for f in feats:
                t0 = time.perf_counter()
                model.model.encoder(f)
                enc.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                model.generate(f, max_new_tokens=220)
                total.append(time.perf_counter() - t0)
        out[role] = round(st.median(enc) / st.median(total), 3)
        print(f"encoder share {role}: {out[role]:.0%}", flush=True)
    return out


def run_asr(clips: list[dict]) -> dict:
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    models = {}
    for role, tag in ASR.items():
        proc = WhisperProcessor.from_pretrained(tag)
        model = WhisperForConditionalGeneration.from_pretrained(tag, dtype=torch.float32).eval()
        models[role] = (proc, model)

    def transcribe(role: str, clip: dict) -> tuple[str, float]:
        proc, model = models[role]
        feats = proc(clip["wav"], sampling_rate=clip["sr"], return_tensors="pt").input_features
        with torch.inference_mode():
            t0 = time.perf_counter()
            ids = model.generate(feats, max_new_tokens=220)
            dt = time.perf_counter() - t0
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip(), dt

    for role in ASR:  # warm-up
        transcribe(role, clips[0])

    rows = []
    for i, clip in enumerate(clips):
        order = ("teacher", "student") if i % 2 == 0 else ("student", "teacher")
        out = {}
        for role in order:
            out[role] = transcribe(role, clip)
        rows.append({
            "id": clip["id"], "audio_s": round(len(clip["wav"]) / clip["sr"], 3), "ref": clip["text"],
            **{f"{r}_hyp": out[r][0] for r in ASR},
            **{f"{r}_s": round(out[r][1], 4) for r in ASR},
        })
        print(f"asr {i + 1}/{len(clips)} T={out['teacher'][1]:.2f}s S={out['student'][1]:.2f}s", flush=True)

    summary = summarize_asr(rows, {
        "params_m": {r: params_m(models[r][1]) for r in ASR},
        "decoder_layers": {r: models[r][1].config.decoder_layers for r in ASR},
        "encoder_layers": {r: models[r][1].config.encoder_layers for r in ASR},
    })
    show = [x for x in rows if 4 <= x["audio_s"] <= 10][:N_SHOW_CLIPS]
    return {"models": ASR, "summary": summary, "rows": rows, "show_ids": [x["id"] for x in show]}


# ------------------------------------------------------------------ masked words
def run_mlm(clips: list[dict]) -> dict:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MLM["teacher"])  # both use the same uncased vocabulary
    assert AutoTokenizer.from_pretrained(MLM["student"]).get_vocab() == tok.get_vocab()
    models = {r: AutoModelForMaskedLM.from_pretrained(tag).eval() for r, tag in MLM.items()}

    def mask(text: str) -> tuple[str, str] | None:
        words = text.lower().split()
        ok = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 4 and tok.tokenize(w) == [w]]
        if not ok:
            return None
        i = max(ok, key=lambda j: len(words[j]))
        target = words[i]
        words[i] = tok.mask_token
        return " ".join(words), target

    def predict(role: str, text: str, k: int = 3, repeats: int = 1) -> tuple[list, float]:
        enc = tok(text, return_tensors="pt")
        pos = int((enc["input_ids"][0] == tok.mask_token_id).nonzero()[0])
        times = []
        with torch.inference_mode():
            for _ in range(repeats):
                t0 = time.perf_counter()
                logits = models[role](**enc).logits
                times.append(time.perf_counter() - t0)
        p = logits[0, pos].softmax(-1)
        top = p.topk(k)
        return [(tok.convert_ids_to_tokens(int(i)), round(float(v), 4)) for v, i in zip(top.values, top.indices)], st.median(times)

    for role in MLM:  # warm-up
        predict(role, SHOW_SENTENCES[0], repeats=3)

    rows = []
    for clip in clips:
        m = mask(clip["text"])
        if m is None:
            continue
        text, target = m
        out = {r: predict(r, text, k=1, repeats=5) for r in MLM}
        rows.append({
            "id": clip["id"], "text": text, "target": target,
            **{f"{r}_top1": out[r][0][0][0] for r in MLM},
            **{f"{r}_s": round(out[r][1], 5) for r in MLM},
        })
    print(f"mlm {len(rows)} sentences", flush=True)

    summary = {
        "params_m": {r: params_m(models[r]) for r in MLM},
        "layers": {r: getattr(models[r].config, "num_hidden_layers", None) or models[r].config.n_layers for r in MLM},
        "median_s": {r: st.median(x[f"{r}_s"] for x in rows) for r in MLM},
        "speedup_median": st.median(x["teacher_s"] / x["student_s"] for x in rows),
        "accuracy": {r: float(np.mean([x[f"{r}_top1"] == x["target"] for x in rows])) for r in MLM},
        "agreement": float(np.mean([x["teacher_top1"] == x["student_top1"] for x in rows])),
        "sentences": len(rows),
    }
    show = [{"text": s, **{r: predict(r, s)[0] for r in MLM}} for s in SHOW_SENTENCES]
    return {"models": MLM, "summary": summary, "rows": rows, "show": show}


def pct(x: float) -> str:
    return f"%{100 * x:.1f}".replace(".", ",")


def num(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def write_md(asr: dict, mlm: dict, meta: dict) -> None:
    a, m = asr["summary"], mlm["summary"]
    lines = [
        "## Diğer öğretmen → öğrenci çiftleri",
        "",
        f"*{meta['date']} · {meta['cpu']} · torch {meta['torch']}, 4 iş parçacığı, yalnız CPU, fp32, tek tek (batch 1)*",
        "",
        f"### Konuşma tanıma: Whisper small.en → Distil-Whisper small.en ({a['clips']} LibriSpeech kaydı, {num(a['audio_total_s'], 0)} s ses)",
        "",
        "| Model | Rol | Parametre | Kodlayıcı / çözücü katmanı | Kayıt başına medyan süre | Toplam WER [%95 GA] |",
        "|---|---|---|---|---|---|",
    ]
    for r, role in (("teacher", "Öğretmen"), ("student", "Öğrenci")):
        w = a["wer"][r]
        lines.append(f"| `{ASR[r]}` | {role} | {num(a['params_m'][r], 1)} M | {a['encoder_layers'][r]} / {a['decoder_layers'][r]} | "
                     f"{num(a['median_s'][r])} s | {pct(w['wer'])} [{pct(w['lo'])}–{pct(w['hi'])}] |")
    lines += [
        "",
        f"Öğrenci kayıt başına medyan **{num(a['speedup_median'], 1)}×** hızlı. WER: iki tarafta da Whisper'ın İngilizce "
        "metin normalleştiricisi (transformers `EnglishTextNormalizer`: küçük harf, noktalama silinir, \"Mr.\" = \"mister\", "
        "sayılar rakamla); Distil-Whisper makalesi ve Open ASR Leaderboard da bunu kullanıyor. Greedy çözme; süre yalnızca "
        "`generate`. Güven aralığı: kayıtlar üzerinden bootstrap (2000 tekrar).",
    ]
    if "encoder_share" in a:
        lines += ["", f"Sürenin kodlayıcıda geçen payı (öğrencide öğretmenden aynen kopyalandı): öğretmen "
                  f"{pct(a['encoder_share']['teacher'])}, öğrenci {pct(a['encoder_share']['student'])} "
                  "(4–10 s'lik ilk 5 kayıt, medyan). Hız kazancı yalnızca çözücüden geliyor."]
    lines += [
        "",
        f"### Metin: BERT base → DistilBERT base ({m['sentences']} cümle, her birinde bir kelime gizli)",
        "",
        "| Model | Rol | Parametre | Katman | Cümle başına medyan süre | Gizli kelimeyi ilk tahminde bulma |",
        "|---|---|---|---|---|---|",
    ]
    for r, role in (("teacher", "Öğretmen"), ("student", "Öğrenci")):
        lines.append(f"| `{MLM[r]}` | {role} | {num(m['params_m'][r], 1)} M | {m['layers'][r]} | "
                     f"{num(1000 * m['median_s'][r], 1)} ms | {pct(m['accuracy'][r])} |")
    lines += [
        "",
        f"Öğrenci cümle başına medyan **{num(m['speedup_median'], 1)}×** hızlı ve ilk tahmini öğretmeninkiyle "
        f"**{pct(m['agreement'])}** oranında aynı. Gizlenen kelime: her LibriSpeech cümlesinde sözlükte tek parça olan, "
        "en az 4 harfli en uzun kelime.",
    ]
    (ROOT / "results" / "other_pairs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    import platform
    from datetime import date

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out_json = ROOT / "results" / "other_pairs.json"
    if "--rescore" in sys.argv or "--encoder" in sys.argv:
        d = json.loads(out_json.read_text(encoding="utf-8"))
        if "--encoder" in sys.argv:
            d["asr"]["summary"]["encoder_share"] = encoder_share(librispeech())
        d["asr"]["summary"] = summarize_asr(d["asr"]["rows"], d["asr"]["summary"])
        out_json.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        write_md(d["asr"], d["mlm"], d["meta"])
        print("Güncellendi.", flush=True)
        return
    t0 = time.perf_counter()
    clips = librispeech()
    asr = run_asr(clips)
    asr["summary"]["encoder_share"] = encoder_share(clips)
    mlm = run_mlm(clips)
    meta = {"date": date.today().isoformat(), "cpu": platform.processor(), "torch": torch.__version__,
            "wall_s": round(time.perf_counter() - t0, 1)}
    (ROOT / "results" / "other_pairs.json").write_text(
        json.dumps({"meta": meta, "asr": asr, "mlm": mlm}, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(asr, mlm, meta)
    print(f"Bitti: {meta['wall_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
