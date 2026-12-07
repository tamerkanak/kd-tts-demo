"""Classroom demo: knowledge distillation in text-to-speech, live on a laptop CPU.

    python app.py              # warm up the models, then open the browser
    python app.py --no-browser # same, without opening a browser tab
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np

from kd_tts import plots
from kd_tts.engine import (
    MODELS,
    SAMPLE_RATE,
    student_with_teacher_durations,
    synthesize,
    tokens,
    warm_up,
)
from kd_tts.judge import ASR_TAG, transcribe, wer
from kd_tts.plots import num

ROOT = Path(__file__).resolve().parent
MAX_CHARS = 300

NORMAL = {
    "Selamlama": "Hello everyone, today I will show you how a small student model learns from a large teacher.",
    "Konu cümlesi": "Knowledge distillation transfers what a slow teacher knows into a fast student.",
    "Uzun cümle": (
        "The teacher model speaks one frame at a time, while the student model predicts every "
        "frame of the sentence at once, which is why it runs much faster on the same computer."
    ),
}
HARD = {
    "Zor: the the the…": "the the the the the the the the the the the the",
    "Zor: 1'den 15'e sayma": (
        "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."
    ),
    "Zor: çok uzun kelime": (
        "Supercalifragilisticexpialidocious is a very long and quite unusual word to say out loud."
    ),
}
DEFAULT_TEXT = NORMAL["Selamlama"]  # the judge mishears "slow teacher knows" for every model

# Illustrative numbers for Hinton's example, not the output of a real classifier.
T_CLASSES = ["BMW", "çöp kamyonu", "otobüs", "kedi", "havuç"]
T_LOGITS = np.array([10.0, 5.5, 4.5, 1.0, -1.0])


def _fig(f):
    plt.close(f)  # Gradio renders the Figure object itself; free pyplot's reference
    return f


def _audio(wav: np.ndarray):
    return SAMPLE_RATE, np.clip(wav, -1.0, 1.0).astype(np.float32)


def _check(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise gr.Error("Önce bir cümle yazın.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"En fazla {MAX_CHARS} karakter; dizüstü bilgisayarı yakmayalım.")
    if re.search(r"[çğışöüÇĞİŞÖÜ]", text):
        gr.Warning("Modeller İngilizce kayıtlarla (LJSpeech) eğitildi; Türkçe metni İngilizce gibi okurlar.")
    return text


def _metrics_md(r) -> str:
    return (
        f"**Model:** {num(r.acoustic_s)} s · **Vocoder:** {num(r.vocoder_s)} s  \n"
        f"**Ses uzunluğu:** {num(r.audio_s, 1)} s · **RTF:** {num(r.rtf)} "
        f"(yalnız model: {num(r.rtf_acoustic, 3)})  \n"
        f"**Parametre:** {num(r.params_m, 1)} M · **Kare:** {r.frames}"
    )


def _heard_md(text: str, wav: np.ndarray) -> str:
    hyp = transcribe(wav)
    return f"🎧 *\"{hyp}\"*  \nKelime hata oranı: **%{num(100 * wer(text, hyp), 0)}**"


# ---------------------------------------------------------------- tab 1: compare
def compare(text: str, listen: bool, seed: float):
    text = _check(text)
    keys = list(MODELS)
    # outputs: headline, per model (audio, metrics, heard, mel), timing, attention
    n_out = 1 + 4 * len(keys) + 2
    AUDIO, METRICS, HEARD, MEL = range(4)

    def slot(key: str, i: int) -> int:
        return 1 + 4 * keys.index(key) + i

    def unchanged() -> list:
        return [gr.skip()] * n_out

    out = [None] * n_out  # clear the previous run
    out[0] = "⏳ Öğretmen konuşuyor (kare kare)…"
    for key in keys:
        out[slot(key, METRICS)] = out[slot(key, HEARD)] = ""
    yield out

    results = {}
    for i, key in enumerate(keys):
        r = results[key] = synthesize(key, text, seed=int(seed))
        out = unchanged()
        out[0] = f"⏳ {MODELS[keys[i + 1]].name} çalışıyor…" if i + 1 < len(keys) else "⏳ Grafikler…"
        out[slot(key, AUDIO)] = _audio(r.wav)
        out[slot(key, METRICS)] = _metrics_md(r)
        out[slot(key, MEL)] = _fig(plots.mel_figure(key, r.mel))
        yield out

    t, s = results["tacotron2"], results["fastspeech"]
    headline = (
        f"### Öğrenci, akustik aşamada öğretmenden **{num(t.acoustic_s / s.acoustic_s, 1)}× hızlı**\n"
        f"Öğretmen {num(t.acoustic_s)} s, öğrenci {num(s.acoustic_s)} s. Ardından üçü de aynı vocoder'ı "
        f"kullanıyor (burada {num(s.vocoder_s, 1)}–{num(t.vocoder_s, 1)} s, ses uzadıkça artar), bu yüzden "
        f"uçtan uca fark daha küçük: "
        f"**{num(t.total_s / s.total_s, 1)}×**."
    )
    out = unchanged()
    out[0] = headline
    out[-2] = _fig(plots.timing_figure(results))
    tw = t.extras.get("att_w")
    if tw is not None:
        out[-1] = _fig(plots.attention_figure(tw, t.extras["focus_rate"], tokens(text)))
    yield out

    if listen:
        for key in keys:
            out = unchanged()
            out[slot(key, HEARD)] = _heard_md(text, results[key].wav)
            yield out


# ---------------------------------------------------------------- tab 2: inside KD
def inside(text: str, seed: float):
    text = _check(text)
    teacher = synthesize("tacotron2", text, seed=int(seed))
    student = synthesize("fastspeech", text)
    borrowed = student_with_teacher_durations(text, teacher.extras["duration"])
    toks = tokens(text)
    td, sd = teacher.extras["duration"].astype(float), student.extras["duration"].astype(float)
    n = min(len(td), len(sd), len(toks))
    is_phone = np.array([t[0].isalpha() for t in toks[:n]])  # same rule as scripts/durations.py
    diff = np.abs(td[:n] - sd[:n])[is_phone]
    stats = (
        f"Fark en fazla 2 kare olan ses birimi oranı: **%{num(100 * (diff <= 2).mean(), 0)}** "
        f"(1 kare ≈ 11,6 ms). En büyük fark {int(diff.max())} kare: öğretmenin takıldığı "
        f"yerler grafikteki sivri tepeler.  \n"
        f"Toplam uzunluk: öğretmen {teacher.frames} kare, öğrenci {student.frames} kare, "
        f"öğretmenin süreleriyle öğrenci {borrowed.frames} kare."
    )
    return (
        _fig(plots.durations_figure(toks, td, sd)),
        stats,
        _audio(teacher.wav),
        _audio(student.wav),
        _audio(borrowed.wav),
    )


# ---------------------------------------------------------------- tab 3: speed
def speed(text: str, factor: float):
    text = _check(text)
    r = synthesize("fastspeech", text, speed=float(factor))
    return _audio(r.wav), (
        f"Hız **{num(factor, 1)}×** → ses **{num(r.audio_s, 1)} s**, üretim {num(r.acoustic_s)} s + vocoder "
        f"{num(r.vocoder_s)} s. Öğrenci her ses biriminin süresini açıkça tahmin ettiği için hız tek bir "
        f"çarpanla ayarlanıyor; öğretmende böyle bir düğme yok."
    )


# ---------------------------------------------------------------- tab 4: temperature
def temperature(T: float):
    z = T_LOGITS / float(T)
    p = np.exp(z - z.max())
    p /= p.sum()
    return _fig(plots.temperature_figure(T_CLASSES, p, float(T)))


def results_md() -> str:
    parts = [ROOT / "results" / name for name in ("benchmark.md", "durations.md")]
    found = [p.read_text(encoding="utf-8") for p in parts if p.exists()]
    if found:
        return "\n\n".join(found)
    return "Henüz ölçüm yok. `python scripts/benchmark.py` çalıştırınca burada görünür."


CSS = """
.gradio-container { max-width: 1400px !important; }
#headline h3 { font-size: 1.6em; margin: 0.2em 0; }
.model-head h3 { margin-bottom: 0; }
"""
FORCE_LIGHT = """
() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light');
    window.location.replace(u.href);
  }
}
"""


def build() -> gr.Blocks:
    with gr.Blocks(title="Bilgi Damıtma · TTS Demo") as demo:
        gr.Markdown(
            "# Öğretmenden öğrenciye: konuşma sentezinde bilgi damıtma\n"
            "**Öğretmen:** Tacotron 2 (sesi kare kare üretir) · **Öğrenci:** FastSpeech "
            "(öğretmenin ürettiği seslerle eğitildi, hepsini bir seferde üretir) · "
            "**Karşılaştırma:** FastSpeech 2 (gerçek kayıtlarla eğitildi). "
            "Hepsi bu dizüstü bilgisayarda, CPU'da çalışıyor."
        )
        with gr.Tabs():
            # ---------------------------------------------------------- tab 1
            with gr.Tab("1 · Öğretmen ve öğrenci"):
                text = gr.Textbox(label="İngilizce bir cümle", value=DEFAULT_TEXT, lines=2, max_length=MAX_CHARS)
                with gr.Row():
                    example_btns = [(gr.Button(label, size="sm"), s) for label, s in NORMAL.items()]
                    hard_btns = [(gr.Button(label, size="sm", variant="stop"), s) for label, s in HARD.items()]
                with gr.Row():
                    run = gr.Button("Seslendir", variant="primary", scale=2)
                    listen = gr.Checkbox(
                        value=True, scale=3,
                        label="Otomatik dinleyici ne duydu? (Distil-Whisper: o da damıtılmış bir öğrenci)",
                    )
                with gr.Accordion("Ayarlar", open=False):
                    seed = gr.Number(
                        value=0, precision=0, label="Öğretmenin rastgelelik tohumu (seed)",
                        info="Tacotron 2 çıkarımda da dropout kullanır, her çalıştırmada biraz farklı konuşur. "
                        "Öğrenci her seferinde aynı sesi üretir.",
                    )
                    reroll = gr.Button("Öğretmeni farklı bir tohumla tekrar çalıştır", size="sm")
                headline = gr.Markdown(elem_id="headline")
                per_model = []
                with gr.Row(equal_height=False):
                    for key, info in MODELS.items():
                        with gr.Column():
                            gr.Markdown(f"### {info.role}: {info.name}\n{info.how}", elem_classes="model-head")
                            a = gr.Audio(label=info.name, type="numpy", interactive=False)
                            m = gr.Markdown()
                            h = gr.Markdown()
                            p = gr.Plot(show_label=False)
                            per_model += [a, m, h, p]
                timing = gr.Plot(show_label=False)
                attention = gr.Plot(show_label=False)
                outs = [headline, *per_model, timing, attention]

                run.click(compare, [text, listen, seed], outs)
                text.submit(compare, [text, listen, seed], outs)
                for btn, s in example_btns + hard_btns:
                    btn.click(lambda s=s: s, None, text).then(compare, [text, listen, seed], outs)
                reroll.click(lambda v: int(v or 0) + 1, seed, seed).then(compare, [text, listen, seed], outs)

            # ---------------------------------------------------------- tab 2
            with gr.Tab("2 · Damıtma nasıl oldu?"):
                gr.Markdown(
                    "Öğrenci eğitilirken öğretmenden iki şey aldı: **her ses biriminin kaç kare süreceği** "
                    "(öğretmenin dikkat haritasından sayıldı) ve **hedef ses** (öğretmenin kendi ürettiği "
                    "mel-spektrogramlar). Aşağıda öğrencinin kendi süre tahminini öğretmeninkiyle "
                    "karşılaştırıyoruz, sonra öğrenciyi öğretmenin süreleriyle konuşturuyoruz."
                )
                text2 = gr.Textbox(label="İngilizce bir cümle", value=DEFAULT_TEXT, lines=1, max_length=MAX_CHARS)
                run2 = gr.Button("Süreleri karşılaştır", variant="primary")
                dur_plot = gr.Plot(show_label=False)
                dur_stats = gr.Markdown()
                with gr.Row():
                    a_t = gr.Audio(label="Öğretmen (Tacotron 2)", type="numpy", interactive=False)
                    a_s = gr.Audio(label="Öğrenci, kendi süreleriyle", type="numpy", interactive=False)
                    a_b = gr.Audio(label="Öğrenci, öğretmenin süreleriyle", type="numpy", interactive=False)
                run2.click(inside, [text2, seed], [dur_plot, dur_stats, a_t, a_s, a_b])

            # ---------------------------------------------------------- tab 3
            with gr.Tab("3 · Hız ayarı"):
                gr.Markdown("Öğrenci süreleri açıkça tahmin ettiği için konuşma hızını tek bir sayıyla değiştirebiliriz.")
                text3 = gr.Textbox(label="İngilizce bir cümle", value=DEFAULT_TEXT, lines=1, max_length=MAX_CHARS)
                factor = gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="Konuşma hızı (×)")
                run3 = gr.Button("Öğrenciyle seslendir", variant="primary")
                a_speed = gr.Audio(label="Öğrenci (FastSpeech)", type="numpy", interactive=False, autoplay=True)
                speed_md = gr.Markdown()
                run3.click(speed, [text3, factor], [a_speed, speed_md])
                factor.release(speed, [text3, factor], [a_speed, speed_md])

            # ---------------------------------------------------------- tab 4
            with gr.Tab("4 · Sıcaklık (T)"):
                gr.Markdown(
                    "Hinton'un örneği: öğretmen bir **BMW** fotoğrafına bakıyor. Sert etiket yalnızca \"BMW\" der. "
                    "Öğretmenin yumuşak cevabı ise \"biraz çöp kamyonuna benziyor, havuca hiç benzemiyor\" bilgisini "
                    "de taşır. **T** büyüdükçe bu küçük olasılıklar görünür olur ve öğrenci onları da öğrenir.  \n"
                    "*Sayılar örnek amaçlı, gerçek bir sınıflandırıcıdan gelmiyor.* TTS'te öğretmenin cevabı bir sınıf "
                    "değil, bir mel-spektrogram; bu yüzden FastSpeech doğrudan öğretmenin ürettiği sesleri hedef aldı."
                )
                T = gr.Slider(1, 10, value=1, step=0.5, label="Sıcaklık T")
                t_plot = gr.Plot(show_label=False)
                T.change(temperature, T, t_plot)
                demo.load(temperature, T, t_plot)

            # ---------------------------------------------------------- tab 5
            with gr.Tab("5 · Ölçüm sonuçları"):
                gr.Markdown(results_md())
    return demo


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7870)  # 7860 is often taken by other Gradio apps
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("Modeller yükleniyor ve ısınıyor…", flush=True)
    warm_up()
    transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))  # load the ASR judge too
    print(f"Hazır ({num(time.perf_counter() - t0, 1)} s). Dinleyici: {ASR_TAG}", flush=True)

    build().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        inbrowser=not args.no_browser,
        theme=gr.themes.Soft(primary_hue="blue"),
        css=CSS,
        js=FORCE_LIGHT,
    )


if __name__ == "__main__":
    main()
