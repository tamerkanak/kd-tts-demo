"""Matplotlib figures for the demo, sized for a classroom projector.

Colors follow one rule: each model keeps one categorical hue everywhere
(Tacotron 2 blue, FastSpeech orange, FastSpeech 2 aqua); magnitudes (mel energy,
attention weight) use a single blue ramp, light = low, dark = high.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from .engine import MODELS, SAMPLE_RATE  # noqa: E402

COLORS = {"tacotron2": "#257de0", "fastspeech": "#f47230", "fastspeech2": "#00b894"}
SHARED = "#b8b8b8"  # the vocoder all three models share
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
HOP = 256  # frame shift of the LJSpeech recipe, in samples

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "legend.frameon": False,
    }
)


def num(x: float, nd: int = 2) -> str:
    """Turkish decimal comma."""
    return f"{x:.{nd}f}".replace(".", ",")


def _identity_bar(fig, color: str) -> None:
    """Thin strip in the model's color across the top; the title stays in text ink."""
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.965))
    fig.add_artist(Rectangle((0, 0.985), 1, 0.015, transform=fig.transFigure, color=color))


def mel_figure(key: str, mel: np.ndarray):
    """log-mel spectrogram, time in seconds on x."""
    fig, ax = plt.subplots(figsize=(5.2, 2.6), layout="constrained")
    seconds = mel.shape[0] * HOP / SAMPLE_RATE
    ax.imshow(mel.T, origin="lower", aspect="auto", cmap=RAMP, extent=[0, seconds, 0, mel.shape[1]])
    ax.set_title(f"{MODELS[key].name} · mel-spektrogram")
    ax.set_xlabel("saniye")
    ax.set_ylabel("frekans (mel)")
    ax.set_yticks([])
    _identity_bar(fig, COLORS[key])
    return fig


def attention_figure(att_w: np.ndarray, focus_rate: float, tokens: list[str] | None = None):
    """Teacher's encoder-decoder attention: phonemes (y) against output frames (x)."""
    fig, ax = plt.subplots(figsize=(10.5, 3.6), layout="constrained")
    ax.imshow(att_w.T, origin="lower", aspect="auto", cmap=RAMP, vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"Öğretmenin dikkat haritası · odak oranı {num(focus_rate)}  (yüksek = net köşegen)")
    ax.set_xlabel("üretilen ses karesi (adım adım)")
    ax.set_ylabel("okunan ses birimi (fonem)")
    if tokens is not None and len(tokens) == att_w.shape[1] and len(tokens) <= 32:
        ax.set_yticks(range(len(tokens)), tokens, fontsize=8)
    else:
        ax.set_yticks([])
    _identity_bar(fig, COLORS["tacotron2"])
    return fig


def timing_figure(results: dict):
    """Stacked horizontal bars: colored = model's own acoustic stage, gray = shared vocoder."""
    keys = [k for k in MODELS if k in results]
    fig, ax = plt.subplots(figsize=(10.5, 0.9 + 0.75 * len(keys)), layout="constrained")
    longest = max(results[k].total_s for k in keys)
    for i, k in enumerate(keys):
        r = results[k]
        y = len(keys) - 1 - i
        ax.barh(y, r.acoustic_s, color=COLORS[k], height=0.6, edgecolor=SURFACE, linewidth=2)
        ax.barh(y, r.vocoder_s, left=r.acoustic_s, color=SHARED, height=0.6, edgecolor=SURFACE, linewidth=2)
        ax.text(
            r.total_s + longest * 0.01, y,
            f"model {num(r.acoustic_s)} s  +  vocoder {num(r.vocoder_s)} s",
            va="center", color=TEXT, fontsize=11,
        )
    ax.set_yticks(
        range(len(keys)), [f"{MODELS[k].name} ({MODELS[k].role.lower()})" for k in reversed(keys)]
    )
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.set_xlim(0, longest * 1.55)
    ax.set_xlabel("saniye (kısa = hızlı)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    # Every segment carries a direct label, so no legend box: the title names the encoding.
    ax.set_title("Üretim süresi bu bilgisayarda (CPU) · renkli = model, gri = ortak vocoder")
    return fig


def durations_figure(tokens: list[str], teacher: np.ndarray, student: np.ndarray):
    """Frames per phoneme: from the teacher's attention vs the student's own predictor."""
    n = min(len(tokens), len(teacher), len(student))
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(10.5, 3.4), layout="constrained")
    for series, key, label in ((teacher, "tacotron2", "Öğretmen (dikkatten)"), (student, "fastspeech", "Öğrenci (kendi tahmini)")):
        ax.plot(x, series[:n], color=COLORS[key], linewidth=2, marker="o", markersize=5, label=label)
    ax.set_xticks(x, tokens[:n], fontsize=8 if n <= 45 else 6, rotation=90)
    ax.set_ylabel("kare sayısı")
    ax.set_xlim(-0.5, n - 0.5)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Her ses birimi kaç kare sürüyor?")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=10, ncols=2)  # above the plot, clear of the peaks
    return fig


def _plain_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def mel_clean(mel: np.ndarray):
    """Bare mel strip for the guided page's frame-by-frame animation: no axes at all."""
    fig = plt.figure(figsize=(10.5, 1.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(mel.T, origin="lower", aspect="auto", cmap=RAMP, interpolation="nearest")
    ax.axis("off")
    return fig


def attention_clean(att_w: np.ndarray):
    """Attention map for the guided web page: no title or ticks; the page carries the caption."""
    fig, ax = plt.subplots(figsize=(10.5, 2.5), layout="constrained")
    ax.imshow(att_w.T, origin="lower", aspect="auto", cmap=RAMP, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("zaman →")
    ax.set_ylabel("metin →")
    return fig


def attention_bleed(att_w: np.ndarray):
    """Attention map with no margins, so the page can lay a playhead over it: x = time, y = text."""
    fig = plt.figure(figsize=(10.5, 2.6))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(att_w.T, origin="lower", aspect="auto", cmap=RAMP, vmin=0, vmax=1, interpolation="nearest")
    ax.axis("off")
    return fig


def durations_words(teacher: np.ndarray, student: np.ndarray, words: list[str], counts: list[int]):
    """Milliseconds per sound, teacher vs student, with the sentence's words under the x axis.

    counts[i] is how many sounds (phonemes) word i has; word bands alternate in shade and their
    labels alternate between two rows so short neighbours never overlap."""
    n = min(len(teacher), len(student), sum(counts))
    ms = 1000 * HOP / 22050
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(10.5, 3.5), layout="constrained")
    start, mids = 0, []
    for i, c in enumerate(counts):
        if i % 2 == 0:
            ax.axvspan(start - 0.5, start + c - 0.5, color="#f1f3f6", lw=0)
        mids.append(start + (c - 1) / 2)
        start += c
    for series, key in ((teacher, "tacotron2"), (student, "fastspeech")):
        ax.plot(x, series[:n] * ms, color=COLORS[key], linewidth=2.6, marker="o", markersize=4)
    top = max(teacher[:n].max(), student[:n].max()) * ms
    ax.text(0, top * 1.08, "Öğretmen", color=COLORS["tacotron2"], fontsize=13, fontweight="bold")
    ax.text(n * 0.13, top * 1.08, "Öğrenci", color=COLORS["fastspeech"], fontsize=13, fontweight="bold")
    ax.set_ylim(0, top * 1.25)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks(mids, ["\n" + w if i % 2 else w for i, w in enumerate(words)], fontsize=15, color=TEXT)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("her nokta, o kelimedeki bir ses", labelpad=8)
    ax.set_ylabel("süre (ms)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    _plain_axes(ax)
    return fig


def durations_clean(teacher: np.ndarray, student: np.ndarray):
    """Frames per sound, teacher vs student, labeled in place instead of a legend."""
    n = min(len(teacher), len(student))
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(10.5, 3.0), layout="constrained")
    for series, key in ((teacher, "tacotron2"), (student, "fastspeech")):
        ax.plot(x, series[:n], color=COLORS[key], linewidth=2.6, marker="o", markersize=4)
    top = max(teacher[:n].max(), student[:n].max())
    ax.text(0, top * 1.08, "Öğretmen", color=COLORS["tacotron2"], fontsize=13, fontweight="bold")
    ax.text(n * 0.13, top * 1.08, "Öğrenci", color=COLORS["fastspeech"], fontsize=13, fontweight="bold")
    ax.set_ylim(0, top * 1.25)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks([])
    ax.set_xlabel("cümledeki sesler, sırayla →")
    ax.set_ylabel("süre (kare)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    _plain_axes(ax)
    return fig


def temperature_figure(classes: list[str], probs: np.ndarray, T: float):
    fig, ax = plt.subplots(figsize=(8.5, 3.4), layout="constrained")
    x = np.arange(len(classes))
    ax.bar(x, probs, color=COLORS["tacotron2"], width=0.55, edgecolor=SURFACE, linewidth=2)
    for i, p in enumerate(probs):
        ax.text(i, p + 0.02, f"%{num(100 * p, 1)}", ha="center", color=TEXT, fontsize=12)
    ax.set_xticks(x, classes)
    ax.tick_params(axis="x", length=0, labelcolor=TEXT)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1], ["%0", "%50", "%100"])
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Öğretmenin cevabı, sıcaklık T = {num(T, 1)}")
    return fig
