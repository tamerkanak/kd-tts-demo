// Static version of app.py: the same five tabs, driven by pre-rendered outputs in data.js.
(() => {
  "use strict";
  const KD = window.KD;
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const num = (x, nd = 2) => x.toFixed(nd).replace(".", ","); // Turkish decimal comma
  const pct = (x, nd = 0) => "%" + num(100 * x, nd);
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const KEYS = Object.keys(KD.models);

  const state = { tab: "t1", sid: "n2", seed: 0, speedSid: KD.speed.sids[0], speedIdx: KD.speed.factors.indexOf(1.0), tempIdx: 0 };
  const sentence = () => KD.sentences.find((s) => s.sid === state.sid);

  // ------------------------------------------------------------------ header bits
  $$("[data-meta]").forEach((el) => (el.textContent = KD.meta[el.dataset.meta]));

  // ------------------------------------------------------------------ tabs
  function showTab(id, push = true) {
    if (!$("#" + id)) id = "t1";
    state.tab = id;
    $$(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === id)));
    $$(".panel").forEach((p) => (p.hidden = p.id !== id));
    $$("audio").forEach((a) => a.pause());
    if (push) history.replaceState(null, "", "#" + id);
  }
  $$(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  window.addEventListener("hashchange", () => showTab(location.hash.slice(1), false));

  // Only one sound at a time: starting one pauses the others.
  document.addEventListener("play", (e) => $$("audio").forEach((a) => a !== e.target && a.pause()), true);

  // ------------------------------------------------------------------ sentence chips (tabs 1 and 2)
  function makeChip(label, pressed, hard, onClick) {
    const b = document.createElement("button");
    b.className = "chip" + (hard ? " hard" : "");
    b.textContent = label;
    b.setAttribute("aria-pressed", String(pressed));
    b.addEventListener("click", onClick);
    return b;
  }
  function renderChips() {
    $$('[data-chips="all"]').forEach((box) => {
      box.replaceChildren(
        ...KD.sentences.map((s) =>
          makeChip(s.label, s.sid === state.sid, s.kind === "hard", () => { state.sid = s.sid; render(); })
        )
      );
    });
    $$("[data-sentence]").forEach((el) => (el.textContent = sentence().text));
  }

  // ------------------------------------------------------------------ tab 1: compare
  const seeds = $("[data-seeds]");
  seeds.replaceChildren(
    ...KD.seeds.map((n) => {
      const b = document.createElement("button");
      b.textContent = n;
      b.setAttribute("aria-label", "Tohum " + n);
      b.addEventListener("click", () => { state.seed = n; render(); });
      return b;
    })
  );
  $("[data-reroll]").addEventListener("click", () => {
    state.seed = (state.seed + 1) % KD.seeds.length;
    render();
    $('#cols [data-model="tacotron2"] audio').play().catch(() => {});
  });

  $("#cols").replaceChildren(
    ...KEYS.map((key) => {
      const m = KD.models[key];
      const col = document.createElement("div");
      col.className = "col";
      col.dataset.model = key;
      col.style.setProperty("--model", m.color);
      col.innerHTML = `<h3>${esc(m.role)}: ${esc(m.name)}</h3><p class="how">${esc(m.how)}</p>
        <audio controls preload="none"></audio><div class="metrics"></div><div class="heard"></div>
        <img alt="${esc(m.name)} mel-spektrogramı">`;
      return col;
    })
  );

  function runOf(s, key) {
    return key === "tacotron2" ? s.runs.tacotron2[state.seed] : s.runs[key];
  }
  function metricsHtml(r, key) {
    const total = r.acoustic_s + r.vocoder_s;
    return `<b>Model:</b> ${num(r.acoustic_s)} s · <b>Vocoder:</b> ${num(r.vocoder_s)} s<br>
      <b>Ses uzunluğu:</b> ${num(r.audio_s, 1)} s · <b>RTF:</b> ${num(total / r.audio_s)}
      (yalnız model: ${num(r.acoustic_s / r.audio_s, 3)})<br>
      <b>Parametre:</b> ${num(KD.models[key].params_m, 1)} M · <b>Kare:</b> ${r.frames}`;
  }

  function renderCompare() {
    const s = sentence();
    $$("button", seeds).forEach((b, i) => b.setAttribute("aria-pressed", String(i === state.seed)));
    const t = s.timing.tacotron2, st = s.timing.fastspeech;
    const voc = KEYS.map((k) => s.timing[k].vocoder_s);
    $("#headline").innerHTML = `<h3>Öğrenci, akustik aşamada öğretmenden <b>${num(t.acoustic_s / st.acoustic_s, 1)}× hızlı</b></h3>
      <p>Öğretmen ${num(t.acoustic_s)} s, öğrenci ${num(st.acoustic_s)} s. Ardından üçü de aynı vocoder'ı kullanıyor
      (burada ${num(Math.min(...voc), 1)}–${num(Math.max(...voc), 1)} s, ses uzadıkça artar), bu yüzden uçtan uca fark daha küçük:
      <b>${num((t.acoustic_s + t.vocoder_s) / (st.acoustic_s + st.vocoder_s), 1)}×</b>.</p>
      <p class="muted">Bu cümlede öğretmenin 5 tohumla, öğrencilerin 3 tekrarla çalıştırılmasının medyanı.
      Modellerin kutularındaki süreler seçili çalıştırmaya ait.</p>`;

    KEYS.forEach((key) => {
      const col = $(`#cols [data-model="${key}"]`);
      const r = runOf(s, key);
      const isT = key === "tacotron2";
      const src = isT ? s.audio.tacotron2[state.seed] : s.audio[key];
      const audio = $("audio", col);
      if (audio.getAttribute("src") !== src) audio.src = src;
      $(".metrics", col).innerHTML = metricsHtml(r, key);
      $(".heard", col).innerHTML = r.hyp != null && r.wer != null
        ? `🎧 Dinleyici şunu duydu: <q>${esc(r.hyp)}</q><br>Kelime hata oranı: <b>${pct(r.wer)}</b>`
        : "";
      $("img", col).src = isT ? s.mel.tacotron2[state.seed] : s.mel[key];
    });
    $("#timing").src = s.timing_fig;
    $("#attention").src = s.att[state.seed];
  }

  // ------------------------------------------------------------------ tab 2: inside KD
  function renderInside() {
    const s = sentence(), d = s.dur_stats[state.seed];
    $("[data-seed-now]").textContent = state.seed;
    $("#dur").src = s.dur[state.seed];
    $("#durstats").innerHTML = `Fark en fazla 2 kare olan ses birimi oranı: <b>${pct(d.within2)}</b> (1 kare ≈ 11,6 ms).
      En büyük fark ${d.maxdiff} kare: öğretmenin takıldığı yerler grafikteki sivri tepeler.<br>
      Toplam uzunluk: öğretmen ${d.teacher_frames} kare, öğrenci ${d.student_frames} kare,
      öğretmenin süreleriyle öğrenci ${d.borrowed_frames} kare.`;
    const set = (id, src) => { const a = $(id); if (a.getAttribute("src") !== src) a.src = src; };
    set("#a-t", s.audio.tacotron2[state.seed]);
    set("#a-s", s.audio.fastspeech);
    set("#a-b", s.borrowed[state.seed]);
  }

  // ------------------------------------------------------------------ tab 3: speed
  const speed = $("#speed");
  speed.max = KD.speed.factors.length - 1;
  $("#speed-ticks").replaceChildren(
    ...KD.speed.factors.map((f) => Object.assign(document.createElement("span"), { textContent: num(f, 1) + "×" }))
  );
  function renderSpeed(play = false) {
    const s = KD.sentences.find((x) => x.sid === state.speedSid);
    $("#speed-sentence").textContent = s.text;
    $("#speed-chips").replaceChildren(
      ...KD.speed.sids.map((sid) => {
        const x = KD.sentences.find((y) => y.sid === sid);
        return makeChip(x.label, sid === state.speedSid, false, () => { state.speedSid = sid; renderSpeed(true); });
      })
    );
    speed.value = state.speedIdx;
    const r = KD.speed.runs[state.speedSid][state.speedIdx];
    $("#speed-val").textContent = num(r.factor, 1) + "×";
    const a = $("#a-speed");
    if (a.getAttribute("src") !== r.audio) a.src = r.audio;
    if (play) a.play().catch(() => {});
    $("#speed-md").innerHTML = `Hız <b>${num(r.factor, 1)}×</b> → ses <b>${num(r.audio_s, 1)} s</b>,
      üretim ${num(r.acoustic_s)} s + vocoder ${num(r.vocoder_s)} s. Öğrenci her ses biriminin süresini açıkça
      tahmin ettiği için hız tek bir çarpanla ayarlanıyor; öğretmende böyle bir düğme yok.`;
  }
  speed.addEventListener("input", () => { state.speedIdx = +speed.value; renderSpeed(false); });
  speed.addEventListener("change", () => { state.speedIdx = +speed.value; renderSpeed(true); });

  // ------------------------------------------------------------------ tab 4: temperature
  const temp = $("#temp");
  temp.max = KD.temps.length - 1;
  KD.temp_figs.forEach((src) => { new Image().src = src; }); // small files; preload so the slider feels live
  function renderTemp() {
    temp.value = state.tempIdx;
    $("#temp-val").textContent = num(KD.temps[state.tempIdx], 1);
    $("#temp-fig").src = KD.temp_figs[state.tempIdx];
  }
  temp.addEventListener("input", () => { state.tempIdx = +temp.value; renderTemp(); });

  // ------------------------------------------------------------------ tab 5 + footer
  $("#t5").innerHTML = KD.results_html;
  $("#model-links").innerHTML = KEYS.map((k) => {
    const m = KD.models[k];
    return `<li><b>${esc(m.role)}:</b> <a href="https://huggingface.co/${m.tag}">${esc(m.name)}</a>
      (${num(m.params_m, 1)} M parametre). ${esc(m.how)}</li>`;
  }).join("");

  function render() {
    renderChips();
    renderCompare();
    renderInside();
  }
  render();
  renderSpeed(false);
  renderTemp();
  showTab(location.hash.slice(1) || "t1", false);
})();
