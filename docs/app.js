// Guided demo: each step has one claim, one action and one number.
// Everything played or drawn here was rendered ahead of time (scripts/export_site.py → data.js).
(() => {
  "use strict";
  const KD = window.KD;
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const num = (x, nd = 2) => x.toFixed(nd).replace(".", ","); // Turkish decimal comma
  const pct = (x, nd = 0) => "%" + num(100 * x, nd);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const S = Object.fromEntries(KD.sentences.map((s) => [s.sid, s]));
  const MAIN = S.n2;  // "Hello everyone, today I will show you …"
  const HARD = S.h1;  // "the the the …"

  $$("[data-say]").forEach((el) => (el.textContent = S[el.dataset.say].text));

  function pills(box, labels, onPick) {
    box.replaceChildren(...labels.map((label, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.addEventListener("click", () => { press(box, i); onPick(i); });
      return b;
    }));
  }
  const press = (box, i) => $$("button", box).forEach((b, j) => b.setAttribute("aria-pressed", String(j === i)));

  // ---------------------------------------------------------------- one shared player
  const player = new Audio();
  let current = null; // the .play button that owns the player
  const ICONS = '<svg class="i-play" viewBox="0 0 16 16"><path d="M4 2.5v11l9-5.5z"/></svg>'
    + '<svg class="i-pause" viewBox="0 0 16 16"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>';

  function release() {
    if (!current) return;
    current.setAttribute("aria-pressed", "false");
    current.closest(".take")?.style.setProperty("--p", "0%");
    current = null;
  }
  function play(btn) {
    if (current === btn && !player.paused) { player.pause(); release(); return; }
    release();
    current = btn;
    btn.setAttribute("aria-pressed", "true");
    player.src = btn.dataset.src;
    player.play().catch(release);
  }
  function playSrc(src) { release(); player.src = src; player.play().catch(() => {}); }
  player.addEventListener("timeupdate", () => {
    const row = current?.closest(".take");
    if (row && player.duration) row.style.setProperty("--p", (100 * player.currentTime / player.duration) + "%");
  });
  player.addEventListener("ended", release);

  // Some rows drive a picture while they play (step 3): play button → fn(progress 0..1), every frame.
  const tickers = new Map();
  let ticking = null, tickRaf = 0;
  function tick() {
    if (ticking) ticking(player.duration ? player.currentTime / player.duration : 0);
    if (!player.paused) tickRaf = requestAnimationFrame(tick);
  }
  player.addEventListener("play", () => {
    const next = tickers.get(current) || null;
    if (ticking && ticking !== next) ticking(0);
    ticking = next;
    cancelAnimationFrame(tickRaf);
    tick();
  });
  player.addEventListener("ended", () => { ticking?.(0); ticking = null; });

  function playButton(src, label) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "play";
    b.dataset.src = src;
    b.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-label", label + " dinle");
    b.innerHTML = ICONS;
    b.addEventListener("click", () => play(b));
    return b;
  }

  // A row: play button (optional), who, optional number, optional text.
  function take({ cls = "", src, who, sub, numHtml = "", heard = null, label = "Dinleyici duydu" }) {
    const row = document.createElement("div");
    row.className = "take " + cls;
    row.append(src ? playButton(src, who) : document.createElement("span"));
    row.insertAdjacentHTML("beforeend",
      `<div class="who">${esc(who)}${sub ? `<small>${esc(sub)}</small>` : ""}</div><div class="num">${numHtml}</div>`
      + (heard != null ? `<p class="heard" data-label="${esc(label)}">${heard}</p>` : ""));
    return row;
  }

  // Words of a transcript that are not in its longest common subsequence with the reference are marked red.
  const norm = (w) => w.toLowerCase().replace(/[^a-z0-9']/g, "");
  function markHeard(ref, hyp) {
    const r = ref.split(/[\s-]+/).map(norm).filter(Boolean);
    const parts = [];
    hyp.split(/\s+/).filter(Boolean).forEach((word) =>
      word.split("-").forEach((text, pi) => parts.push({ text, key: norm(text), first: pi === 0 })));
    const h = parts.map((p) => p.key);
    const L = Array.from({ length: r.length + 1 }, () => new Array(h.length + 1).fill(0));
    for (let i = r.length - 1; i >= 0; i--)
      for (let j = h.length - 1; j >= 0; j--)
        L[i][j] = r[i] && r[i] === h[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
    const ok = new Array(h.length).fill(false);
    for (let i = 0, j = 0; i < r.length && j < h.length;) {
      if (r[i] === h[j]) { ok[j] = true; i++; j++; } else if (L[i + 1][j] >= L[i][j + 1]) i++; else j++;
    }
    return parts.map((p, j) => {
      const t = !p.key || ok[j] ? esc(p.text) : `<mark class="w">${esc(p.text)}</mark>`;
      return (j === 0 ? "" : p.first ? " " : "-") + t;
    }).join("");
  }

  // ---------------------------------------------------------------- step 1: frame by frame vs at once
  const G = KD.guided;
  const T = MAIN.timing.tacotron2.acoustic_s, St = MAIN.timing.fastspeech.acoustic_s;
  const FT = G.frames.tacotron2, FS = G.frames.fastspeech;
  $("#mel-t").src = G.mel.tacotron2;
  $("#mel-s").src = G.mel.fastspeech;
  const stripT = $("#strip-t"), stripS = $("#strip-s"), drawGo = $("#draw-go");
  const resetMeta = () => {
    $("#meta-t").textContent = `0 / ${FT} kare`;
    $("#meta-s").textContent = "tek adımda";
  };
  resetMeta();
  let raf = 0;
  drawGo.addEventListener("click", () => {
    cancelAnimationFrame(raf);
    $("#draw-verdict").hidden = true;
    stripT.style.setProperty("--p", 0);
    stripS.style.setProperty("--p", 0);
    resetMeta();
    drawGo.disabled = true;
    const t0 = performance.now();
    const tick = (now) => {
      const t = (now - t0) / 1000;
      const frames = Math.min(FT, Math.floor(FT * t / T));
      stripT.style.setProperty("--p", frames / FT);
      $("#meta-t").textContent = `${frames} / ${FT} kare`;
      $("#time-t").textContent = num(Math.min(t, T)) + " s";
      if (t >= St) { stripS.style.setProperty("--p", 1); $("#meta-s").textContent = `${FS} kare, tek adımda`; }
      $("#time-s").textContent = num(Math.min(t, St)) + " s";
      if (t < T) { raf = requestAnimationFrame(tick); return; }
      drawGo.disabled = false;
      drawGo.textContent = "Tekrar";
      $("#draw-x").textContent = num(T / St, 1) + "×";
      $("#draw-verdict").hidden = false;
      $("#draw-live").textContent = `Öğretmen ${num(T)} saniye, öğrenci ${num(St)} saniye.`;
    };
    raf = requestAnimationFrame(tick);
  });
  const tTot = T + MAIN.timing.tacotron2.vocoder_s, sTot = St + MAIN.timing.fastspeech.vocoder_s;
  $("#draw-note").textContent = "Şeritler sesin resmi (mel-spektrogram). Süreler bu bilgisayarda ölçüldü ve gerçek hızında "
    + `oynatılıyor. Resmi sese çeviren ortak parça (vocoder) da sayılınca fark ${num(tTot / sTot, 1)}×.`;

  // ---------------------------------------------------------------- step 2: what the listener heard
  const wer = (w) => `%${num(100 * w, 0)}<small>yanlış</small>`;
  const t0 = MAIN.runs.tacotron2[0], s0 = MAIN.runs.fastspeech;
  $("#s2-takes").replaceChildren(
    take({ cls: "t", src: MAIN.audio.tacotron2[0], who: "Öğretmen", sub: "Tacotron 2", numHtml: wer(t0.wer), heard: markHeard(MAIN.text, t0.hyp) }),
    take({ cls: "s", src: MAIN.audio.fastspeech, who: "Öğrenci", sub: "FastSpeech", numHtml: wer(s0.wer), heard: markHeard(MAIN.text, s0.hyp) }),
  );

  // ---------------------------------------------------------------- step 3: how the teacher reads
  // The same teacher run as steps 1-2. While it plays, a line crosses the attention map and the
  // word under the attention peak lights up (data: export_site.word_map → guided.read).
  const R = G.read;
  $("#s3-img").src = R.img;
  $("#s3-n").textContent = G.frames.tacotron2;
  const line = $("#s3-line"), map = $("#s3-map");
  R.words.forEach((w, i) => line.append(Object.assign(document.createElement("span"), { textContent: w }), i < R.words.length - 1 ? " " : ""));
  const wordEls = $$("span", line);
  $("#s3-takes").replaceChildren(take({ cls: "t", src: MAIN.audio.tacotron2[0], who: "Öğretmen", sub: "Tacotron 2" }));
  let lit = -1;
  tickers.set($("#s3-takes .play"), (frac) => {
    const on = frac > 0 && frac < 1;
    map.style.setProperty("--p", frac);
    map.classList.toggle("playing", on);
    const f = Math.floor(frac * R.frames);
    let w = -1;
    if (on) for (const [start, idx] of R.seg) { if (start > f) break; w = idx; }
    if (w !== lit) { wordEls.forEach((el, i) => el.classList.toggle("on", i === w)); lit = w; }
  });

  // ---------------------------------------------------------------- step 4: durations
  $("#s4-fig").src = G.dur; // a typical run: 86% agreement, the median over all normal runs

  // ---------------------------------------------------------------- shared bits for the other pairs
  const stat = (big, cls, text) => `<div class="stat"><b class="${cls}">${big}</b><span>${text}</span></div>`;
  const castLine = (t, s) => `<span><i class="dot t"></i><b>Öğretmen</b> ${esc(t)}</span><span><i class="dot s"></i><b>Öğrenci</b> ${esc(s)}</span>`;
  const P = KD.pairs;

  // ---------------------------------------------------------------- step 5: Whisper → Distil-Whisper
  if (P) {
    const A = P.asr.summary;
    $("#s5-cast").innerHTML = castLine(
      `Whisper small.en · ${num(A.params_m.teacher, 0)} M parametre`,
      `Distil-Whisper small.en · ${num(A.params_m.student, 0)} M`);
    const clips = P.asr.show;
    const sentence = (s) => s.charAt(0) + s.slice(1).toLowerCase();
    function renderClip(i) {
      const c = clips[i];
      release();
      $("#s5-takes").replaceChildren(
        take({ src: c.audio, who: "Gerçek kayıt", sub: `${num(c.audio_s, 1)} s, LibriSpeech (CC BY 4.0)`, heard: esc(sentence(c.ref)), label: "Söylenen" }),
        take({ cls: "t", who: "Öğretmen", sub: "Whisper small.en", numHtml: `${num(c.teacher_s)} s<small>sürdü</small>`, heard: markHeard(c.ref, c.teacher_hyp), label: "Yazdı" }),
        take({ cls: "s", who: "Öğrenci", sub: "Distil-Whisper", numHtml: `${num(c.student_s)} s<small>sürdü</small>`, heard: markHeard(c.ref, c.student_hyp), label: "Yazdı" }),
      );
    }
    pills($("#s5-clips"), clips.map((_, i) => `Kayıt ${i + 1}`), renderClip);
    press($("#s5-clips"), 0);
    renderClip(0);
    $("#s5-stats").innerHTML =
      stat(num(A.speedup_median, 1) + "×", "s", "Öğrenci daha hızlı (kayıt başına medyan)")
      + stat(`${pct(A.wer.teacher.wer, 1)} → ${pct(A.wer.student.wer, 1)}`, "warn", `Yanlış yazılan kelime, öğretmen → öğrenci (${A.clips} kayıt)`)
      + stat(`${A.decoder_layers.teacher} → ${A.decoder_layers.student}`, "", "Yazıyı üreten katman sayısı");
    if (A.encoder_share) $("#s5-note").textContent = "Neden yalnız " + num(A.speedup_median, 1) + "×? Sesi dinleyen kısım "
      + `(kodlayıcı) öğretmenden aynen kopyalandı ve bu bilgisayarda öğrencinin süresinin ${pct(A.encoder_share.student)} kadarı orada geçiyor. `
      + "Kazanç yalnızca yazıyı üreten kısımdan.";

    // ---------------------------------------------------------------- step 6: BERT → DistilBERT
    const M = P.mlm.summary;
    $("#s6-cast").innerHTML = castLine(
      `BERT base · ${num(M.params_m.teacher, 0)} M, ${M.layers.teacher} katman`,
      `DistilBERT · ${num(M.params_m.student, 0)} M, ${M.layers.student} katman`);
    const sents = P.mlm.show;
    const guess = (cls, who, sub, list) => `<div class="guess ${cls}"><h3>${who}<small>${sub}</small></h3>`
      + list.map(([w, p]) => `<div class="g-item"><span class="g-word">${esc(w)}</span><span class="g-bar"><i style="width:${(100 * p).toFixed(1)}%"></i></span><span class="g-p">${pct(p)}</span></div>`).join("")
      + "</div>";
    function renderSent(i) {
      const s = sents[i];
      $("#s6-blank").innerHTML = esc(s.text).replace("[MASK]", "<u>?</u>");
      $("#s6-guesses").innerHTML = guess("t", "Öğretmen", "BERT", s.teacher) + guess("s", "Öğrenci", "DistilBERT", s.student);
    }
    pills($("#s6-sents"), sents.map((_, i) => `Cümle ${i + 1}`), renderSent);
    press($("#s6-sents"), 0);
    renderSent(0);
    $("#s6-stats").innerHTML =
      stat(num(M.speedup_median, 1) + "×", "s", "Öğrenci daha hızlı (cümle başına medyan)")
      + stat(pct(M.agreement), "", `Öğrenci öğretmenle aynı kelimeyi seçti (${M.sentences} kitap cümlesi)`)
      + stat(`${pct(M.accuracy.teacher)} → ${pct(M.accuracy.student)}`, "", "Gizli kelimeyi bulma, öğretmen → öğrenci");
    $("#s6-note").textContent = "Kitap cümlelerinde gizlenen kelime çoğu zaman nadir bir kelime; bu yüzden ikisi de az buluyor "
      + "ve aralarında anlamlı fark yok.";

    // ---------------------------------------------------------------- step 7: summary
    const tts = { tp: KD.models.tacotron2.params_m, sp: KD.models.fastspeech.params_m };
    $("#s7-table").innerHTML = `<thead><tr><th>Alan</th><th>Öğretmen → öğrenci</th><th>Boyut</th><th>Hız</th><th>Bedeli</th></tr></thead><tbody>
      <tr><td>Konuşma sentezi</td><td>Tacotron 2 → FastSpeech</td><td>${num(tts.tp, 0)} M → ${num(tts.sp, 0)} M</td><td><b>${num(T / St, 1)}×</b></td><td>Robotik tını</td></tr>
      <tr><td>Konuşma tanıma</td><td>Whisper → Distil-Whisper</td><td>${num(A.params_m.teacher, 0)} M → ${num(A.params_m.student, 0)} M</td><td><b>${num(A.speedup_median, 1)}×</b></td><td>Yanlış kelime ${pct(A.wer.teacher.wer, 1)} → ${pct(A.wer.student.wer, 1)}</td></tr>
      <tr><td>Metin</td><td>BERT → DistilBERT</td><td>${num(M.params_m.teacher, 0)} M → ${num(M.params_m.student, 0)} M</td><td><b>${num(M.speedup_median, 1)}×</b></td><td>Makaleye göre başarının %3'ü</td></tr>
    </tbody>`;
    $("#s7-note").textContent = "Hızlar bu bilgisayarın işlemcisinde ölçüldü. Konuşma sentezinde öğrenci öğretmenden büyük: "
      + "hız küçülmekten değil, sesi tek seferde üretmekten geliyor. DistilBERT'in bedeli: Sanh vd. (2019), GLUE.";
  }

  $("#results").innerHTML = KD.results_html;

  // ---------------------------------------------------------------- rail: highlight the step in view
  const links = Object.fromEntries($$("#steps-nav a").map((a) => [a.getAttribute("href").slice(1), a]));
  const seen = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      Object.values(links).forEach((a) => a.removeAttribute("aria-current"));
      links[e.target.id]?.setAttribute("aria-current", "step");
    });
  }, { rootMargin: "-40% 0px -55% 0px" });
  $$(".step").forEach((s) => seen.observe(s));
})();
