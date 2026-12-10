// Guided demo: five steps, each with one claim, one action and one number.
// Everything played or drawn here was rendered ahead of time by scripts/export_site.py (data.js).
(() => {
  "use strict";
  const KD = window.KD;
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const num = (x, nd = 2) => x.toFixed(nd).replace(".", ","); // Turkish decimal comma
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const S = Object.fromEntries(KD.sentences.map((s) => [s.sid, s]));
  const MAIN = S.n2;  // "Hello everyone, today I will show you …"
  const HARD = S.h1;  // "the the the …"

  $$("[data-say]").forEach((el) => (el.textContent = S[el.dataset.say].text));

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
  player.addEventListener("timeupdate", () => {
    const row = current?.closest(".take");
    if (row && player.duration) row.style.setProperty("--p", (100 * player.currentTime / player.duration) + "%");
  });
  player.addEventListener("ended", release);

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

  // A row: play button, who, optional number, optional transcript.
  function take({ cls, src, who, sub, numHtml = "", heard = null }) {
    const row = document.createElement("div");
    row.className = "take " + cls;
    row.append(playButton(src, who));
    row.insertAdjacentHTML("beforeend",
      `<div class="who">${esc(who)}${sub ? `<small>${esc(sub)}</small>` : ""}</div><div class="num">${numHtml}</div>`
      + (heard != null ? `<p class="heard">${heard}</p>` : ""));
    return row;
  }

  // ---------------------------------------------------------------- step 1: speed race
  const T = MAIN.timing.tacotron2.acoustic_s, St = MAIN.timing.fastspeech.acoustic_s;
  const lanes = [
    { cls: "t", name: "Öğretmen", sub: "Tacotron 2", time: T },
    { cls: "s", name: "Öğrenci", sub: "FastSpeech", time: St },
  ];
  $("#race-lanes").innerHTML = lanes.map((l) => `
    <div class="lane ${l.cls}">
      <div class="lane-name">${l.name}<small>${l.sub}</small></div>
      <div class="track"><div class="fill"></div><div class="runner"></div></div>
      <div class="result"></div>
    </div>`).join("");
  const laneEls = $$("#race-lanes .lane");
  const go = $("#race-go"), clock = $("#race-clock");
  let raf = 0;

  function race() {
    cancelAnimationFrame(raf);
    $("#race-verdict").hidden = true;
    laneEls.forEach((el) => { el.classList.remove("done"); el.style.setProperty("--p", 0); $(".result", el).textContent = ""; });
    go.disabled = true;
    const t0 = performance.now();
    const tick = (now) => {
      const t = (now - t0) / 1000;
      clock.textContent = num(Math.min(t, T));
      lanes.forEach((l, i) => {
        const el = laneEls[i];
        el.style.setProperty("--p", Math.min(t / l.time, 1));
        if (t >= l.time && !el.classList.contains("done")) {
          el.classList.add("done");
          $(".result", el).textContent = num(l.time) + " s";
        }
      });
      if (t < T) { raf = requestAnimationFrame(tick); return; }
      go.disabled = false;
      go.textContent = "Tekrar";
      $("#race-x").textContent = num(T / St, 1) + "×";
      $("#race-verdict").hidden = false;
      $("#race-live").textContent = `Öğretmen ${num(T)} saniye, öğrenci ${num(St)} saniye.`;
    };
    raf = requestAnimationFrame(tick);
  }
  go.addEventListener("click", race);

  const tTot = T + MAIN.timing.tacotron2.vocoder_s, sTot = St + MAIN.timing.fastspeech.vocoder_s;
  $("#race-note").textContent =
    `Bu bilgisayarda ölçülen model süreleri, gerçek hızında. Sesi dalgaya çeviren ortak vocoder da sayılınca fark ${num(tTot / sTot, 1)}×.`;

  // ---------------------------------------------------------------- step 2: what the listener heard
  // Words of the transcript that are not in the longest common subsequence with the sentence are marked red.
  const norm = (w) => w.toLowerCase().replace(/[^a-z0-9']/g, "");
  function markHeard(ref, hyp) {
    const r = ref.split(/[\s-]+/).map(norm).filter(Boolean);
    const parts = []; // {text, key} for every hyphen part of every word
    hyp.split(/\s+/).filter(Boolean).forEach((word, wi) =>
      word.split("-").forEach((text, pi) => parts.push({ text, key: norm(text), wi, first: pi === 0 })));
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
  const wer = (r) => `%${num(100 * r.wer, 0)}<small>yanlış</small>`;
  const t0 = MAIN.runs.tacotron2[0], s0 = MAIN.runs.fastspeech;
  $("#s2-takes").replaceChildren(
    take({ cls: "t", src: MAIN.audio.tacotron2[0], who: "Öğretmen", sub: "Tacotron 2", numHtml: wer(t0), heard: markHeard(MAIN.text, t0.hyp) }),
    take({ cls: "s", src: MAIN.audio.fastspeech, who: "Öğrenci", sub: "FastSpeech", numHtml: wer(s0), heard: markHeard(MAIN.text, s0.hyp) }),
  );

  // ---------------------------------------------------------------- step 3: the hard sentence
  let tryIdx = 0;
  $("#s3-good").src = KD.guided.att_normal;
  const tries = $("#s3-tries");
  tries.replaceChildren(...KD.seeds.map((seed, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `Deneme ${i + 1}`;
    b.addEventListener("click", () => { tryIdx = i; renderHard(); play($("#s3-takes .take.t .play")); });
    return b;
  }));
  function renderHard() {
    $$("button", tries).forEach((b, i) => b.setAttribute("aria-pressed", String(i === tryIdx)));
    release();
    $("#s3-takes").replaceChildren(
      take({ cls: "t", src: HARD.audio.tacotron2[tryIdx], who: "Öğretmen", sub: `${tryIdx + 1}. deneme` }),
      take({ cls: "s", src: HARD.audio.fastspeech, who: "Öğrenci", sub: "her denemede aynı" }),
    );
    $("#s3-bad").src = KD.guided.att_hard[tryIdx];
  }
  renderHard();

  // ---------------------------------------------------------------- step 4: durations
  $("#s4-fig").src = KD.guided.dur; // a typical run: 86% agreement, the median

  // ---------------------------------------------------------------- step 5: speed control
  const speeds = KD.speed.runs.n2;
  const normal = speeds.find((r) => r.factor === 1.0);
  const speedBox = $("#s5-speeds");
  speedBox.replaceChildren(...speeds.map((r) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = num(r.factor, 1).replace(",0", "") + "×";
    b.addEventListener("click", () => {
      $$("button", speedBox).forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      release();
      player.src = r.audio;
      player.play().catch(() => {});
      $("#s5-note").textContent = `Ses ${num(r.audio_s, 1)} s (normal hızda ${num(normal.audio_s, 1)} s). Öğretmende böyle bir ayar yok.`;
    });
    return b;
  }));
  $("#s5-note").textContent = "Öğrenci her sesin süresini bildiği için hız tek bir sayıyla değişiyor. Öğretmende böyle bir ayar yok.";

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
