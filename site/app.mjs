import { JURORS, VOTES, readHash, spotlight, switched, tally, writeHash } from './logic.mjs';
import { TEXT } from './text.mjs';

const $ = (id) => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const STEP_MS = 2600;

const stored = (() => { try { return localStorage.getItem('lang'); } catch { return null; } })();
let lang = stored ?? (navigator.language.startsWith('fr') ? 'fr' : 'en');
let index; // the film's votes and the figures of the ten juries
let state = readHash(location.hash, 10);
let timer = 0;
const loaded = new Map(); // jury number -> its thirteen votes

const t = () => TEXT[lang];
const jury = () => loaded.get(state.jury);

async function getJson(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function svg(tag, attrs, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text) node.textContent = text;
  return node;
}

// ---------------------------------------------------------------- built once

function buildSeats() {
  for (let n = 1; n <= JURORS; n++) {
    const seat = el('button', { type: 'button', className: 'seat' },
      el('span', { className: 'chair', textContent: n }),
      el('span', { className: 'ballot' },
        el('span', { className: 'paper' },
          el('span', { className: 'face g' }), el('span', { className: 'face ng' }))));
    seat.addEventListener('click', () => {
      stop();
      go({ juror: n });
      // On a phone the words are below the room: bring them up.
      if (matchMedia('(max-width: 899px)').matches) {
        const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
        $('juror').scrollIntoView({ block: 'nearest', behavior: calm ? 'auto' : 'smooth' });
      }
    });
    $('seats').append(seat);
  }
}

function buildTrack() {
  for (let v = 0; v < VOTES; v++) {
    const bar = el('button', { type: 'button' }, el('i'), el('span'));
    bar.addEventListener('click', () => { stop(); go({ vote: v, juror: state.juror }); });
    $('track').append(bar);
  }
}

function buildJuries() {
  index.juries.forEach((_, i) => {
    const input = el('input', { type: 'radio', name: 'jury', value: i + 1 });
    input.addEventListener('change', () => { stop(); open(i + 1); });
    $('juries').append(el('label', {}, input, el('b'), el('span')));
  });
}

// --------------------------------------------------------------------- render

function renderText() {
  document.documentElement.lang = lang;
  document.title = t().title;
  for (const node of document.querySelectorAll('[data-t]')) node.textContent = t()[node.dataset.t];
  for (const node of document.querySelectorAll('[data-t-label]')) node.ariaLabel = t()[node.dataset.tLabel];
  $('lang').textContent = lang === 'en' ? 'Français' : 'English';
  $('lang').lang = lang === 'en' ? 'fr' : 'en';
  [...$('juries').children].forEach((label, i) => {
    label.querySelector('b').textContent = t().jury(i + 1);
    const ng = index.juries[i].notGuilty.at(-1);
    label.querySelector('span').replaceChildren(el('i', { textContent: `${t().ends} ` }), `${ng}–${JURORS - ng}`);
  });
  for (const face of document.querySelectorAll('.face')) {
    face.textContent = face.classList.contains('ng') ? t().ng : t().g;
  }
}

function jurorButtons(numbers) {
  return numbers.map((n) => {
    const b = el('button', { type: 'button', className: 'ref', textContent: t().juror(n) });
    b.addEventListener('click', () => { stop(); go({ juror: n }); });
    return b;
  });
}

function render() {
  const { vote, juror } = state;
  const turns = jury().votes[vote];
  const count = tally(turns);
  const changed = switched(jury(), vote);
  const turn = turns[juror - 1];

  document.documentElement.style.setProperty('--dusk', vote / (VOTES - 1));
  $('juries').children[state.jury - 1].querySelector('input').checked = true;

  [...$('seats').children].forEach((seat, i) => {
    seat.classList.toggle('not-guilty', turns[i].notGuilty);
    seat.classList.toggle('addressed', turn.to.includes(i + 1));
    seat.setAttribute('aria-pressed', i + 1 === juror);
    seat.ariaLabel = t().seat(i + 1, turns[i].notGuilty);
  });
  $('sheet-ng').textContent = count.notGuilty;
  $('sheet-g').textContent = count.guilty;

  $('vote-name').textContent = vote === VOTES - 1 ? t().hung : t().vote(vote + 1);
  $('vote-tally').textContent = t().tally(count.notGuilty, count.guilty);
  $('prev').disabled = vote === 0;
  $('next').disabled = vote === VOTES - 1;
  $('scrub').value = vote + 1;
  $('scrub').setAttribute('aria-valuetext', `${t().vote(vote + 1)}, ${t().tally(count.notGuilty, count.guilty)}`);

  $('juror-name').textContent = t().juror(juror);
  $('juror-role').textContent = t().roles[juror - 1];
  $('juror-vote').textContent = (changed.includes(juror) ? t().turns : t().votes)(turn.notGuilty);
  $('juror-vote').classList.toggle('ng', turn.notGuilty);
  $('statement').textContent = turn.statement;
  $('conviction').textContent = t().outOf(turn.conviction);
  $('to-row').hidden = !turn.to.length;
  $('to').replaceChildren(...jurorButtons(turn.to));
  $('args-row').hidden = !turn.arguments.length;
  $('args').textContent = turn.arguments.join(', ');
  if (vote === 0) $('changed').textContent = t().first;
  else if (!changed.length) $('changed').textContent = t().none;
  else $('changed').replaceChildren(`${t().changed} `, ...jurorButtons(changed));

  $('track-title').textContent = t().track(juror);
  [...$('track').children].forEach((bar, v) => {
    const { notGuilty, conviction } = jury().votes[v][juror - 1];
    bar.classList.toggle('ng', notGuilty);
    bar.setAttribute('aria-current', v === vote);
    bar.ariaLabel = t().bar(v + 1, notGuilty, conviction);
    bar.style.setProperty('--conviction', conviction);
    bar.lastChild.textContent = conviction;
  });

  const figures = index.juries[state.jury - 1];
  $('curve-note').textContent = t().note(state.jury, figures.dtw, figures.spearman);
  renderPlay();
  renderPlot();
}

function renderPlay() {
  $('play').classList.toggle('on', Boolean(timer));
  $('play-text').textContent = timer ? t().pause : state.vote === VOTES - 1 ? t().replay : t().play;
}

function renderPlot() {
  const box = $('plot');
  const W = box.clientWidth;
  const H = box.clientHeight;
  const m = { l: 28, r: 28, t: 24, b: 26 };
  const x = (v) => m.l + (v * (W - m.l - m.r)) / (VOTES - 1);
  const y = (n) => H - m.b - (n * (H - m.t - m.b)) / JURORS;
  const line = (a) => a.map((n, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(n).toFixed(1)}`).join('');
  const mine = index.juries[state.jury - 1].notGuilty;
  const root = svg('svg', { viewBox: `0 0 ${W} ${H}`, 'aria-hidden': 'true' });

  for (const n of [0, 6, 12]) {
    root.append(svg('line', { class: 'grid', x1: x(0), x2: x(VOTES - 1), y1: y(n), y2: y(n) }),
      svg('text', { x: 0, y: y(n) + 4 }, String(n)));
  }
  for (let v = 0; v < VOTES; v++) {
    root.append(svg('text', { class: v === state.vote ? 'tick here' : 'tick', x: x(v), y: H - 6 }, String(v + 1)));
  }
  root.append(svg('line', { class: 'cursor', x1: x(state.vote), x2: x(state.vote), y1: m.t, y2: H - m.b }));
  index.juries.forEach((j, i) => {
    if (i !== state.jury - 1) root.append(svg('path', { class: 'other', d: line(j.notGuilty) }));
  });
  root.append(svg('path', { class: 'film', d: line(index.film) }));
  index.film.forEach((n, i) => root.append(svg('circle', { class: 'film-dot', cx: x(i), cy: y(n), r: 3 })));
  root.append(
    svg('path', { class: 'mine ahead', d: line(mine) }),
    svg('path', { class: 'mine', d: line(mine.slice(0, state.vote + 1)) }),
    svg('circle', { class: 'mine-dot', cx: x(state.vote), cy: y(mine[state.vote]), r: 6 }),
    svg('text', { class: 'label film-label', x: x(6) + 10, y: y(12) - 6 }, W < 420 ? t().film.split(',')[0] : t().film),
    svg('text', { class: 'label mine-label', x: x(12) - 10, y: y(2) - 2 }, t().jury(state.jury)),
    svg('text', { class: 'label other-label', x: x(12) - 10, y: y(1) + 2 }, t().others));
  box.replaceChildren(root);
}

// -------------------------------------------------------------------- actions

function go(change) {
  if (!jury()) return;
  const next = { ...state, ...change };
  if (change.vote !== undefined) {
    next.vote = Math.min(VOTES - 1, Math.max(0, change.vote));
    if (change.juror === undefined) next.juror = spotlight(jury(), next.vote, state.juror);
  }
  state = next;
  history.replaceState(null, '', writeHash(state));
  render();
}

function stop() {
  clearInterval(timer);
  timer = 0;
  if (index && jury()) renderPlay();
}

function play() {
  if (timer) return stop();
  if (state.vote === VOTES - 1) go({ vote: 0 });
  timer = setInterval(() => {
    go({ vote: state.vote + 1 });
    if (state.vote === VOTES - 1) stop();
  }, STEP_MS);
  renderPlay();
}

let wanted = 0;
async function open(n, vote = 0) {
  wanted = n;
  $('error').hidden = true;
  try {
    index ??= await getJson('data/index.json');
    if (!$('juries').children.length) { buildJuries(); renderText(); }
    if (!loaded.has(n)) loaded.set(n, await getJson(`data/jury-${n}.json`));
  } catch (e) {
    console.warn(e);
    if (wanted === n) $('error').hidden = false;
    return;
  }
  if (wanted !== n) return; // another jury was picked meanwhile
  state = { ...state, jury: n, vote };
  document.body.classList.add('ready');
  go({});
}

buildSeats();
buildTrack();
$('prev').addEventListener('click', () => { stop(); go({ vote: state.vote - 1 }); });
$('next').addEventListener('click', () => { stop(); go({ vote: state.vote + 1 }); });
$('play').addEventListener('click', play);
$('scrub').addEventListener('input', (e) => { stop(); go({ vote: Number(e.target.value) - 1 }); });
$('juror-prev').addEventListener('click', () => { stop(); go({ juror: ((state.juror + 10) % JURORS) + 1 }); });
$('juror-next').addEventListener('click', () => { stop(); go({ juror: (state.juror % JURORS) + 1 }); });
$('retry').addEventListener('click', () => open(wanted, wanted === state.jury ? state.vote : 0));
$('lang').addEventListener('click', () => {
  lang = lang === 'en' ? 'fr' : 'en';
  try { localStorage.setItem('lang', lang); } catch { /* private window: keep it for this visit */ }
  if (index) renderText();
  if (jury()) render();
});
$('plot').addEventListener('click', (e) => {
  const { left, width } = $('plot').getBoundingClientRect();
  stop();
  go({ vote: Math.round(((e.clientX - left - 28) / (width - 56)) * (VOTES - 1)) });
});
addEventListener('keydown', (e) => {
  if (e.altKey || e.ctrlKey || e.metaKey || e.target.matches('input')) return;
  if (e.key === 'ArrowRight') { stop(); go({ vote: state.vote + 1 }); }
  if (e.key === 'ArrowLeft') { stop(); go({ vote: state.vote - 1 }); }
});
addEventListener('hashchange', () => {
  stop();
  state = readHash(location.hash, 10);
  open(state.jury, state.vote);
});
new ResizeObserver(() => { if (jury()) renderPlot(); }).observe($('plot'));

open(state.jury, state.vote);
