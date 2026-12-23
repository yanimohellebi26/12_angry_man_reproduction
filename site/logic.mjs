// Everything the page counts or decides, without the DOM (tested by tests/site.test.mjs).

export const VOTES = 13; // the initial vote, then 12 deliberation rounds
export const JURORS = 12;

/** Votes of one ballot round, counted from what each juror voted. */
export function tally(turns) {
  const notGuilty = turns.filter((t) => t.notGuilty).length;
  return { notGuilty, guilty: turns.length - notGuilty };
}

/** Juror numbers whose vote differs from their previous one. */
export function switched(jury, vote) {
  if (vote === 0) return [];
  return jury.votes[vote]
    .map((t, i) => (t.notGuilty !== jury.votes[vote - 1][i].notGuilty ? i + 1 : 0))
    .filter(Boolean);
}

/** Who to show when a vote opens: someone who just changed their mind, else the same juror. */
export function spotlight(jury, vote, current) {
  const changed = switched(jury, vote);
  return changed.length && !changed.includes(current) ? changed[0] : current;
}

const clamp = (value, min, max, fallback) => {
  const n = Number.parseInt(value, 10);
  return Number.isNaN(n) ? fallback : Math.min(max, Math.max(min, n));
};

/** "#jury=3&vote=8&juror=9" (all counted from 1) -> state; anything invalid falls back. */
export function readHash(hash, juries) {
  const q = new URLSearchParams(hash.replace(/^#/, ''));
  return {
    jury: clamp(q.get('jury'), 1, juries, 1),
    vote: clamp(q.get('vote'), 1, VOTES, 1) - 1,
    juror: clamp(q.get('juror'), 1, JURORS, 8),
  };
}

export const writeHash = ({ jury, vote, juror }) => `#jury=${jury}&vote=${vote + 1}&juror=${juror}`;
