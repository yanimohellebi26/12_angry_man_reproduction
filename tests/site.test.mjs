// node --test tests/site.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { readHash, spotlight, switched, tally, writeHash } from '../site/logic.mjs';

const json = (path) => JSON.parse(readFileSync(new URL(`../${path}`, import.meta.url), 'utf8'));
const published = json('results/llm-gemini35flash-12r.json');
const juries = published.runs.map((_, i) => json(`site/data/jury-${i + 1}.json`));

test('the totals shown at every vote are the published ones', () => {
  published.runs.forEach((run, i) => {
    const shown = juries[i].votes.map((v) => tally(v));
    assert.equal(juries[i].run, run.run_id);
    assert.equal(shown.map((t) => t.notGuilty).join(' '), run.not_guilty_trajectory);
    assert.ok(shown.every((t) => t.notGuilty + t.guilty === 12));
  });
});

test('no jury ends unanimous, as the page says: 10-2 six times, 11-1 four times', () => {
  const ends = juries.map((j) => tally(j.votes.at(-1)).notGuilty).sort();
  assert.deepEqual(ends, [10, 10, 10, 10, 10, 10, 11, 11, 11, 11]);
});

test('switches add up to the change in the totals', () => {
  for (const jury of juries) {
    assert.deepEqual(switched(jury, 0), []);
    for (let v = 1; v < jury.votes.length; v++) {
      const gain = tally(jury.votes[v]).notGuilty - tally(jury.votes[v - 1]).notGuilty;
      assert.equal(switched(jury, v).length, gain); // nobody switches back in these runs
    }
  }
});

test('the spotlight goes to a juror who switched, and stays put otherwise', () => {
  const [jury] = juries;
  assert.equal(spotlight(jury, 1, 4), 4);
  assert.equal(spotlight(jury, 3, 8), switched(jury, 3)[0]);
});

test('links to a moment survive a round trip, bad ones fall back', () => {
  const state = { jury: 3, vote: 7, juror: 9 };
  assert.deepEqual(readHash(writeHash(state), 10), state);
  assert.deepEqual(readHash('', 10), { jury: 1, vote: 0, juror: 8 });
  assert.deepEqual(readHash('#jury=99&vote=x&juror=0', 10), { jury: 10, vote: 0, juror: 1 });
});
