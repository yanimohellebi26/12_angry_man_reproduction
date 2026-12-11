"""User-turn prompts: the vote call, the running transcript and the JSON contract.

Adapted from `12_angry_man_geopol/src/agents/prompt_builder.py`. The transcript
uses a sliding window (spec decision DA6): the last `context_rounds` rounds are
shown in full, older rounds only as vote tallies, so small local models with short
context windows can follow a long deliberation.
"""

from __future__ import annotations

from collections.abc import Sequence

from jury_sim.models import RoundRecord, RunConfig, Vote, VoteMode

JSON_CONTRACT = """\
Answer with ONLY a JSON object: no text before or after it, no markdown, no <think>.
{
  "statement": "<what you say out loud to the other jurors, 2 to 5 sentences>",
  "vote": "guilty" or "not_guilty",
  "conviction": <integer from 1 to 10: how sure you are of your vote>,
  "addressed_to": [<numbers of the jurors you are answering, possibly empty>],
  "arguments": ["<short label of each piece of evidence you discuss>"]
}"""

CORRECTION = (
    "\n\nYour previous answer was not a valid JSON object matching the schema. "
    "Answer again with ONLY the JSON object."
)

_VOTE_LABEL = {Vote.GUILTY: "guilty", Vote.NOT_GUILTY: "not guilty"}


def _tally_line(round_record: RoundRecord) -> str:
    tally = round_record.tally()
    return f"{tally.guilty} guilty, {tally.not_guilty} not guilty"


def _round_title(round_num: int) -> str:
    return "Initial vote" if round_num == 0 else f"Deliberation round {round_num}"


def build_transcript(
    history: Sequence[RoundRecord], *, vote_mode: VoteMode, context_rounds: int
) -> str:
    """Text of the previous rounds as one juror sees it."""
    lines: list[str] = []
    cutoff = len(history) - context_rounds
    for index, rnd in enumerate(history):
        title = _round_title(rnd.round_num)
        if index < cutoff:
            lines.append(f"--- {title} (summary) --- vote: {_tally_line(rnd)}")
            continue
        lines.append(f"--- {title} ---")
        for turn in sorted(rnd.turns, key=lambda t: t.juror_id):
            vote = (
                f" [votes {_VOTE_LABEL[turn.response.vote]}]"
                if vote_mode is VoteMode.PUBLIC
                else ""
            )
            lines.append(f"Juror {turn.juror_id}{vote}: {turn.response.statement}")
        lines.append(f"Vote after this round: {_tally_line(rnd)}")
    return "\n".join(lines)


def build_user_prompt(
    juror_id: int,
    round_num: int,
    history: Sequence[RoundRecord],
    config: RunConfig,
) -> str:
    """The user message for one juror at one round."""
    if round_num == 0:
        parts = [
            "The jury has just entered the deliberation room. Before any discussion, "
            "the foreman calls for a first vote by show of hands.",
            f"You are Juror {juror_id}. Give your vote and say in one or two sentences "
            "why you vote that way.",
        ]
    else:
        visibility = (
            "Everyone saw how each juror voted."
            if config.vote_mode is VoteMode.PUBLIC
            else "The votes are secret: only the totals are announced."
        )
        parts = [
            f"Deliberation round {round_num} of {config.deliberation_rounds}. {visibility}",
            "",
            "WHAT HAS BEEN SAID SO FAR",
            build_transcript(
                history, vote_mode=config.vote_mode, context_rounds=config.context_rounds
            ),
            "",
            f"You are Juror {juror_id}. Speak now: answer one or two of the other jurors "
            "(put their numbers in addressed_to), raise any point about the evidence you "
            "find important, then vote again.",
        ]
    return "\n".join([*parts, "", JSON_CONTRACT])
