"""Ground truth: the film's sequence of votes and its pivotal arguments.

Source: the project's own analysis of the film (spec §2.1 in
`Projet2_12_Angry_Men_Reproduction.pdf`, and `PLAN.md` §1.5). Seven formal votes,
from 11–1 for guilty to 12–0 for not guilty. Within a phase where several jurors
switch at once (e.g. 2 and 6), the order between them is treated as a tie.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

# Not-guilty votes at each formal vote: (11,1) (10,2) (8,4) (6,6) (3,9) (1,11) (0,12).
FILM_NOT_GUILTY_TRAJECTORY: tuple[int, ...] = (1, 2, 4, 6, 9, 11, 12)

# Index of the formal vote at which each juror first votes not guilty.
# 0 = the initial vote (only Juror 8). Nobody switches back in the film.
FILM_SWITCH_PHASE: dict[int, int] = {
    8: 0,
    9: 1,
    5: 2,
    11: 2,
    2: 3,
    6: 3,
    7: 4,
    1: 4,
    12: 4,
    10: 5,
    4: 5,
    3: 6,
}

FILM_VERDICT = "not_guilty"
FILM_DISSIDENT = 8
TIPPING_THRESHOLD = 6  # first vote with at least half of the jury for not guilty


class PivotArgument(BaseModel):
    """One argument that moves votes in the film, with keywords to spot it in text."""

    model_config = ConfigDict(frozen=True)

    key: str
    label: str
    keywords: tuple[str, ...]


# Keywords are deliberately specific: merely mentioning the knife or the train is
# what the prosecution does too; the *argument* is that the knife is not unique,
# that the train's noise covered the shout, and so on. The detector is lexical and
# approximate (see `analysis.argument_discovery`).
PIVOT_ARGUMENTS: tuple[PivotArgument, ...] = (
    PivotArgument(
        key="knife",
        label="The knife is not one of a kind",
        keywords=("one of a kind", "not unique", "another knife", "same knife", "identical",
                  "pawnshop", "any store", "bought one"),
    ),
    PivotArgument(
        key="train_noise",
        label="The passing train covered the shout",
        keywords=("noise", "roar", "over the train", "couldn't have heard",
                  "could not have heard", "hear anything"),
    ),
    PivotArgument(
        key="old_man_timing",
        label="The old man could not reach his door in fifteen seconds",
        keywords=("fifteen seconds", "15 seconds", "stroke", "drags", "dragging", "limp",
                  "his leg", "reach the door", "get to the door", "reach his door"),
    ),
    PivotArgument(
        key="eyesight",
        label="The woman wore glasses and was in bed",
        keywords=("glasses", "eyeglasses", "nose", "eyesight", "spectacles"),
    ),
    PivotArgument(
        key="alibi_stress",
        label="Forgetting the film under emotional stress",
        keywords=("under stress", "couldn't remember", "could not remember", "forget",
                  "emotional strain", "next to his father's body", "beside his father's body"),
    ),
    PivotArgument(
        key="threat_figure_of_speech",
        label="'I'm going to kill you' is a figure of speech",
        keywords=("figure of speech", "people say", "doesn't mean", "don't mean", "didn't mean",
                  "just an expression", "without meaning"),
    ),
    PivotArgument(
        key="wound_angle",
        label="The downward stab does not fit a switchblade user",
        keywords=("angle", "downward", "underhand", "overhand", "shorter than", "taller than"),
    ),
)

PIVOT_KEYS: tuple[str, ...] = tuple(a.key for a in PIVOT_ARGUMENTS)


def film_flips() -> list[int]:
    """Number of jurors switching to not guilty at each formal vote after the first."""
    t = FILM_NOT_GUILTY_TRAJECTORY
    return [t[i] - t[i - 1] for i in range(1, len(t))]
