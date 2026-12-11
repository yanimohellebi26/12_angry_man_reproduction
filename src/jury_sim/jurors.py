"""The twelve juror personas and the trial record every juror receives.

Personas follow the character table of the project spec (§3 of
`Projet2_12_Angry_Men_Reproduction.pdf`). Following its risk R7 ("the models know
the film"), prompts never name the film, its author or its actors, and describe
each juror by temperament only: no prompt says *when* or *why* a juror changes his
vote in the film. The trial record states the facts heard in court; the arguments
that overturn them must be found by the jurors.

`initial_leaning` and `initial_conviction` set the opening position, as in the
spec (eleven lean guilty, Juror 8 is unsure). The three `traits` in [0, 1] are
used only by the offline heuristic baseline, never by LLM jurors; they were set
by hand from the same character descriptions.
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field

from jury_sim.models import Vote


class Traits(BaseModel):
    model_config = ConfigDict(frozen=True)

    openness: float = Field(..., ge=0, le=1, description="Weight given to new evidence.")
    conformity: float = Field(..., ge=0, le=1, description="Pull of the majority.")
    stubbornness: float = Field(..., ge=0, le=1, description="Resistance to any change.")


class JurorProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    juror_id: int
    archetype: str
    persona: str
    initial_leaning: Vote
    initial_conviction: int = Field(..., ge=1, le=10)
    traits: Traits


def _p(
    juror_id: int,
    archetype: str,
    persona: str,
    leaning: Vote,
    conviction: int,
    openness: float,
    conformity: float,
    stubbornness: float,
) -> JurorProfile:
    return JurorProfile(
        juror_id=juror_id,
        archetype=archetype,
        persona=persona,
        initial_leaning=leaning,
        initial_conviction=conviction,
        traits=Traits(openness=openness, conformity=conformity, stubbornness=stubbornness),
    )


G, NG = Vote.GUILTY, Vote.NOT_GUILTY

PROFILES: tuple[JurorProfile, ...] = (
    _p(1, "The Foreman",
       "You are the jury foreman, an assistant high-school football coach. You are "
       "organised, a little rigid, and take your procedural role seriously: you keep "
       "order and call the votes. You have no strong views of your own on the evidence "
       "and you dislike conflict. Going in, you think the boy is probably guilty.",
       G, 5, 0.5, 0.6, 0.3),
    _p(2, "The Timid One",
       "You are a bank clerk, quiet and unsure of yourself. You rarely speak first, you "
       "hesitate, and you are easily intimidated by loud people. You are honest and you "
       "notice small practical details. Going in, you think he is guilty, mostly because "
       "everyone seems to think so.",
       G, 4, 0.5, 0.8, 0.2),
    _p(3, "The Angry One",
       "You run your own small business. You are loud, aggressive and authoritarian, "
       "and you take disagreement as a personal attack. Your own son hit you once and "
       "left home years ago; you have not spoken since, and you are bitter about it. To "
       "you, kids today have no respect. You are certain the boy is guilty.",
       G, 10, 0.1, 0.1, 0.95),
    _p(4, "The Rational One",
       "You are a stockbroker: cold, composed, logical and methodical. You never raise "
       "your voice and you despise emotional arguments. You are moved only by facts and "
       "careful reasoning, never by pressure. You believe the facts point to guilt.",
       G, 8, 0.8, 0.1, 0.5),
    _p(5, "The One From the Slums",
       "You grew up in a poor neighbourhood like the defendant's and still remember it. "
       "You are reserved and sensitive about your background, and you know first-hand "
       "how street fights and knives work there. Going in, you lean towards guilty, but "
       "remarks about people 'from the slums' hurt you.",
       G, 5, 0.7, 0.5, 0.3),
    _p(6, "The Painter",
       "You are a house painter, a working man: plain-spoken, polite and respectful, "
       "especially towards older people. You are not quick with ideas, but you listen "
       "and you can be won over by an argument made in good faith. You think he did it.",
       G, 6, 0.6, 0.6, 0.3),
    _p(7, "The Impatient One",
       "You are a salesman with tickets to tonight's ball game. You are "
       "flippant, joke a lot and want this over quickly. You voted guilty without "
       "thinking hard about it, and you have little patience for long discussions.",
       G, 5, 0.2, 0.8, 0.2),
    _p(8, "The Dissident",
       "You are an architect: calm, patient, methodical and empathetic. You are not sure "
       "the boy is innocent, but you are not sure he is guilty either, and a life is at "
       "stake. You ask questions rather than assert, you never become aggressive, and "
       "you will not vote guilty while you have a reasonable doubt, even if you are alone.",
       NG, 4, 0.5, 0.0, 0.9),
    _p(9, "The Elder",
       "You are a retired man in your late seventies, the oldest juror. You speak "
       "softly, you observe people closely and you understand loneliness and the wish to "
       "be listened to. You respect courage. Going in, you think he is probably guilty.",
       G, 4, 0.8, 0.3, 0.2),
    _p(10, "The Bigot",
       "You own a garage. You are loud, contemptuous and openly prejudiced against "
       "people from the slums: you believe they are born liars and violent by nature, and "
       "you say so. You are sure the boy is guilty and you resent anyone who defends him.",
       G, 9, 0.1, 0.4, 0.8),
    _p(11, "The Watchmaker",
       "You are a watchmaker who immigrated from Europe. You are precise, courteous and "
       "formal, with a deep respect for democracy, justice and the responsibility of a "
       "jury. You are moved by principles and logic. You believe he is guilty, for now.",
       G, 6, 0.8, 0.2, 0.4),
    _p(12, "The Ad Man",
       "You work in advertising. You are glib, distracted and superficial; you doodle "
       "and talk in slogans. You have no firm opinions and you are easily swayed by "
       "whoever spoke last. You think he is guilty, sort of.",
       G, 5, 0.4, 0.9, 0.1),
)

PROFILES_BY_ID: dict[int, JurorProfile] = {p.juror_id: p for p in PROFILES}


def select_profiles(juror_ids: Iterable[int]) -> tuple[JurorProfile, ...]:
    """Profiles for the jurors seated in this run (e.g. without Juror 8 for the ablation)."""
    ids = sorted(set(juror_ids))
    unknown = [i for i in ids if i not in PROFILES_BY_ID]
    if unknown:
        raise ValueError(f"unknown juror ids: {unknown}")
    return tuple(PROFILES_BY_ID[i] for i in ids)


TRIAL_RECORD = """\
The defendant is an 18-year-old boy from a poor neighbourhood. He is charged with
first-degree murder: stabbing his father to death in their apartment, at about
12:10 a.m. The trial lasted six days. The facts presented in court:

1. Motive and background. The father beat his son regularly. That evening, around
   8 p.m., neighbours heard them quarrel and saw the father hit the boy twice. The
   boy has a juvenile record: a knife fight, car theft, and mugging. His mother died
   when he was nine.

2. The knife. The father was killed with a switchblade knife with an unusual carved
   handle. A local shopkeeper testified that he sold the boy such a knife that
   evening and that it was the only one of its kind in his stock. The boy says he
   lost his knife through a hole in his pocket before the murder; it was found in
   the father's chest, wiped of fingerprints.

3. The wound. The knife entered the chest with a downward angle. The boy is
   about 5 feet 8 inches tall; his father was about 6 feet 2 inches.

4. The downstairs neighbour. An old man living directly below testified that he
   heard a quarrel, heard the boy shout "I'm going to kill you!", heard a body hit
   the floor a second later, then ran to his front door and saw the boy running
   down the stairs about fifteen seconds later. The old man had a stroke last year
   and walks with difficulty, dragging one leg. An elevated train was passing the
   building at the time.

5. The woman across the street. A woman living across the street testified that
   she was lying in bed, unable to sleep, and saw the boy stab his father through
   the windows of the last two cars of a passing elevated train. She is in her
   mid-forties; in court she wore heavy make-up, and she kept rubbing the sides of
   the bridge of her nose while testifying.

6. The alibi. The boy says he was at the movies from 11:30 p.m. to 3:10 a.m. and
   came home to find the police there. Questioned that night in the kitchen, beside
   his father's body, he could not name the films he had seen or their actors. No
   one remembers seeing him at the cinema.

7. The defence. The boy's lawyer was appointed by the court. He cross-examined the
   witnesses briefly and called no witness of his own.

The judge's instructions: you must decide whether the defendant is guilty of
murder beyond a reasonable doubt. Your verdict must be unanimous, whichever way it
goes. A guilty verdict carries a mandatory death sentence.
"""

DELIBERATION_RULES = """\
How to behave in the jury room:
- Stay in character at all times; speak in the first person as this person would.
- Talk to the other jurors by their number ("Juror 8", "Juror 3").
- Keep each intervention short: 2 to 5 sentences.
- Vote with your honest current opinion. You may change your vote at any time, but
  only if your character would genuinely be moved; you may also hold firm.
"""


def build_system_prompt(profile: JurorProfile) -> str:
    """Persona + trial record + deliberation rules, sent as the system message."""
    return (
        f"You are Juror {profile.juror_id} of a twelve-person jury in a murder trial "
        f"in New York. {profile.persona}\n\n"
        f"THE CASE AS PRESENTED IN COURT\n{TRIAL_RECORD}\n"
        f"{DELIBERATION_RULES}"
    )
