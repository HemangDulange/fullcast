"""Give every character a voice.

The choice is an optimisation. Each character has a cost for each voice (does it fit the gender, age and
manner in the text?), and each pair of characters has a cost for sounding alike, weighted by how often they
speak in turn. Small roles may share voices, but not with people they talk to. Everything is seeded and
ordered, so the same book always gets the same cast.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fullcast.casting.traits import Traits
from fullcast.casting.voices import VoiceBank
from fullcast.speakers.names import Person

NARRATOR = "Narrator"
SMALL_ROLE = 4  # characters with fewer lines than this may share a voice with others
VERSION = 1
_PITCH = {  # target median pitch in Hz
    ("F", "child"): 260, ("F", "young"): 215, ("F", "adult"): 195, ("F", "old"): 170,
    ("M", "child"): 190, ("M", "young"): 135, ("M", "adult"): 115, ("M", "old"): 100,
}  # fmt: skip


@dataclass(slots=True)
class Role:
    name: str
    aliases: list[str]
    gender: str
    age: str
    manner: list[str]
    lines: int
    voice: str = ""
    evidence: list[str] = field(default_factory=list)
    reason: str = ""
    chosen_by: str = "fullcast"  # or "reader", or "earlier book"
    active: bool = True  # False for someone kept from an earlier book who does not speak in this one


@dataclass(slots=True)
class Cast:
    book: str
    roles: list[Role]  # the narrator first, then by number of lines
    version: int = VERSION

    def role(self, name: str) -> Role | None:
        return next((r for r in self.roles if name == r.name or name in r.aliases), None)

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Cast:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("version", 0) > VERSION:
            raise ValueError("This cast file was made by a newer version of Fullcast.")
        return cls(raw["book"], [Role(**r) for r in raw["roles"]])


def conversation_weights(
    speakers: Sequence[int | None], chapters: Sequence[int], reach: int = 3
) -> Counter[tuple[int, int]]:
    """How much each pair of characters talks: 1 for neighbouring lines, less up to ``reach`` lines apart."""
    out: Counter[tuple[int, int]] = Counter()
    for i, a in enumerate(speakers):
        for d in range(1, reach + 1):
            if i + d >= len(speakers) or chapters[i + d] != chapters[i]:
                break
            b = speakers[i + d]
            if a is not None and b is not None and a != b:
                out[(min(a, b), max(a, b))] += 1 / d  # type: ignore[assignment]
    return out


def fit_cost(traits: Traits, bank: VoiceBank, accent: str) -> NDArray[np.float64]:
    """How badly each voice suits a character, 0 being perfect."""
    cost = np.zeros(len(bank.voices))
    gender = traits.gender
    target = _PITCH.get((gender, traits.age))
    for i, v in enumerate(bank.voices):
        c = 0.0
        if gender in "MF" and v.gender != gender and not (traits.age == "child" and v.gender == "F"):
            c += 10
        if target is not None:
            wanted = target * (0.9 if "deep" in traits.manner else 1.1 if "high" in traits.manner else 1.0)
            c += 2.0 * abs(np.log2(v.pitch / wanted))
        if v.accent != accent:
            c += 0.25
        c += 0.05 * (len(v.parts) - 1)  # prefer the model's own voices when nothing else decides
        cost[i] = c
    return cost


def assign(
    fit: NDArray[np.float64], talk: NDArray[np.float64], similarity: NDArray[np.float64], fixed: dict[int, int],
    may_share: NDArray[np.bool_], order: Sequence[int], rounds: int = 4, seed: int = 0,
) -> list[int]:  # fmt: skip
    """Minimise fit + sum of talk * similarity, where big roles never share a voice.

    Greedy placement in order of importance, then repeated single moves and swaps until nothing improves,
    restarted a few times from shuffled orders. ``fixed`` roles keep their voice.
    """
    n, _v = fit.shape
    share_cost = np.where(may_share[:, None] & may_share[None], 0.0, 50.0)
    # Sounding alike matters a little even for people who never talk, so nobody is confused across a book.
    weight = talk + 0.02
    np.fill_diagonal(weight, 0)

    def table(i: int, at: list[int], skip: int = -1) -> NDArray[np.float64]:
        total = fit[i].copy()
        for j in range(n):
            if j in (i, skip) or at[j] < 0:
                continue
            total += weight[i, j] * similarity[at[j]]
            total[at[j]] += share_cost[i, j]
        return total

    def energy(at: list[int]) -> float:
        a = np.asarray(at)
        same = (a[:, None] == a[None]) & ~np.eye(n, dtype=bool)
        return float(
            fit[np.arange(n), a].sum()
            + (weight * similarity[a[:, None], a[None]]).sum() / 2
            + (share_cost * same).sum() / 2
        )

    best: tuple[float, list[int]] | None = None
    rng = random.Random(seed)
    for attempt in range(rounds):
        seq = [i for i in order if i not in fixed]
        if attempt:
            rng.shuffle(seq)
        at = [-1] * n
        for i, x in fixed.items():
            at[i] = x
        for i in seq:
            at[i] = int(np.argmin(table(i, at)))
        for _ in range(30):
            changed = False
            for i in seq:
                t = table(i, at)
                x = int(np.argmin(t))
                if t[x] < t[at[i]] - 1e-9:
                    at[i] = x
                    changed = True
            now = energy(at)
            for p, i in enumerate(seq):
                for j in seq[p + 1 :]:
                    if at[i] == at[j]:
                        continue
                    at[i], at[j] = at[j], at[i]
                    e = energy(at)
                    if e < now - 1e-9:
                        now, changed = e, True
                    else:
                        at[i], at[j] = at[j], at[i]
            if not changed:
                break
        e = energy(at)
        if best is None or e < best[0] - 1e-9:
            best = (e, at)
    assert best is not None
    return best[1]


def make_cast(
    title: str, people: list[Person], traits: dict[int, Traits], speakers: Sequence[int | None], chapters: Sequence[int],
    bank: VoiceBank, narrator_voice: str = "bm_george", accent: str = "british", earlier: Cast | None = None,
) -> Cast:  # fmt: skip
    """Cast a book. With ``earlier`` (this book's saved cast, or a prequel's) every known voice is kept."""
    counts = Counter(s for s in speakers if s is not None)
    talk = conversation_weights(speakers, chapters)
    speaking = sorted(
        (p for p in people if counts[p.id] and not p.narrator), key=lambda p: (-counts[p.id], p.name)
    )
    told = next((p for p in people if p.narrator), None)
    old = {r.name: r for r in earlier.roles} if earlier else {}

    def known(p: Person) -> Role | None:
        if not earlier:
            return None
        votes = Counter(
            r.name for a in [p.name, *p.aliases] if (r := earlier.role(a)) is not None and r.name != NARRATOR
        )
        return old[votes.most_common(1)[0][0]] if votes else None

    narrator = Role(
        NARRATOR,
        [told.name, *told.aliases] if told else [],
        told.gender if told else "U",
        "adult",
        [],
        counts[told.id] if told else 0,
    )
    prior = old.get(NARRATOR)
    narrator.voice = prior.voice if prior else narrator_voice
    narrator.reason = prior.reason if prior else "default narrator"
    narrator.chosen_by = prior.chosen_by if prior else "fullcast"
    if told:
        narrator.evidence = [
            "the narration says “I”" + (f"; others call them {told.name}" if told.name != NARRATOR else "")
        ]

    ids = [p.id for p in speaking]
    n = len(ids) + 1  # position 0 is the narrator, heard next to everybody
    position = {pid: i + 1 for i, pid in enumerate(ids)}
    t = np.zeros((n, n))
    for (a, b), w in talk.items():
        ia, ib = (0 if told and x == told.id else position.get(x, -1) for x in (a, b))
        if ia >= 0 and ib >= 0 and ia != ib:
            t[ia, ib] += w
            t[ib, ia] += w
    top = max(1.0, float(np.max(t)))
    t = 4.0 * np.sqrt(t / top)  # frequent partners dominate, but rare ones still count
    t[0, 1:] = t[1:, 0] = np.maximum(t[0, 1:], 1.5)
    fit = (
        np.vstack([np.zeros(len(bank.voices)), *(fit_cost(traits[i], bank, accent) for i in ids)])
        if ids
        else np.zeros((1, len(bank.voices)))
    )
    fixed = {0: bank.index[narrator.voice]}
    kept: dict[int, Role] = {}
    taken: set[str] = set()
    for p in speaking:
        r = known(p)
        if r is not None and r.name not in taken and r.voice in bank.index:
            taken.add(r.name)
            kept[p.id] = r
            fixed[position[p.id]] = bank.index[r.voice]
    small = np.array([False, *(counts[i] < SMALL_ROLE for i in ids)])
    at = assign(fit, t, bank.similarity, fixed, small, range(1, n))

    roles = [narrator]
    for p in speaking:
        i = position[p.id]
        tr, v = traits[p.id], bank.voices[at[i]]
        role = Role(
            p.name,
            sorted({p.name, *p.aliases}),
            tr.gender,
            tr.age,
            tr.manner,
            counts[p.id],
            v.id,
            tr.evidence,
        )
        if p.id in kept:
            r = kept[p.id]
            role.name, role.aliases = r.name, sorted({*r.aliases, *role.aliases})
            role.reason, role.chosen_by = (
                r.reason,
                r.chosen_by if earlier and earlier.book == title else "earlier book",
            )
        else:
            others = [(t[i, j], j) for j in range(1, n) if j != i and t[i, j] > 0]
            partner = max(others)[1] if others else None
            role.reason = f"{v.accent} {'woman' if v.gender == 'F' else 'man'}, {v.pitch:.0f} Hz"
            if partner is not None:
                role.reason += f"; distance {bank.distance(v.id, bank.voices[at[partner]].id):.2f} from {speaking[partner - 1].name}, who they talk to most"
        roles.append(role)
    if earlier:  # people from an earlier book who do not speak here keep their place for the next one
        for r in earlier.roles:
            if r.name != NARRATOR and r.name not in taken:
                roles.append(Role(**{**asdict(r), "active": False, "lines": 0}))
    return Cast(title, roles)
