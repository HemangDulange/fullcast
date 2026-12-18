"""Training lines for the emotion model, labelled by what the narrator says about them.

Novels often state the feeling outright: "he said angrily", "she answered, with tears in her eyes". Such
phrases label the line next to them. The phrase is then deleted from half of the copies, so the model
also has to read the words themselves. None of the 20 test-set novels is used, and lines whose speech verb
is one of the held-out verbs are dropped.
"""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from fullcast.data.gutenberg import load, path
from fullcast.emotion import EMOTIONS
from fullcast.emotion.context import find_tag, line_context

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work" / "emotion_train.jsonl"
TEST_BOOKS = {
    json.loads(x)["gutenberg"]
    for x in (ROOT / "bench/data/emotion_lines.jsonl").read_text(encoding="utf-8").splitlines()
}
TEST_BOOKS |= {84, 98, 46, 16, 120}
HELD_OUT_VERBS = {
    "whisper",
    "laugh",
    "murmur",
    "shout",
    "exclaim",
    "sob",
    "growl",
    "gasp",
    "sigh",
    "sneer",
    "falter",
    "scream",
}

W = r"(?:\w+[\s,]+){0,3}?"
CUES = {
    "angry": rf"""angrily|furiously|fiercely|indignantly|wrathfully|savagely|irritably|crossly|testily|hotly|sternly|
        sharply|snappishly|peevishly|petulantly|violently|vehemently|harshly|roughly|bitterly\s+angry|impatiently|
        (?:in|with)\s+{W}(?:rage|fury|anger|wrath|indignation|passion|irritation|vexation|exasperation|impatience|temper)|
        stamp(?:ed|ing)\s+(?:his|her)\s+foot|clench(?:ed|ing)\s+(?:his|her)\s+(?:fists?|teeth|hands?)|scowl(?:ed|ing)?|
        glar(?:ed|ing)\s+at|eyes\s+(?:flash(?:ed|ing)|blaz(?:ed|ing))|(?:grew|was|very|growing)\s+(?:angry|furious|indignant)|
        shak(?:ing|ed)\s+(?:his|her)\s+(?:fist|stick)|losing\s+(?:his|her)\s+temper""",
    "sad": rf"""sadly|sorrowfully|mournfully|miserably|tearfully|wistfully|dejectedly|gloomily|dolefully|despairingly|
        hopelessly|forlornly|plaintively|piteously|brokenly|dismally|regretfully|wearily|heavily|
        (?:with|in)\s+{W}(?:tears|grief|sorrow|despair|anguish|misery|sadness|a\s+sob)|bitter\s+tears|
        burst(?:ing)?\s+into\s+tears|began\s+to\s+cry|(?:weeping|crying|sobbing)\b|wiping\s+(?:his|her)\s+eyes|
        tears\s+(?:came|stood|rolled|ran|streamed|filled|in\s+(?:his|her))|voice\s+(?:broke|breaking|choked)|
        broken\s+voice|hanging\s+(?:his|her)\s+head|shaking\s+(?:his|her)\s+head\s+sadly|hid(?:ing)?\s+(?:his|her)\s+face""",
    "happy": rf"""joyfully|joyously|gaily|cheerfully|cheerily|merrily|gleefully|delightedly|happily|jovially|heartily|
        triumphantly|brightly|exultantly|exultingly|gladly|playfully|laughingly|radiantly|good-humou?redly|
        (?:with|in)\s+{W}(?:delight|glee|joy|rapture|triumph|exultation|merriment|enthusiasm|high\s+spirits)|
        clapp(?:ed|ing)\s+(?:his|her|their)\s+hands|beaming|beamed|rubbing\s+(?:his|her)\s+hands|eyes\s+(?:shone|sparkl\w+|danc\w+)|
        with\s+(?:a|an)\s+(?:\w+\s+)?(?:merry|happy|hearty|gay|joyous|joyful|cheerful|bright|ringing)\s+(?:\w+\s+)?(?:laugh|smile|face|voice)|
        (?:delighted|overjoyed|jubilant|radiant|triumphant|exultant)\b|danc(?:ed|ing)\s+(?:about|round|with)""",
    "afraid": rf"""fearfully|timidly|nervously|anxiously|tremulously|uneasily|affrightedly|apprehensively|fright\w+ly|
        (?:with|in)\s+{W}(?:terror|fear|horror|dread|alarm|fright|panic|agitation|apprehension|a\s+shudder|a\s+shiver)|
        trembl(?:ed|ing)|shudder(?:ed|ing)|shiver(?:ed|ing)|(?:turn(?:ed|ing)|grew|growing|deadly|very|quite)\s+(?:pale|white)|
        teeth\s+chatter\w+|(?:frightened|terrified|alarmed|horrified|scared)\b|shr(?:ank|inking)\s+(?:back|away)|voice\s+sh(?:ook|aking)""",
    "surprised": rf"""(?:with|in)\s+{W}(?:surprise|astonishment|amazement|wonder|bewilderment|incredulity)|wonderingly|incredulously|
        (?:surprised|astonished|amazed|astounded|bewildered|thunderstruck|dumbfounded|startled)\b|
        open(?:ed|ing)\s+(?:his|her)\s+eyes\s+(?:wide|very)|star(?:ed|ing)\s+(?:at\s+\w+\s+)?in|rais(?:ed|ing)\s+(?:his|her)\s+eyebrows|
        start(?:ed|ing)\s+(?:up|back)\s+in|eyes\s+wide""",
    "tender": rf"""tenderly|lovingly|fondly|affectionately|gently|soothingly|caressingly|softly|kindly|compassionately|
        pityingly|coaxingly|(?:with|in)\s+{W}(?:tenderness|affection|sympathy|compassion|pity|kindness|a\s+(?:kind|gentle|soft|loving|tender)\s+\w+)|
        kiss(?:ed|ing)\s+(?:him|her|his|the)|strok(?:ed|ing)\s+(?:his|her)|put(?:ting)?\s+(?:his|her)\s+arms?\s+(?:round|around|about)|
        press(?:ed|ing)\s+(?:his|her)\s+hand|pat(?:ted|ting)\s+(?:his|her)|laid\s+(?:his|her)\s+hand\s+(?:gently|softly)""",
    "sarcastic": rf"""sarcastically|ironically|mockingly|sardonically|scornfully|contemptuously|derisively|satirically|jeeringly|
        tauntingly|cynically|sneeringly|disdainfully|dr(?:y|i)ly|sneer(?:ed|ing)?\b|jeer(?:ed|ing)?\b|mock(?:ed|ing)\b|
        (?:with|in)\s+{W}(?:scorn|sarcasm|irony|contempt|derision|mockery|disdain|a\s+sneer|mock\s+\w+)""",
}  # fmt: skip
CUES = {
    k: re.compile(r"(?<![\w-])(?:" + re.sub(r"\s*\n\s*", "", v) + r")(?![\w-])", re.I)
    for k, v in CUES.items()
}
STRONG = re.compile(
    r"fur(?:y|iously)|rage|violent|savage|terror|horror|anguish|despair|burst|rapture|fierce|wrath|passion|agon|scream|vehement|scream|delight|exult|triumph|sob",
    re.I,
)
MILD = re.compile(
    r"cross|impatien|sharp|wistful|wear|regret|cheer|bright|kindly|timid|nervous|uneas|dr(?:y|i)ly|playful|softly|gentl|anxious|surprise",
    re.I,
)
PLAIN = {
    "say",
    "reply",
    "answer",
    "ask",
    "add",
    "continue",
    "observe",
    "remark",
    "inquire",
    "enquire",
    "return",
    "explain",
    "resume",
    "suggest",
    "begin",
    "state",
    "announce",
    "go",
    "respond",
    "inform",
    "tell",
    "agree",
    "",
}
GLAD = re.compile(
    r"glad|happy|joy|delight|hurrah|back|home|safe|found|alive|at last|splendid|lovely|thank", re.I
)
FEELING = re.compile(
    r"tear|smil|laugh|frown|pale|trembl|eager|bitter|ang|joy|sad|fear|sigh|kiss|heart|passion|cold|warm|sharp|soft|loud|low voice|cry|cri|excite|grave|solemn|hast|quick|blush|flush|red",
    re.I,
)


def book_lines(number: int, rng: random.Random):
    book = load(number)
    for i, q in enumerate(book.quotes):
        if q.kind not in ("speech", "thought"):
            continue
        x = line_context(book, i)
        n = len(x.text.split())
        if n < 1 or n > 90 or x.verb in HELD_OUT_VERBS:
            continue
        before, after = x.before[-220:], x.after[:220]
        near = re.split(r"(?<!Mr)(?<!Mrs)(?<!Dr)(?<=[.!?])\s+(?=[A-Z])", after)[0][:140]
        lead = re.split(r"(?<!Mr)(?<!Mrs)(?<!Dr)(?<=[.!?])\s+(?=[A-Z])", before)[-1][-160:]
        found = {e: m for e, rx in CUES.items() if (m := rx.search(near) or rx.search(lead))}
        row = {"verb": x.verb, "word": x.verb_word, "text": x.text, "before": before, "after": after,
               "previous": [p[-200:] for p in x.previous[-2:]], "book": number}  # fmt: skip
        if len(found) == 1:
            e, m = next(iter(found.items()))
            if re.search(
                r"\b(?:not|no|without|never|n’t|n't)\b",
                (near + " " + lead)[:0] + m.string[max(0, m.start() - 22) : m.start()],
            ):
                continue
            if e == "tender" and "!" in x.text and re.search(r"arms|kiss|hand", m.group(0), re.I):
                # A hug with an exclamation is often joy, not tenderness. Keep it only when the words say which.
                if not GLAD.search(x.text):
                    continue
                e = "happy"
            yield {
                **row,
                "emotion": e,
                "cue": m.group(0),
                "strength": 0.8 if STRONG.search(m.group(0)) else 0.35 if MILD.search(m.group(0)) else 0.55,
            }
        elif (
            not found
            and x.verb in PLAIN
            and not FEELING.search(near + " " + lead)
            and "!" not in x.text
            and rng.random() < 0.10
        ):
            yield {**row, "emotion": "neutral", "cue": "", "strength": 0.2}


def contrast_lines() -> list[dict]:
    out = []
    for raw in (Path(__file__).parent / "contrast_lines.txt").read_text(encoding="utf-8").splitlines():
        if not raw or raw.startswith("#"):
            continue
        emotion, strength, before, text, after = (x.strip() for x in raw.split("|"))
        verb, word = find_tag(before, after)
        out.append({"verb": verb, "word": word, "text": text, "before": before, "after": after, "previous": [], "book": 1,
                    "emotion": emotion, "cue": "", "strength": float(strength)})  # fmt: skip
    return out


def main():
    rng = random.Random(3)
    numbers = sorted(int(p.stem) for p in path(1).parent.glob("*.txt"))
    rows = []
    for n in numbers:
        if n in TEST_BOOKS:
            continue
        try:
            rows.extend(book_lines(n, rng))
        except Exception as exc:
            print(n, exc, file=sys.stderr)
    cap = {"angry": 3000, "sad": 2600, "happy": 2800, "afraid": 2600, "neutral": 3600}
    rng.shuffle(rows)
    kept, seen = [], Counter()
    for r in rows:
        if seen[r["emotion"]] < cap.get(r["emotion"], 2600):
            seen[r["emotion"]] += 1
            kept.append(r)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
    print(
        len(numbers),
        "books,",
        len(rows),
        "found",
        Counter(r["emotion"] for r in rows),
        "kept",
        len(kept),
        {e: seen[e] for e in EMOTIONS},
    )


if __name__ == "__main__":
    main()
