import difflib
import re

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
SWAPS = {"&": " and ", "%": " percent ", "@": " at ", "+": " plus ", "/": " slash "}
SHORT = [("n't", "nt"), ("'re", "re"), ("'ll", "ll"), ("'ve", "ve")]


def spell(number):
    if number < 20:
        return [ONES[number]]
    if number < 100:
        return [TENS[number // 10 - 2]] + ([ONES[number % 10]] if number % 10 else [])
    for size, name in ((1000000, "million"), (1000, "thousand"), (100, "hundred")):
        if number >= size:
            return spell(number // size) + [name] + (spell(number % size) if number % size else [])
    return []


def rank(number):
    words = spell(number) or ["zero"]
    last = words[-1]
    odd = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
    words[-1] = odd.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return words


def sounds(text):
    text = text.lower().replace("\u2019", "'")
    for mark, word in SWAPS.items():
        text = text.replace(mark, word)
    for old, new in SHORT:
        text = text.replace(old, new)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"(?<=[a-z0-9])\.(?=[a-z])", " dot ", text)
    text = re.sub(r"(?<=\d)\.(?=\d)", " point ", text)
    text = re.sub(r"\b(\d{1,6})(?:st|nd|rd|th)\b", lambda m: " ".join(rank(int(m[1]))), text)
    words = []
    for piece in re.findall(r"\d+|[^\W\d_]+(?:'[^\W\d_]+)*", text):
        words += spell(int(piece)) if piece.isdigit() and len(piece) < 10 else [piece.replace("'", "")]
    return words


def key(word):
    for old, new in (("ph", "f"), ("ck", "k"), ("kn", "n"), ("wr", "r"), ("gh", ""), ("x", "ks"), ("q", "k"), ("z", "s")):
        word = word.replace(old, new)
    word = re.sub(r"c(?=[eiy])", "s", word).replace("c", "k")
    word = re.sub(r"[aeiouyhw]", "", word)
    return re.sub(r"(.)\1+", r"\1", word)


def alike(a, b):
    if a == b:
        return 1.0
    close = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    if min(len(a), len(b)) >= 4 and key(a) == key(b) and close >= 0.45:
        return 0.95
    return close


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def tokens(text):
    result = []
    for raw in re.findall(r"\S+", text):
        spoken = sounds(raw)
        if spoken:
            result.append({"text": raw.strip("\"“”()[]*_"), "say": spoken, "stop": bool(re.search(r"[.,;:!?…\u2013\u2014-][\"”)]*$", raw))})
        elif result:
            result[-1]["stop"] = True
    return result


def align(wanted, heard):
    left = ["".join(w["say"]) for w in wanted]
    right = ["".join(sounds(w["word"])) for w in heard]
    n, m = len(left), len(right)
    best = [[1e9] * (m + 1) for _ in range(n + 1)]
    step = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0
    shapes = [(1, 1)] + [(a, b) for a in range(1, 6) for b in range(1, 6) if (a, b) != (1, 1) and min(a, b) <= 2]
    for i in range(n + 1):
        for j in range(m + 1):
            here = best[i][j]
            if here >= 1e9:
                continue
            moves = []
            if i < n:
                moves.append((1, 0, 0.75))
            if j < m:
                moves.append((0, 1, 0.75 if right[j] else 0))
            for a, b in shapes:
                if i + a <= n and j + b <= m:
                    one, two = "".join(left[i : i + a]), "".join(right[j : j + b])
                    if (a, b) == (1, 1):
                        same = alike(one, two)
                        moves.append((1, 1, 0 if same >= 0.95 else 1.3 * (1 - same) + 0.1))
                    elif a == 1 and b == 2 and alike(one, two) >= 0.95:
                        moves.append((1, 2, 0.25))
                    elif one[:1] == two[:1] and abs(len(one) - len(two)) <= 1:
                        off = edits(one, two)
                        if off <= 1:
                            moves.append((a, b, 0.2 * off + 0.02 * (a + b)))
            for a, b, price in moves:
                if here + price < best[i + a][j + b]:
                    best[i + a][j + b] = here + price
                    step[i + a][j + b] = (a, b)
    groups, i, j = [], n, m
    while i or j:
        a, b = step[i][j]
        groups.append((list(range(i - a, i)), list(range(j - b, j))))
        i, j = i - a, j - b
    return groups[::-1]


def place(wanted, heard):
    placed, extra = [], []
    for mine, theirs in align(wanted, heard):
        if not mine:
            extra += [heard[j] for j in theirs if sounds(heard[j]["word"])]
            continue
        if not theirs:
            placed += [{**wanted[i], "state": "missing", "heard": "", "after": placed[-1]["text"] if placed else ""} for i in mine]
            continue
        one = "".join("".join(wanted[i]["say"]) for i in mine)
        two = "".join("".join(sounds(heard[j]["word"])) for j in theirs)
        if one == two:
            state = "ok"
        elif len(mine) != 1 or len(theirs) != 1 or alike(one, two) >= 0.95:
            state = "close"
        else:
            state = "different"
        start, end = heard[theirs[0]]["start"], heard[theirs[-1]]["end"]
        sizes = [len("".join(wanted[i]["say"])) + 1 for i in mine]
        at = start
        for i, size in zip(mine, sizes):
            until = at + (end - start) * size / sum(sizes)
            placed.append(
                {
                    **wanted[i],
                    "state": state,
                    "heard": " ".join(heard[j]["word"] for j in theirs),
                    "group": (mine[0], len(mine)),
                    "start": at,
                    "end": until,
                    "sure": min(heard[j]["sure"] for j in theirs),
                }
            )
            at = until
    return placed, extra
