"""Word count: how many times each word appears in a text.

Every thread counts the words of its lines in a private dictionary (`for`) and then joins it into the shared one in a
`critical` block. The text is made of a vocabulary of random words drawn with a skewed distribution (a few very
frequent words, many rare ones, as in a natural text) and split in lines of random length.
"""

import numpy as np

from omp4py_bench.core.benchmark import Benchmark

# words: words of the text. vocab: different words that can appear. A class has eight times the words.
_CLASSES = {
    "S": {"words": 5_000_000, "vocab": 20_000, "seed": 0},
    "W": {"words": 40_000_000, "vocab": 50_000, "seed": 0},
    "A": {"words": 320_000_000, "vocab": 100_000, "seed": 0},
    "B": {"words": 2_560_000_000, "vocab": 200_000, "seed": 0},
    "C": {"words": 20_480_000_000, "vocab": 400_000, "seed": 0},
}
_WORDS_PER_LINE = 10
_BLOCK = 2_000_000  # words generated at a time, to keep the memory of the generator low


def _make_inputs(params: dict) -> dict:
    rng = np.random.default_rng(params["seed"])
    vocab, total = params["vocab"], params["words"]
    # the vocabulary: random words of 3 to 10 letters
    letters = rng.integers(ord("a"), ord("z") + 1, size=(vocab, 10), dtype=np.uint8)
    lengths = rng.integers(3, 11, size=vocab)
    words = np.empty(vocab, dtype=object)
    words[:] = [letters[i, : lengths[i]].tobytes().decode("ascii") for i in range(vocab)]
    lines = []
    for start in range(0, total, _BLOCK):
        count = min(_BLOCK, total - start)
        # the text: the cube of a uniform number gives a skewed choice (word 0 is the most frequent)
        ids = (vocab * rng.random(count) ** 3).astype(np.int64)
        text = words[ids].tolist()
        # the lines: random cut points
        cuts = np.sort(rng.integers(0, count, size=count // _WORDS_PER_LINE)).tolist()
        bounds = [0, *cuts, count]
        lines.extend(" ".join(text[a:b]) for a, b in zip(bounds, bounds[1:]))
    return {"lines": lines}


def _check(result: dict, params: dict) -> str | None:
    total = sum(result.values())
    return None if total == params["words"] else f"{total} words counted, the text has {params['words']}"


def _summarize(result: dict) -> tuple[int, int, int]:
    # total words, different words and a checksum that does not depend on the order of the dictionary
    return (
        sum(result.values()),
        len(result),
        sum((len(word) + 1) * count * count for word, count in result.items()),
    )


BENCHMARK = Benchmark(
    name="wordcount",
    title="Word count",
    description="Word frequencies of a text: private dictionaries per thread joined in a critical block.",
    directives=("parallel", "for", "critical"),
    classes=_CLASSES,
    meanings={"words": "words of the text", "vocab": "different words that can appear", "seed": "seed of the text"},
    memory=True,
    work=lambda params: params["words"],
    make_inputs=_make_inputs,
    check=_check,
    summarize=_summarize,
    show=lambda result: f"{sum(result.values()):,} words, {len(result):,} different",
)
