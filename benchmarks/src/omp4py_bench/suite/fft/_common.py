"""The part of the FFT that is the same for every backend: the order of the stages. It is plain Python."""


def transform(n, ln2, x, y, w, sgn, scale, step):  # noqa: PLR0913
    """Transform `x` (it is used as work space) and leave the result in `y`.

    Every call of `step` makes one stage; the data goes from one array to the other, and one copy puts it back in `x`
    when the number of stages needs it.

    Args:
        n: Number of complex values, a power of two.
        ln2: log2 of `n`.
        x: Input, pairs of doubles (re, im). It is destroyed.
        y: Work space, and output.
        w: Table of twiddle factors (re, im).
        sgn: 1.0 for the forward transform, -1.0 for the inverse one.
        scale: Factor applied in every stage (0.5 in the inverse transform divides the result by n).
        step: Function of one stage: `step(n, mj, source, target, w, sgn, scale)`.
    """
    mj = 1
    step(n, mj, x, y, w, sgn, scale)
    if ln2 == 1:
        return
    toggle = True
    for _ in range(ln2 - 2):
        mj *= 2
        if toggle:
            step(n, mj, y, x, w, sgn, scale)
        else:
            step(n, mj, x, y, w, sgn, scale)
        toggle = not toggle
    if toggle:
        x[:] = y
    step(n, n // 2, x, y, w, sgn, scale)


def roundtrips(n, ln2, reps, x, y, w, step):  # noqa: PLR0913
    """`reps` times forward and back, and a last forward transform: the spectrum is left in `y`."""
    for _ in range(reps):
        transform(n, ln2, x, y, w, 1.0, 1.0, step)
        transform(n, ln2, y, x, w, -1.0, 0.5, step)
    transform(n, ln2, x, y, w, 1.0, 1.0, step)
