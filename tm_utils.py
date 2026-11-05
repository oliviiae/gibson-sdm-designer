"""
Part 2: Tm and primer boundaries.

Tm uses the sum rule, G/C = 4C and A/T = 2C. walk_to_tm grows a primer
outwards from an anchor base until the Tm lands in range, optionally
stopping on a G or C.
"""


def simple_tm(seq: str) -> float:
    """Wallace rule: 4C per G or C, 2C per A or T."""
    seq = seq.upper()
    return sum(4 if b in "GC" else 2 for b in seq if b in "ACGT")


def walk_to_tm(
    seq: str,
    anchor_pos: int,
    direction: int,
    tm_range: tuple[float, float] = (48.0, 54.0),
    must_end_gc: bool = True,
    max_len: int = 60,
) -> tuple[str, int, int, float]:
    """
    Grow a primer out from anchor_pos until its Tm is in range, and if
    must_end_gc, until it also ends on a G or C.

    anchor_pos is always included. direction is +1 to extend towards the
    3' end, -1 towards the 5' end. max_len caps the length.

    Returns (primer, start, end, tm), with start/end as slice indices.
    """
    seq = seq.upper()
    tm_lo, tm_hi = tm_range

    left = anchor_pos
    right = anchor_pos + 1  # slice notation: seq[left:right]

    def current_primer():
        return seq[left:right]

    def end_base():
        """The terminal base in the extension direction."""
        return seq[right - 1] if direction == 1 else seq[left]

    # Sometimes no length gives both an in-range Tm and a G/C end. Keep the
    # best of each so we can settle for one, rather than running out to
    # max_len and returning something like a 43-mer at 170C.
    best_in_window: tuple[int, int] | None = None   # shortest with Tm in range
    best_gc: tuple[float, int, int] | None = None   # G/C end, Tm nearest range
    ideal = False

    for _ in range(max_len):
        tm = simple_tm(current_primer())
        in_window = tm_lo <= tm <= tm_hi
        gc_ok = end_base() in "GC"

        if in_window and (not must_end_gc or gc_ok):
            ideal = True
            break

        if in_window and best_in_window is None:
            best_in_window = (left, right)
        if gc_ok:
            dist = 0.0 if in_window else (tm_lo - tm if tm < tm_lo else tm - tm_hi)
            if best_gc is None or dist < best_gc[0]:
                best_gc = (dist, left, right)

        # Extend on whichever side we are walking towards.
        if direction == 1:
            if right >= len(seq):
                break
            right += 1
        else:
            if left <= 0:
                break
            left -= 1

    if not ideal:
        # An in-range Tm matters more than the G/C end: a primer below the
        # window may not anneal at all. Only settle for the G/C end when
        # nothing lands in the window.
        if best_in_window is not None:
            left, right = best_in_window
        elif best_gc is not None:
            _, left, right = best_gc

    primer = seq[left:right]
    return primer, left, right, simple_tm(primer)
