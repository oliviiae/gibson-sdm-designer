"""Part 4: where primers B and C start and stop, and the overlap they share."""

from dataclasses import dataclass
from Bio.Seq import Seq

from tm_utils import simple_tm, walk_to_tm


@dataclass
class PrimerBCResult:
    # Primer B: reverse primer, pairs with A for fragment "ab".
    b_start: int
    b_end: int
    primer_b: str          # the oligo to order, reverse complemented
    primer_b_fwd: str      # same span read off the template, for positions
    tm_b: float            # whole oligo
    tm_b_anneal: float     # priming region only

    # Primer C: forward primer, pairs with D for fragment "cd".
    c_start: int           # same as overlap_start
    c_end: int             # exclusive
    primer_c: str          # the oligo to order, template sequence as-is
    tm_c_full: float       # whole oligo
    tm_c_anneal: float     # priming region only

    # Overlap
    overlap_start: int
    overlap_end: int
    overlap_seq: str
    tm_overlap_fwd: float
    tm_overlap_rc: float

    mutation_in_overlap: bool = True
def find_bc_overlap(
    seq: str,
    search_from: int,
    must_cover: int | None = None,
    must_cover_from: int | None = None,
    min_len: int = 16,
    tm_range: tuple[float, float] = (48.0, 54.0),
    max_search: int = 120,
    max_start_shift: int = 40,
    c_end: int | None = None,
) -> tuple[str, int, int, float, float]:
    """Find the overlap shared by primers B and C."""
    seq = seq.upper()
    tm_lo, tm_hi = tm_range

    best: tuple[str, int, int, float, float] | None = None
    best_imbalance = None

    for start in range(search_from, search_from + max_start_shift + 1):
        if start >= len(seq) or seq[start] not in "GC":
            continue
        if must_cover_from is not None and start > must_cover_from:
            break   # sliding further right can only drop the mutation too
        for length in range(min_len, min_len + max_search):
            end = start + length
            if end > len(seq):
                break
            if must_cover is not None and end <= must_cover:
                continue   # doesn't cover the mutation yet
            window = seq[start:end]
            if window[-1] not in "GC":
                continue
            tm_fwd = simple_tm(window)
            tm_rc  = simple_tm(str(Seq(window).reverse_complement()))
            if not (tm_lo <= tm_fwd <= tm_hi and tm_lo <= tm_rc <= tm_hi):
                continue
            if c_end is None:
                return window, start, end, tm_fwd, tm_rc
            len_b = end - search_from
            len_c = c_end - start
            imbalance = abs(len_b - len_c)
            if best_imbalance is None or imbalance < best_imbalance:
                best = (window, start, end, tm_fwd, tm_rc)
                best_imbalance = imbalance
                if imbalance == 0:
                    return best  # can't do better than exactly equal

    if best is not None:
        return best

    raise RuntimeError(
        f"No overlap window ≥{min_len}bp with Tm in {tm_range}, G/C at both "
        f"ends, and covering positions {must_cover_from}-{must_cover} found "
        f"starting near position {search_from}."
    )


def design_bc_primers(
    mutated_seq: str,
    changed_positions: list[int],
    tm_range: tuple[float, float] = (48.0, 54.0),
    min_overlap: int = 16,
    original_seq: str | None = None,
) -> PrimerBCResult:
    """Design primers B and C."""
    mutated_seq = mutated_seq.upper()
    first_mut = min(changed_positions)
    last_mut  = max(changed_positions)

    walk_first, walk_last = first_mut, last_mut
    if original_seq is not None:
        diffs = [
            i for i, (m, o) in enumerate(zip(mutated_seq, original_seq.upper()))
            if m != o
        ]
        if diffs:
            walk_first = min(walk_first, diffs[0])
            walk_last = max(walk_last, diffs[-1])

    b_anchor = max(0, walk_first - 1)
    _, b_start, _, _ = walk_to_tm(
        mutated_seq,
        anchor_pos=b_anchor,
        direction=-1,
        tm_range=tm_range,
        must_end_gc=True,
    )

    # Step 2: primer C's end, the mirror of step 1, anchored on the base
    # just after the last change.
    c_anchor = min(len(mutated_seq) - 1, walk_last + 1)
    _, _, c_end, _ = walk_to_tm(
        mutated_seq,
        anchor_pos=c_anchor,
        direction=1,
        tm_range=tm_range,
        must_end_gc=True,
    )

    kw = dict(search_from=b_start, must_cover=last_mut, min_len=min_overlap,
              tm_range=tm_range, c_end=c_end)
    mutation_in_overlap = True
    try:
        overlap_seq, ov_start, ov_end, tm_ov_fwd, tm_ov_rc = find_bc_overlap(
            mutated_seq, must_cover_from=first_mut, **kw
        )
    except RuntimeError:
        overlap_seq, ov_start, ov_end, tm_ov_fwd, tm_ov_rc = find_bc_overlap(
            mutated_seq, **kw
        )
        mutation_in_overlap = False

    if ov_end >= c_end:
        _, _, c_end, _ = walk_to_tm(
            mutated_seq,
            anchor_pos=min(len(mutated_seq) - 1, max(ov_end, walk_last + 1)),
            direction=1,
            tm_range=tm_range,
            must_end_gc=True,
        )
        if ov_end >= c_end:
            raise RuntimeError(
                f"Overlap end (position {ov_end}) reached or passed primer C's "
                f"end (position {c_end}) even after re-anchoring the search at "
                f"the overlap's actual end, leaving no unique annealing region "
                f"for primer C. Try a smaller --min-overlap, or the construct "
                f"may not have enough sequence left downstream."
            )

    # Step 4: the oligos themselves. B primes back towards A, so it is
    # reverse complemented; C primes forward towards D, so it is not.
    primer_b_fwd = mutated_seq[b_start:ov_end]           # as read off the template
    primer_b     = str(Seq(primer_b_fwd).reverse_complement())
    primer_c     = mutated_seq[ov_start:c_end]

    if original_seq is not None:
        original_seq = original_seq.upper()
        b_mismatches = [
            i for i in range(b_start, ov_end)
            if i < len(original_seq) and mutated_seq[i] != original_seq[i]
        ]
        b_anneal_end = min(b_mismatches) if b_mismatches else ov_end
        c_mismatches = [
            i for i in range(ov_start, c_end)
            if i < len(original_seq) and mutated_seq[i] != original_seq[i]
        ]
        c_anneal_start = (max(c_mismatches) + 1) if c_mismatches else ov_start
    else:
        b_anneal_end = ov_start
        c_anneal_start = ov_end

    return PrimerBCResult(
        b_start=b_start,
        b_end=ov_end,
        primer_b=primer_b,
        primer_b_fwd=primer_b_fwd,
        tm_b=simple_tm(primer_b_fwd),
        tm_b_anneal=simple_tm(mutated_seq[b_start:b_anneal_end]),

        c_start=ov_start,
        c_end=c_end,
        primer_c=primer_c,
        tm_c_full=simple_tm(primer_c),
        tm_c_anneal=simple_tm(mutated_seq[c_anneal_start:c_end]),

        overlap_start=ov_start,
        overlap_end=ov_end,
        overlap_seq=overlap_seq,
        tm_overlap_fwd=tm_ov_fwd,
        tm_overlap_rc=tm_ov_rc,
        mutation_in_overlap=mutation_in_overlap,
    )
