"""
Part 4: where primers B and C start and stop, and the overlap they share.

Primer B pairs with A to make fragment "ab". A primes forward, so B sits
at the far end and has to prime back towards it, which makes B the
reverse complement of its stretch of template. Primer C pairs with D to
make fragment "cd", sits at the near end and primes forward, so it is the
template sequence as-is.

The two fragments are joined by the overlap they share, which carries the
mutation.

About the Tm fields on PrimerBCResult: tm_b and tm_c_full are for the
whole oligo, while tm_b_anneal and tm_c_anneal cover only the priming
region, meaning the clean run of bases either side of the outermost
mutation. That clean run is what has to anneal to template; mismatches
further back are tolerated. Note it is not the same as "past the
overlap", since the overlap often reaches beyond the last mutated base to
meet its own Tm and G/C requirements.

Wallace Tm is the same forwards and reverse-complemented, because
reverse-complementing preserves base composition, so tm_overlap_fwd and
tm_overlap_rc always agree. Both are kept in case the Tm rule changes.
"""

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

    # False when no window could start before the mutation and end after
    # it, leaving the overlap downstream so only primer B carries the
    # mutation. The construct still comes out right, since fragment "ab"
    # supplies the mutated base, but primer C ends up plain wild type.
    # The pipeline warns when this happens.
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
    """
    Find the overlap shared by primers B and C.

    The protocol asks for a window that starts and ends on a G or C, has
    its Tm in range on both strands, is at least min_len long, and covers
    the mutation. Covering it means starting at or before must_cover_from,
    the first mutated base, and ending past must_cover, the last one.
    Both halves matter: since the overlap is what B and C share, a window
    that ends past the mutation but starts after it leaves the mutation
    out of primer C altogether.

    Only the overlap's end has to line up with primer B's end, so the
    start can move. We try search_from first, which is already on a G or C,
    then slide right one base at a time up to max_start_shift, because a
    G/C start, a G/C end and an in-range Tm cannot always be satisfied
    from one fixed starting point.

    Passing c_end turns on length balancing: every valid window is
    considered and the one that makes B and C closest in length wins.
    Without it the first match is taken, which tends to leave one primer
    short and the other long, and a long primer is likelier to prime
    somewhere it shouldn't.

    Returns (overlap_seq, start, end, tm_fwd, tm_rc), or raises
    RuntimeError if nothing qualifies.

    A window that starts and ends on G/C does so on the reverse strand
    too, and its Tm is the same there, so neither needs checking twice.

    """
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
    """
    Design primers B and C.

    mutated_seq is the whole sequence with the mutation in it.
    changed_positions holds the mutated bases, and anchors the two walks
    below. tm_range is the Wallace Tm window, min_overlap the shortest
    overlap allowed.

    Pass original_seq, the wild-type sequence in the same coordinates, to
    get the priming Tms measured from a real diff against wild type. That
    picks up a silent diagnostic mutation as well as the target one.
    Without it the overlap boundary is used instead, which is only an
    approximation.

    How it works:

    1. Walk left from the first changed base until the Tm is in range and
       we are on a G or C. That is primer B's start.
    2. Walk right from the last changed base the same way for primer C's
       end.
    3. Find an overlap covering the mutation, at least min_overlap long,
       G/C at both ends, Tm in range.
    4. Primer B is the reverse complement of b_start to overlap_end.
       Primer C is overlap_start to c_end, as-is.
    """
    mutated_seq = mutated_seq.upper()
    first_mut = min(changed_positions)
    last_mut  = max(changed_positions)

    # Both walks have to start beyond every changed base, including a
    # silent diagnostic mutation, which never appears in changed_positions.
    # Otherwise the clean stretch that actually primes can fall short: walk
    # from the target mutation and you might read 50C, while only 36C of it
    # lies past a silent change sitting a few bases further along.
    walk_first, walk_last = first_mut, last_mut
    if original_seq is not None:
        diffs = [
            i for i, (m, o) in enumerate(zip(mutated_seq, original_seq.upper()))
            if m != o
        ]
        if diffs:
            walk_first = min(walk_first, diffs[0])
            walk_last = max(walk_last, diffs[-1])

    # Step 1: primer B's start. The protocol says to begin right before
    # the first change, so the anchor is the base next to it, not the
    # mutated base.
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

    # Step 3: the overlap. It has to start on a G or C at or after
    # b_start, end on one, cover the mutation and have its Tm in range.
    # Only its end has to line up with primer B's; the start can move.
    kw = dict(search_from=b_start, must_cover=last_mut, min_len=min_overlap,
              tm_range=tm_range, c_end=c_end)
    mutation_in_overlap = True
    try:
        overlap_seq, ov_start, ov_end, tm_ov_fwd, tm_ov_rc = find_bc_overlap(
            mutated_seq, must_cover_from=first_mut, **kw
        )
    except RuntimeError:
        # Nothing satisfies G/C ends and the Tm range while also starting
        # before the mutation. Take a window that only ends past it rather
        # than giving up: still workable, and flagged so the caller warns.
        overlap_seq, ov_start, ov_end, tm_ov_fwd, tm_ov_rc = find_bc_overlap(
            mutated_seq, **kw
        )
        mutation_in_overlap = False

    # c_end was worked out before we knew where the overlap would start.
    # That is usually fine, but when the sequence near b_start can't
    # support a valid window the overlap start slides right, and it can
    # end up past c_end. Primer C would then have no unique bases at all
    # and could never prime. Walk c_end again from where the overlap
    # really ends instead of failing.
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

    # The priming Tm covers the clean stretch at each primer's own 3' end:
    # the b_start side for B, since it is reverse complemented, and the
    # c_end side for C. With original_seq we can find the mismatches by
    # diffing, which catches a silent diagnostic mutation too. Without it,
    # fall back to the overlap boundary.
    if original_seq is not None:
        original_seq = original_seq.upper()
        b_mismatches = [
            i for i in range(b_start, ov_end)
            if i < len(original_seq) and mutated_seq[i] != original_seq[i]
        ]
        # With no mismatch anywhere in B's span, which happens when every
        # change lands on C's side, the whole primer matches and the
        # priming region is its full length.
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
