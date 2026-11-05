"""
Part 3: restriction sites, and the search for silent mutations that
create or destroy one.

Cut positions are 1-based throughout, following Biopython.
"""

import re

from Bio.Restriction import RestrictionBatch, Analysis, CommOnly
from Bio.Seq import Seq


# Only enzymes you can actually order from NEB, with 6-8 bp sites.
# Biopython's supplier_list() comes straight from REBASE, so this is real
# catalog data rather than a list we have to maintain by hand.
def _specified_bases(site: str) -> int:
    """
    How many bases of a site are actually fixed. BstXI's CCANNNNNNTGG is
    12 characters long but specifies only 6, and 6 is what decides how
    often it cuts.
    """
    return sum(1 for c in site.upper() if c != "N")


def _make_batch() -> RestrictionBatch:
    rb = RestrictionBatch(CommOnly)
    # Count specified bases, not the raw length of the site string.
    # Measuring raw length throws out BstXI, SfiI, DraIII, BglI, AlwNI,
    # XmnI and 15 others whose sites carry an N spacer, all of them common
    # on the bench and often the cheapest diagnostic available.
    return RestrictionBatch(
        [e for e in rb
         if (6 <= len(e.site) <= 8 or 6 <= _specified_bases(e.site) <= 8)
         and "New England Biolabs" in e.supplier_list()]
    )


_BATCH = _make_batch()


def _compute_max_flank(batch) -> int:
    """
    Furthest any enzyme in the batch cuts from the start of its own site.
    MmeI and NmeAIII cut tens of bases away, so a local scan has to pad by
    at least this much on each side or it will miss their sites near the
    edges of the window.
    """
    max_flank = 0
    for e in batch:
        offset = max(abs(e.fst5), abs(e.fst3))
        max_flank = max(max_flank, len(e.site) + offset)
    return max_flank


_MAX_ENZYME_FLANK = _compute_max_flank(_BATCH)


def scan_sites(seq: str) -> dict[str, list[int]]:
    """
    Cut positions for every enzyme in the batch, 1-based. Enzymes that
    don't cut are left out.
    """
    analysis = Analysis(_BATCH, Seq(seq), linear=True)
    raw = analysis.full()
    return {str(enz): positions for enz, positions in raw.items() if positions}


_ENZYME_BY_NAME = {str(e): e for e in _BATCH}


def count_sites(seq: str, enzyme_name: str) -> list[int]:
    """
    Cut positions for one named enzyme, 1-based. Use this instead of
    scan_sites when you only care about a single enzyme: scan_sites runs
    the whole batch every call, which is slow when you are checking one
    candidate after another.
    """
    enz = _ENZYME_BY_NAME.get(enzyme_name)
    if enz is None:
        return []
    analysis = Analysis(RestrictionBatch([enz]), Seq(seq), linear=True)
    raw = analysis.full()
    return raw.get(enz, [])


def predict_gel_bands(
    seq: str, enzyme_name: str, circular: bool = True,
) -> list[int]:
    """
    Fragment sizes you would see on a gel after cutting seq with one
    enzyme. Plasmids are circular, so that is the default: a site spanning
    the origin of the FASTA still counts, and the fragment wrapping around
    it comes out the right size.

    No cuts gives one band of the full length. One cut on a circle also
    gives one band of the full length, since it only linearises the
    plasmid. Two or more cuts give one band per gap between cuts. A
    genuinely linear construct gives N+1 fragments from N cuts.

    Bands come back largest first, the way they run. Empty list if the
    enzyme name is unknown.
    """
    enz = _ENZYME_BY_NAME.get(enzyme_name)
    if enz is None:
        return []
    analysis = Analysis(RestrictionBatch([enz]), Seq(seq), linear=not circular)
    raw = analysis.full()
    cuts = sorted(raw.get(enz, []))
    n = len(seq)

    if not cuts:
        return [n]
    if circular and len(cuts) == 1:
        return [n]

    bands = [b - a for a, b in zip(cuts, cuts[1:])]
    if circular:
        bands.append(n - cuts[-1] + cuts[0])
    else:
        bands.insert(0, cuts[0])
        bands.append(n - cuts[-1])
    return sorted(bands, reverse=True)


def gained_lost_sites(
    seq_before: str,
    seq_after: str,
) -> dict[str, dict[str, list[int]]]:
    """
    Compare restriction maps of two sequences.
    Returns {'gained': {name: [pos, ...]}, 'lost': {name: [pos, ...]}}
    """
    before = scan_sites(seq_before)
    after = scan_sites(seq_after)

    all_enzymes = set(before) | set(after)
    gained: dict[str, list[int]] = {}
    lost: dict[str, list[int]] = {}

    for name in all_enzymes:
        b_sites = set(before.get(name, []))
        a_sites = set(after.get(name, []))
        new = sorted(a_sites - b_sites)
        gone = sorted(b_sites - a_sites)
        if new:
            gained[name] = new
        if gone:
            lost[name] = gone

    return {"gained": gained, "lost": lost}


# Silent mutation search

from Bio.Data import CodonTable as _CT
from itertools import product as _product

_FWD = _CT.standard_dna_table.forward_table   # codon -> aa
_STOP = set(_CT.standard_dna_table.stop_codons)


def _synonymous_codons(codon: str) -> list[str]:
    """All codons (including original) that encode the same amino acid."""
    codon = codon.upper()
    if codon in _STOP:
        return [codon]
    aa = _FWD.get(codon)
    if aa is None:
        return [codon]
    return [c for c, a in _FWD.items() if a == aa]


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def find_silent_restriction_sites(
    seq: str,
    orf_start: int,
    window_start: int,
    window_end: int,
) -> list[dict]:
    """
    Find single-codon silent mutations inside [window_start, window_end)
    that create or destroy a restriction site. Window positions are
    absolute 0-based indices into seq.

    Each hit gives: position (start of the codon), aa_index (1-based),
    original_codon, new_codon, changes, effect ('gained' or 'lost'),
    enzyme, and site_positions.

    Sorted fewest changes first, then by enzyme name.
    """
    seq = seq.upper()
    results = []

    # Swapping a codon can only affect a site overlapping those 3 bases,
    # so scan a small window around it rather than re-analysing the whole
    # sequence for every candidate. The padding has to reach as far as the
    # furthest-cutting enzyme in the batch, or we miss its sites.
    PAD = _MAX_ENZYME_FLANK

    # Codons overlapping the window, as 0-based amino acid indices.
    first_aa_0 = max(0, (window_start - orf_start) // 3)
    last_aa_0 = (window_end - orf_start - 1) // 3

    for aa_0 in range(first_aa_0, last_aa_0 + 1):
        codon_abs = orf_start + aa_0 * 3
        if codon_abs + 3 > len(seq):
            break
        original_codon = seq[codon_abs: codon_abs + 3]
        synonyms = _synonymous_codons(original_codon)

        local_start = max(0, codon_abs - PAD)
        local_end   = min(len(seq), codon_abs + 3 + PAD)
        local_offset_in_codon = codon_abs - local_start
        local_before = seq[local_start:local_end]
        baseline_local = scan_sites(local_before)

        for alt_codon in synonyms:
            if alt_codon == original_codon:
                continue
            local_after = (
                local_before[:local_offset_in_codon]
                + alt_codon
                + local_before[local_offset_in_codon + 3:]
            )
            after_local = scan_sites(local_after)

            all_enzymes = set(baseline_local) | set(after_local)
            for enz_name in all_enzymes:
                b_sites = set(baseline_local.get(enz_name, []))
                a_sites = set(after_local.get(enz_name, []))
                gained_pos = sorted(p + local_start for p in (a_sites - b_sites))
                lost_pos   = sorted(p + local_start for p in (b_sites - a_sites))
                if gained_pos:
                    results.append({
                        "position": codon_abs,
                        "aa_index": aa_0 + 1,
                        "original_codon": original_codon,
                        "new_codon": alt_codon,
                        "changes": _hamming(original_codon, alt_codon),
                        "effect": "gained",
                        "enzyme": enz_name,
                        "site_positions": gained_pos,
                    })
                if lost_pos:
                    results.append({
                        "position": codon_abs,
                        "aa_index": aa_0 + 1,
                        "original_codon": original_codon,
                        "new_codon": alt_codon,
                        "changes": _hamming(original_codon, alt_codon),
                        "effect": "lost",
                        "enzyme": enz_name,
                        "site_positions": lost_pos,
                    })

    results.sort(key=lambda r: (r["changes"], r["enzyme"]))
    return results


_METHYL_MOTIFS = {
    "Dam (GATC)": re.compile(r"(?=GATC)"),
    "Dcm (CCWGG)": re.compile(r"(?=CC[AT]GG)"),
}
_METHYL_MOTIF_LEN = {"Dam (GATC)": 4, "Dcm (CCWGG)": 5}


def methylation_overlaps(seq: str, enzyme_name: str, near_start: int, near_end: int) -> list[str]:
    """
    Which E. coli methylation motifs, Dam GATC or Dcm CCWGG, overlap this
    enzyme's sites between near_start and near_end.

    This says only that the motifs overlap. Whether that actually blocks
    cutting depends on the enzyme, which NEB's methylation sensitivity
    table will tell you. An empty list means methylation cannot interfere
    here at all.
    """
    enz = _ENZYME_BY_NAME.get(enzyme_name)
    if enz is None:
        return []
    seq = seq.upper()
    sites = [
        (m.start(), m.start() + enz.size)
        for m in enz.compsite.finditer(seq)
        if m.start() < near_end and m.start() + enz.size > near_start
    ]
    hits = []
    for label, motif in _METHYL_MOTIFS.items():
        mlen = _METHYL_MOTIF_LEN[label]
        lo = max(0, min((s for s, _ in sites), default=0) - mlen)
        hi = max((e for _, e in sites), default=0) + mlen
        for m in motif.finditer(seq, lo, hi):
            if any(m.start() < e and m.start() + mlen > s for s, e in sites):
                hits.append(label)
                break
    return hits


# A diagnostic enzyme does not have to cut nowhere else. One that already
# cuts is fine as long as the bands visibly change, say a 2482 bp band
# splitting into 1861 and 621 beside unchanged 4941 and 482 bands.
# Demanding a unique site instead costs extra silent mutations and longer
# primers. These thresholds decide when a change is actually readable.
_MIN_VISIBLE_BAND = 150     # bp; smaller fragments run off / are too faint
_MIN_BAND_SEPARATION = 0.10  # two bands within 10% co-migrate as one
_MAX_READABLE_BANDS = 12     # beyond this a digest is a smear


def _comigrates(band: int, lane: list[int]) -> bool:
    """True if another band in the same lane runs too close to this one."""
    near = sum(1 for other in lane
               if abs(other - band) <= _MIN_BAND_SEPARATION * max(other, band))
    return near > 1   # itself, plus at least one other


def gel_pattern_change(
    wt_seq: str,
    mut_seq: str,
    enzyme_name: str,
    circular: bool = True,
) -> dict:
    """
    Digest wild type and mutant with one enzyme and say whether you could
    actually tell them apart on a gel.

    Gives back wt_bands and mut_bands, the lost_bands and gained_bands
    between them, readable, and a reason when it isn't.

    To count as readable, every band that appears or disappears has to be
    big enough to see, has to run clear of the other bands in its own
    lane, and the digest must not have so many fragments that it smears.
    """
    from collections import Counter

    wt = predict_gel_bands(wt_seq, enzyme_name, circular)
    mut = predict_gel_bands(mut_seq, enzyme_name, circular)
    info = {"wt_bands": wt, "mut_bands": mut, "lost_bands": [],
            "gained_bands": [], "readable": False, "reason": ""}
    if not wt or not mut:
        info["reason"] = "enzyme not recognized"
        return info

    cw, cm = Counter(wt), Counter(mut)
    lost = sorted((cw - cm).elements(), reverse=True)
    gained = sorted((cm - cw).elements(), reverse=True)
    info["lost_bands"], info["gained_bands"] = lost, gained

    if not lost and not gained:
        info["reason"] = "digest pattern is identical — nothing to see"
        return info
    if max(len(wt), len(mut)) > _MAX_READABLE_BANDS:
        info["reason"] = f"too many fragments ({max(len(wt), len(mut))}) to read"
        return info
    small = [b for b in lost + gained if b < _MIN_VISIBLE_BAND]
    if small:
        info["reason"] = f"changed fragment {min(small)} bp is too small to see"
        return info
    for band in gained:
        if _comigrates(band, mut):
            info["reason"] = f"new {band} bp band co-migrates with another band"
            return info
    for band in lost:
        if _comigrates(band, wt):
            info["reason"] = f"the {band} bp band that disappears co-migrates with another"
            return info

    info["readable"] = True
    return info
