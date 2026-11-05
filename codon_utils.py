"""
Part 1: swapping a codon.

Amino acid positions are 1-based, the way they are numbered on a protein.
orf_start is a 0-based index into the DNA.
"""

from Bio.Data import CodonTable
from Bio.Seq import Seq


_CODON_TABLE = CodonTable.standard_dna_table


def _codons_for_aa(aa: str) -> list[str]:
    """Return all DNA codons that encode the given single-letter amino acid."""
    if aa.upper() == '*':
        return list(_CODON_TABLE.stop_codons)
    return [codon for codon, residue in _CODON_TABLE.forward_table.items()
            if residue == aa.upper()]


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def _changed_positions(original: str, mutated: str) -> list[int]:
    """0-based positions within the codon that differ."""
    return [i for i, (a, b) in enumerate(zip(original, mutated)) if a != b]


def ranked_codon_options(original_codon: str, new_aa: str) -> list[str]:
    """
    Every codon for new_aa except the one already there, fewest changes
    first (alphabetical to break ties). find_codon_and_mutate takes the
    first one.

    Public because of protocol step 1a, "change the nucleotide again": if
    the minimal codon gives no usable diagnostic site, try the other codons
    for the same amino acid before reaching for a silent mutation nearby.
    """
    candidates = _codons_for_aa(new_aa)
    candidates = [c for c in candidates if c != original_codon.upper()]
    return sorted(candidates, key=lambda c: (_hamming(original_codon, c), c))


def apply_codon(
    dna_seq: str,
    orf_start: int,
    aa_position: int,
    specific_codon: str,
) -> tuple[str, list[int], str, str]:
    """
    find_codon_and_mutate with the codon chosen by the caller rather than
    picked automatically, for trying the other codons of an amino acid.
    """
    dna_seq = dna_seq.upper()
    codon_start = orf_start + (aa_position - 1) * 3
    original_codon = dna_seq[codon_start: codon_start + 3]
    specific_codon = specific_codon.upper()

    changes = _changed_positions(original_codon, specific_codon)
    abs_positions = [codon_start + i for i in changes]
    mutated_seq = dna_seq[:codon_start] + specific_codon + dna_seq[codon_start + 3:]
    return mutated_seq, abs_positions, original_codon, specific_codon


def find_codon_and_mutate(
    dna_seq: str,
    orf_start: int,
    aa_position: int,
    new_aa: str,
) -> tuple[str, list[int], str, str]:
    """
    Replace the codon at aa_position with one for new_aa, choosing the
    codon that changes the fewest bases.

    Returns (mutated_seq, changed_positions, original_codon, new_codon),
    where changed_positions are absolute 0-based indices into dna_seq.
    """
    dna_seq = dna_seq.upper()
    codon_start = orf_start + (aa_position - 1) * 3
    original_codon = dna_seq[codon_start: codon_start + 3]

    if len(original_codon) != 3:
        raise ValueError(
            f"Codon at aa position {aa_position} extends beyond the supplied sequence."
        )

    # Check the codon really encodes what the caller expects.
    original_aa = str(Seq(original_codon).translate())
    if original_aa == new_aa.upper():
        raise ValueError(
            f"Original codon {original_codon} already encodes {new_aa}."
        )

    candidates = _codons_for_aa(new_aa)
    if not candidates:
        raise ValueError(f"No codons found for amino acid '{new_aa}'.")

    best_codon = min(candidates, key=lambda c: (_hamming(original_codon, c), c))
    changes = _changed_positions(original_codon, best_codon)
    abs_positions = [codon_start + i for i in changes]

    mutated_seq = dna_seq[:codon_start] + best_codon + dna_seq[codon_start + 3:]

    return mutated_seq, abs_positions, original_codon, best_codon
