"""
ESM-IF1 inference entrypoint (ProteinGym deliverable #1)

This script scores protein sequences conditioned on a fixed backbone structure
(using ESM-IF1 inverse folding). It supports two common input formats:

1) FASTA input (one or more sequences)
2) ProteinGym-style CSV input (default column: mutated_sequence)

Output is always a CSV with an added score column (default: model_score).
Higher score = higher average log-likelihood under ESM-IF1 given the backbone.

Requirements
------------
- Python >= 3.12
- torch, fair-esm, biotite, numpy, pandas, tqdm
- A PDB file containing the target chain backbone

IMPORTANT NOTES / PITFALLS
--------------------------
- Sequence length MUST match the structure chain length, otherwise the script errors.
- On HPC systems, large installs/downloads may fail if /tmp is small.
  If you see "No space left on device", set TMPDIR to a large filesystem, e.g.
      export TMPDIR=/n/groups/marks/users/<you>/tmp

How to run
----------
(A) Score sequences from FASTA:
    python run.py \
      --pdb /path/to/structure.pdb \
      --chain A \
      --fasta /path/to/variants.fasta \
      --out /path/to/scores.csv \
      --device cpu

(B) Score sequences from ProteinGym CSV:
    python run.py \
      --pdb /path/to/structure.pdb \
      --chain A \
      --csv /path/to/DMS.csv \
      --sequence-col mutated_sequence \
      --out /path/to/scores.csv \
      --device cpu

Common options
--------------
--device: cpu | cuda | mps
--temperature: default 1.0 (kept for parity with ESM utilities; scoring is still valid)

Example output columns
----------------------
If FASTA:
    id, sequence, model_score

If CSV:
    (original CSV columns...) + model_score
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def read_fasta(path: Path) -> pd.DataFrame:
    """Minimal FASTA parser returning a DataFrame with columns: id, sequence."""
    ids: list[str] = []
    seqs: list[str] = []
    cur_id: str | None = None
    cur_seq: list[str] = []

    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                ids.append(cur_id)
                seqs.append("".join(cur_seq))
            cur_id = line[1:].strip() or f"seq{len(ids)}"
            cur_seq = []
        else:
            cur_seq.append(line)

    if cur_id is not None:
        ids.append(cur_id)
        seqs.append("".join(cur_seq))

    if len(seqs) == 0:
        raise ValueError(f"No sequences found in FASTA: {path}")

    return pd.DataFrame({"id": ids, "sequence": seqs})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", type=str, required=True, help="Path to input PDB file")
    ap.add_argument("--chain", type=str, default="A", help="Chain ID in PDB (default: A)")
    ap.add_argument("--device", type=str, default="cpu", help="cpu|cuda|mps")
    ap.add_argument("--temperature", type=float, default=1.0)

    # input options
    ap.add_argument("--fasta", type=str, default=None, help="FASTA file containing sequences to score")
    ap.add_argument("--csv", type=str, default=None, help="ProteinGym-like CSV containing sequences to score")
    ap.add_argument(
        "--sequence-col",
        type=str,
        default="mutated_sequence",
        help="Column name in --csv to read sequences from (default: mutated_sequence)",
    )

    ap.add_argument("--out", type=str, required=True, help="Output CSV path")
    ap.add_argument("--score-col", type=str, default="model_score", help="Output score column name")
    args = ap.parse_args()

    pdb_path = Path(args.pdb)
    if not pdb_path.exists():
        raise FileNotFoundError(pdb_path)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Exactly one of --fasta/--csv
    if (args.fasta is None) == (args.csv is None):
        raise ValueError("Provide exactly one of --fasta or --csv")

    # Load input sequences
    if args.fasta is not None:
        df = read_fasta(Path(args.fasta))
        seqs = df["sequence"].tolist()
    else:
        df = pd.read_csv(args.csv)
        if args.sequence_col not in df.columns:
            raise ValueError(
                f"--sequence-col '{args.sequence_col}' not found in CSV columns: {list(df.columns)}"
            )
        seqs = df[args.sequence_col].astype(str).tolist()

    # Load model + coords
    import torch
    import esm
    import esm.inverse_folding.util as if_util

    # coords/native_seq are derived from the backbone structure
    coords, native_seq = if_util.load_coords(str(pdb_path), chain=args.chain)

    # Load pretrained ESM-IF1 model weights
    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model = model.eval().to(args.device)

    scores: list[float] = []
    with torch.no_grad():
        for seq in tqdm(seqs, desc="Scoring"):
            if len(seq) != len(native_seq):
                raise ValueError(
                    f"Sequence length {len(seq)} does not match structure length {len(native_seq)} "
                    f"(chain {args.chain} in {pdb_path})."
                )

            ll, _ = if_util.score_sequence(
                model=model,
                alphabet=alphabet,
                coords=coords,
                seq=seq,
                temperature=args.temperature,
            )
            scores.append(float(ll))

    df[args.score_col] = np.asarray(scores, dtype=np.float32)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
