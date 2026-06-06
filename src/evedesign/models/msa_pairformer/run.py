"""
MSA Pairformer inference entrypoint (self-contained folder / deliverable #1)

This script scores protein sequences using MSA Pairformer conditioned on an aligned MSA.
It supports two input formats:
  1) FASTA: sequences to score
  2) CSV (ProteinGym-like): sequences in a column (default: mutated_sequence)

Score definition:
  ΔlogP relative to WT:
    score(seq) = Σ_{mut positions i} [ logP(mut_i | MSA) - logP(wt_i | MSA) ]

So WT itself should score ~0.

Examples
--------
(A) FASTA:
  python run.py \
    --msa data/alignment.a3m \
    --wt "ACDE..." \
    --fasta variants.fasta \
    --out scores.csv \
    --device cpu

(B) CSV:
  python run.py \
    --msa data/alignment.a3m \
    --wt "ACDE..." \
    --csv DMS.csv \
    --sequence-col mutated_sequence \
    --out scores.csv \
    --device cpu

Notes
-----
- MSA must be aligned and compatible with WT length.
- If you want hhfilter subsampling, you must have hhfilter available, e.g.
    export PATH="$PATH:/path/to/hhsuite/bin"
  and then pass --diverse-select-method hhfilter
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def read_fasta(path: Path) -> pd.DataFrame:
    ids, seqs = [], []
    cur_id, cur = None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                ids.append(cur_id)
                seqs.append("".join(cur))
            cur_id = line[1:].strip() or f"seq{len(ids)}"
            cur = []
        else:
            cur.append(line)
    if cur_id is not None:
        ids.append(cur_id)
        seqs.append("".join(cur))
    if not seqs:
        raise ValueError(f"No sequences found in FASTA: {path}")
    return pd.DataFrame({"id": ids, "sequence": seqs})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msa", type=str, required=True, help="Aligned MSA file path (a3m/fas/fasta)")
    ap.add_argument("--wt", type=str, required=True, help="WT/query sequence (length L, no gaps)")

    ap.add_argument("--max-msa-depth", type=int, default=512)
    ap.add_argument("--diverse-select-method", type=str, default="greedy", choices=["greedy", "hhfilter"])
    ap.add_argument("--hhfilter-binary", type=str, default="hhfilter", help="hhfilter binary name/path (if using hhfilter)")

    ap.add_argument("--weights-dir", type=str, default=None, help="Optional directory to cache weights")
    ap.add_argument("--device", type=str, default="cpu", help="cpu|cuda|mps")

    ap.add_argument("--fasta", type=str, default=None, help="FASTA file with sequences to score")
    ap.add_argument("--csv", type=str, default=None, help="CSV file with sequences to score")
    ap.add_argument("--sequence-col", type=str, default="mutated_sequence", help="CSV column for sequences")

    ap.add_argument("--out", type=str, required=True, help="Output CSV path")
    ap.add_argument("--score-col", type=str, default="model_score")
    args = ap.parse_args()

    msa_path = Path(args.msa)
    if not msa_path.exists():
        raise FileNotFoundError(msa_path)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if (args.fasta is None) == (args.csv is None):
        raise ValueError("Provide exactly one of --fasta or --csv")

    if args.fasta is not None:
        df = read_fasta(Path(args.fasta))
        seqs = df["sequence"].tolist()
    else:
        df = pd.read_csv(args.csv)
        if args.sequence_col not in df.columns:
            raise ValueError(f"--sequence-col '{args.sequence_col}' not in columns: {list(df.columns)}")
        seqs = df[args.sequence_col].astype(str).tolist()

    wt = args.wt.strip()
    L = len(wt)
    if L == 0:
        raise ValueError("--wt is empty")

    import torch
    from MSA_Pairformer.model import MSAPairformer
    from MSA_Pairformer.dataset import MSA, prepare_msa_masks, aa2tok_d

    device = torch.device(args.device)

    # Load weights (downloads from HF if not cached)
    model = MSAPairformer.from_pretrained(weights_dir=args.weights_dir, device=device)
    model.eval()

    # Build MSA object
    hhfilter_kwargs = None
    if args.diverse_select_method == "hhfilter":
        hhfilter_kwargs = {"binary": args.hhfilter_binary}

    msa_obj = MSA(
        msa_file_path=str(msa_path),
        max_seqs=args.max_msa_depth,
        max_length=L,
        diverse_select_method=args.diverse_select_method,
        hhfilter_kwargs=hhfilter_kwargs,
    )

    msa_tok = msa_obj.diverse_tokenized_msa               # [N, L]
    msa_1hot = torch.nn.functional.one_hot(
        msa_tok, num_classes=len(aa2tok_d)
    ).unsqueeze(0).float().to(device)                     # [1, N, L, V]

    mask, msa_mask, full_mask, pairwise_mask = prepare_msa_masks(msa_tok.unsqueeze(0))
    mask = mask.to(device)
    msa_mask = msa_mask.to(device)
    full_mask = full_mask.to(device)
    pairwise_mask = pairwise_mask.to(device)

    if device.type != "cpu":
        msa_1hot = msa_1hot.to(torch.bfloat16)

    # Run model once to get query logits
    with torch.no_grad():
        out = model(
            msa=msa_1hot,
            mask=mask,
            msa_mask=msa_mask,
            full_mask=full_mask,
            pairwise_mask=pairwise_mask,
            complex_chain_break_indices=None,
            return_contacts=False,
            query_only=True,
        )
        logits = out["logits"][0].float()                 # [L, V]
        log_probs = torch.log_softmax(logits, dim=-1).cpu()

    # Score sequences
    scores = []
    for seq in tqdm(seqs, desc="Scoring"):
        if len(seq) != L:
            raise ValueError(f"Sequence length {len(seq)} != WT length {L}. This script requires fixed length.")
        s = 0.0
        for i, (a_wt, a_mut) in enumerate(zip(wt, seq)):
            if a_mut == a_wt:
                continue
            iw = aa2tok_d.get(a_wt, aa2tok_d["X"])
            im = aa2tok_d.get(a_mut, aa2tok_d["X"])
            s += (log_probs[i, im] - log_probs[i, iw]).item()
        scores.append(s)

    df[args.score_col] = np.asarray(scores, dtype=np.float32)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
