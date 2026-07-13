"""
MSA Pairformer wrapper for EVEdesign (MSA-based model)

What this wrapper does
----------------------
- Expects an aligned MSA on `system[0].sequences` (same convention as EVmutation2 wrapper)
- Runs MSA Pairformer ONCE during build() to cache per-position amino-acid log-probabilities
- Scores each input sequence (SystemInstance) as a *relative mutation score* vs WT:

    score(mut_seq) = sum_over_mutated_positions [ logP(mut_aa | MSA) - logP(wt_aa | MSA) ]

  (So WT itself should score ~0.0.)

Minimum usage (conceptual)
--------------------------
    from evedesign.models.msa_pairformer import MSAPairformer

    ok, msg = MSAPairformer.can_model(system)
    assert ok, msg

    model = MSAPairformer(device="cpu")          # or device="cuda"
    model.build(system)                          # caches WT log-probs from the MSA context
    scores = model.score([system.rep_to_instance()])

Notes / pitfalls
----------------
- The system must be single-protein: len(system)==1 and system[0].type=="protein"
- The MSA must be aligned: system[0].sequences.aligned == True
- Fixed-length only: mutant sequences must have same length as WT
- Model weights are downloaded via HuggingFace inside MSAPairformer.from_pretrained()
  If you are on a cluster, consider setting cache dirs:
      export HF_HOME=/path/to/big_disk/huggingface
      export TMPDIR=/path/to/big_disk/tmp
- hhfilter/hhsuite: the original repo uses hhfilter by default, but this wrapper defaults
  to diverse_select_method="greedy" to avoid requiring an external hhfilter binary.
- msa_file (optional): if provided, the raw A3M file is passed directly to MSA_Pairformer,
  bypassing EVEdesign's Sequences -> A3M conversion. This is recommended when the MSA
  contains sequences of variable length (e.g. fragments), as EVEdesign's alignment check
  requires all sequences to have the same number of match states.
"""

from __future__ import annotations

import os
from tempfile import NamedTemporaryFile
from typing import Self, Sequence, Literal

import numpy as np

from evedesign.model import BaseModel, Scorer
from evedesign.system import System, SystemInstance
from evedesign.utils import model_param_context
from evedesign.types import DeviceType, StatusCallback

try:
    import torch
    from huggingface_hub import login as hf_login
    from MSA_Pairformer.model import MSAPairformer as _MSAPairformer
    from MSA_Pairformer.dataset import MSA, prepare_msa_masks, aa2tok_d
    IMPORT_AVAILABLE = True
except ImportError:
    IMPORT_AVAILABLE = False


class MSAPairformer(BaseModel, Scorer):
    """
    EVEdesign wrapper for MSA Pairformer.

    Input requirements (mirrors EVmutation2 conventions):
      - single protein system: len(system) == 1
      - system[0].rep defined
      - system[0].sequences provided AND aligned (MSA)

    Output of score():
      - numpy array of floats, one score per sequence instance
      - score is ΔlogP relative to WT (sum of per-position log-odds)
    """
    available = IMPORT_AVAILABLE
    name: str = "MSA Pairformer"
    citations: list[str] = ["doi:10.1101/2025.08.02.668173"]

    # Core properties (similar "shape" to other fixed-length scorers)
    requires_target: bool = True
    requires_fixed_length: bool = True
    handles_deletions: bool = False
    handles_insertions: bool = False
    requires_gpu: bool = False
    supports_gpu: bool = True
    supports_gpu_parallel: bool = False
    supports_cpu_parallel: bool = False

    required_entity_attributes: list[str] | None = ["sequences"]
    optional_entity_attributes: list[str] | None = None

    def __init__(
        self,
        weights_dir: str | os.PathLike | None = None,
        hf_token: str | None = None,
        msa_file: str | os.PathLike | None = None,
        max_msa_depth: int = 512,
        diverse_select_method: Literal["greedy", "hhfilter"] = "greedy",
        keep_model_after_build: bool = False,
        device: DeviceType = "cpu",
    ):
        """
        Parameters
        ----------
        weights_dir
            Optional directory to store/load downloaded weights (avoids re-downloading).
        hf_token
            Optional HuggingFace token for login (only needed for private / rate-limited setups).
        msa_file
            Optional path to a raw A3M/FASTA MSA file. If provided, this file is passed
            directly to MSA_Pairformer instead of converting system[0].sequences to A3M.
            Recommended when the MSA contains variable-length fragments, as MSA_Pairformer
            handles these natively while EVEdesign's Sequences class requires uniform
            match-state counts.
        max_msa_depth
            Number of sequences to keep after subsampling/diversification.
        diverse_select_method
            "greedy" (no external tools) or "hhfilter" (requires hhfilter binary available).
        keep_model_after_build
            If True, keep model weights in memory after build; if False, allow unloading.
        device
            "cpu" | "cuda" | "mps"
        """
        if not self.available:
            raise ImportError("MSA Pairformer dependencies could not be imported. Is msa-pairformer installed?")

        self.weights_dir = weights_dir
        self.hf_token = hf_token
        self.msa_file = msa_file
        self.max_msa_depth = max_msa_depth
        self.diverse_select_method = diverse_select_method
        self.keep_model_after_build = keep_model_after_build
        self.device = device

        self._system: System | None = None

        # Lazy-loaded model (download weights on demand)
        self.model: _MSAPairformer | None = None

        # Cached after build(): WT sequence + per-position log-probs (kept on CPU for serialization friendliness)
        self._wt: str | None = None
        self._log_probs: torch.Tensor | None = None  # shape [L, V] on CPU

    @property
    def ready(self):
        return self._system is not None and self._log_probs is not None

    @property
    def system(self) -> System | None:
        return self._system

    @classmethod
    def can_model(cls, system: System, data: None = None) -> tuple[bool, str]:
        # This wrapper does not accept a separate `data` object (consistent with EVmutation2/LigandMPNN pattern)
        if data is not None:
            return False, "Model does not support data parameter (must be None)"

        # This wrapper currently only supports single-protein systems
        if len(system) != 1 or system[0].type != "protein":
            return False, "Can only handle single-component protein system"

        target = system[0]
        if not target.defined_sequence():
            return False, "Entity must have defined rep sequence"

        # Must have an aligned MSA
        if target.sequences is None or len(target.sequences.seqs) == 0:
            return False, "Must provide sequences (MSA) for inference"
        if not target.sequences.aligned:
            return False, "Provided sequences must be aligned"

        return True, ""

    def _load_model(self):
        """Load pretrained model weights (download if not cached)."""
        if self.model is not None:
            return

        if self.hf_token is not None:
            hf_login(token=self.hf_token)

        self.model = _MSAPairformer.from_pretrained(
            weights_dir=self.weights_dir,
            device=torch.device(self.device),
        )
        self.model.eval()

    def _delete_model(self):
        """Unload model weights and free device cache (if applicable)."""
        self.model = None
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()

    def build(
        self,
        system: System,
        data: None = None,
        status_callback: StatusCallback | None = None,
    ) -> Self:
        """
        Bind this scorer to a specific system and precompute/cache log-probs.

        After build(), score() is fast because it only computes ΔlogP from cached log_probs.

        MSA source priority:
          1. msa_file (if provided) — raw A3M passed directly to MSA_Pairformer.
             Recommended for MSAs with variable-length fragments.
          2. system[0].sequences — converted to A3M text via to_a3m() and written
             to a temporary file.
        """
        self.can_model_or_raise(system, data)
        self._system = system
        target = system[0]

        # WT representative sequence (string)
        self._wt = "".join(target.rep)

        # Helper: build MSA object from a file path
        def _build_msa_obj(msa_path: str) -> MSA:
            return MSA(
                msa_file_path=msa_path,
                max_seqs=self.max_msa_depth,
                max_length=len(self._wt),
                diverse_select_method=self.diverse_select_method,
            )

        tmpdir = os.environ.get("TMPDIR", None)

        if self.msa_file is not None:
            # Use raw MSA file directly — MSA_Pairformer handles variable-length seqs natively.
            # This avoids alignment corruption that can occur when EVEdesign's Sequences class
            # pads or filters sequences to enforce uniform match-state counts.
            msa_obj = _build_msa_obj(str(self.msa_file))
        else:
            # Convert EVEdesign MSA -> A3M text (same approach as EVmutation2 wrapper)
            msa_a3m = target.sequences.to_a3m()
            a3m_lines = "".join(f">{s.id_}\n{s.seq}\n" for s in msa_a3m.seqs)

            # MSA_Pairformer expects a file path -> write A3M to a temporary file
            with NamedTemporaryFile(mode="w", suffix=".a3m", delete=True, dir=tmpdir) as f:
                f.write(a3m_lines)
                f.flush()
                msa_obj = _build_msa_obj(f.name)

        # Tokenize MSA and make one-hot (shape: [1, N, L, V])
        msa_tok = msa_obj.diverse_tokenized_msa  # [N, L]
        msa_1hot = torch.nn.functional.one_hot(
            msa_tok, num_classes=len(aa2tok_d)
        ).unsqueeze(0).float()

        # Prepare masks expected by Pairformer
        mask, msa_mask, full_mask, pairwise_mask = prepare_msa_masks(msa_tok.unsqueeze(0))
        mask = mask.to(self.device)
        msa_mask = msa_mask.to(self.device)
        full_mask = full_mask.to(self.device)
        pairwise_mask = pairwise_mask.to(self.device)

        msa_1hot = msa_1hot.to(self.device)
        if self.device != "cpu":
            msa_1hot = msa_1hot.to(torch.bfloat16)

        # Load model weights only inside this context (consistent with other wrappers)
        with model_param_context(self._load_model, self._delete_model, self.keep_model_after_build):
            assert self.model is not None
            with torch.no_grad():
                out = self.model(
                    msa=msa_1hot,
                    mask=mask,
                    msa_mask=msa_mask,
                    full_mask=full_mask,
                    pairwise_mask=pairwise_mask,
                    complex_chain_break_indices=None,  # single-chain default
                    return_contacts=False,
                    query_only=True,
                )

                # Cache per-position log-probs on CPU for later scoring
                # out["logits"][0] shape is [1, L, V] when query_only=True -> squeeze to [L, V]
                logits = out["logits"][0].float().squeeze(0)  # [L, V]
                self._log_probs = torch.log_softmax(logits, dim=-1).cpu()

        return self

    def score(
        self,
        instances: Sequence[SystemInstance],
        status_callback: StatusCallback | None = None,
    ) -> np.ndarray:
        """
        Score sequences as ΔlogP relative to WT using cached log-probabilities.
        """
        self.ready_or_raise()
        self._validate_instances(instances)

        wt = self._wt
        log_probs = self._log_probs
        assert wt is not None and log_probs is not None

        n = len(instances)
        scores: list[float] = []

        for i, inst in enumerate(instances):
            if status_callback:
                status_callback("running", (i + 1) / n * 100, f"Scoring {i+1}/{n}")

            seq = "".join(inst[0].rep)

            # Fixed-length constraint
            if len(seq) != len(wt):
                raise ValueError("MSA Pairformer wrapper currently requires fixed-length sequences.")

            # Sum log-odds over mutated positions only (WT positions contribute 0)
            s = 0.0
            for pos, (a_wt, a_mut) in enumerate(zip(wt, seq)):
                if a_mut == a_wt:
                    continue
                iw = aa2tok_d.get(a_wt, aa2tok_d["X"])
                im = aa2tok_d.get(a_mut, aa2tok_d["X"])
                s += (log_probs[pos, im] - log_probs[pos, iw]).item()

            scores.append(s)

        return np.asarray(scores, dtype=float)