"""
evedesign wrapper for ESM-IF1 (inverse folding; structure-conditioned scoring)
"""
import os
from typing import Sequence, Self, Literal

import numpy as np
from loguru import logger

from evedesign.model import (
    BaseModel, Scorer, Generator, MutationScorer, ConditionalMutationScorer
)
from evedesign.system import System, SystemInstance
from evedesign.structure import Structure
from evedesign.utils import ensure_sequence, model_param_context
from evedesign.types import DeviceType, StatusCallback, BatchSize, EntityPosList

try:
    import torch
    import esm
    import esm.inverse_folding.util as if_util
    IMPORT_AVAILABLE = True
except ImportError:
    IMPORT_AVAILABLE = False


class ESMIF1(BaseModel, Scorer, Generator, MutationScorer, ConditionalMutationScorer):
    """
    ESM-IF1 wrapper.

    Notes:
    - Uses entity.structures (like MPNN).
    - Currently single protein entity; selects one structure key + one chain (chain_index).
    - build() caches backbone coords; score() scores sequences conditioned on those coords.
    """
    available = IMPORT_AVAILABLE
    name: str = "ESM-IF1"
    citations: list[str] = ["doi:10.1101/2022.04.10.487779"]

    # core properties (match MPNN-style interface; not identical capabilities)
    requires_target: bool = True
    requires_fixed_length: bool = True
    handles_deletions: bool = False
    handles_insertions: bool = False
    requires_gpu: bool = False
    supports_gpu: bool = True
    supports_gpu_parallel: bool = False
    supports_cpu_parallel: bool = False

    required_entity_attributes: list[str] | None = ["structures"]
    optional_entity_attributes: list[str] | None = None

    def __init__(
        self,
        model_name: Literal["esm_if1_gvp4_t16_142M_UR50"] = "esm_if1_gvp4_t16_142M_UR50",
        structure_key: str | None = None,
        chain_index: int = 0,
        batch_size: BatchSize = 1,
        max_seq_len: int = 1022,
        temperature: float = 1.0,
        keep_model_after_build: bool = False,
        device: DeviceType = "cpu",
    ):
        if not self.available:
            raise ImportError(
                "ESM-IF1 dependencies could not be imported. Are torch + fair-esm installed?"
            )

        self.model_name = model_name
        self.structure_key = structure_key
        self.chain_index = chain_index

        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.temperature = temperature
        self.keep_model_after_build = keep_model_after_build
        self.device = device

        # lazy-loaded model
        self.model = None
        self.alphabet = None

        # state set during build()
        self._system = None
        self._coords = None
        self._native_seq = None

    @property
    def ready(self):
        return self._system is not None and self._coords is not None

    @property
    def system(self) -> System | None:
        return self._system

    @classmethod
    def can_model(cls, system: System, data: None = None) -> tuple[bool, str]:
        if data is not None:
            return False, "Model does not support data parameter (must be None)"

        if len(system) != 1 or system[0].type != "protein":
            return False, "Can only handle single-component protein system"

        target = system[0]
        if not target.defined_sequence():
            return False, "Entity must have defined rep sequence"
        if not target.structures or len(target.structures) == 0:
            return False, "Entity must have 3D structures"

        # length sanity (final check happens after extracting coords)
        if target.rep is not None and len(target.rep) > 1022:
            return False, "Sequence too long for ESM-IF1 (~1022 aa max)"

        return True, ""

    def _load_model(self):
        """Lazy-load pretrained ESM-IF1 weights."""
        if self.model is not None:
            return

        self.model, self.alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
        self.model.eval()
        self.model = self.model.to(self.device)

    def _release_cache(self):
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()

    def _delete_model(self):
        self.model = None
        self.alphabet = None
        self._release_cache()

    def _pick_chain(self, system: System) -> Structure:
        """Select one Structure chain from entity.structures similar to MPNN logic."""
        target = system[0]
        assert target.structures is not None and len(target.structures) > 0

        if self.structure_key is None:
            structure_key = list(target.structures.keys())[0]
            if len(target.structures) > 1:
                logger.warning(
                    f"More than one structure key on entity 0, defaulting to first: {structure_key}"
                )
        else:
            structure_key = self.structure_key
            if structure_key not in target.structures:
                raise ValueError(
                    f"structure_key='{structure_key}' not found. Available: {list(target.structures.keys())}"
                )

        chains = ensure_sequence(target.structures[structure_key])
        if self.chain_index < 0 or self.chain_index >= len(chains):
            raise ValueError(f"chain_index={self.chain_index} out of range (num_chains={len(chains)})")

        chain_struct = chains[self.chain_index]
        # Your conventions say each model must contain exactly one chain; enforce it:
        if len(chain_struct.chains()) != 1:
            raise ValueError("ESM-IF1 wrapper expects single-chain Structure objects")

        return chain_struct

    def build(
        self,
        system: System,
        data: None = None,
        status_callback: StatusCallback | None = None,
    ) -> Self:
        self.can_model_or_raise(system, data)
        self._system = system

        chain_struct = self._pick_chain(system)

        # IMPORTANT: do NOT write temp PDB; extract directly from Structure atom_array
        coords, native_seq = if_util.extract_coords_from_structure(chain_struct.atom_array)
        self._coords = coords
        self._native_seq = native_seq

        # Ensure structure length matches target rep (MPNN also assumes mapping correctness)
        target_len = len(system[0].rep)
        if len(native_seq) != target_len:
            raise ValueError(
                f"Structure-derived length {len(native_seq)} != target rep length {target_len}. "
                f"Try different structure_key/chain_index or ensure numbering/coverage matches entity.rep."
            )

        return self

    def positions(self, instance: SystemInstance | None = None) -> list[tuple[int, int]]:
        """Enumerate positions (entity_idx, pos) like other wrappers."""
        self.ready_or_raise()
        ent = self.system[0]
        return [(0, pos) for pos in range(ent.first_index, ent.first_index + len(ent.rep))]

    def generate(
        self,
        num_designs: int,
        entities: Sequence[int] | None = None,
        fixed_pos: EntityPosList | None = None,
        temperature: float = 1.0,
        status_callback: StatusCallback | None = None,
    ) -> list[SystemInstance]:
        self.ready_or_raise()

        # ESM-IF1 wrapper: only supports designing entity 0 for now
        if entities is not None and set(ensure_sequence(entities)) != {0}:
            raise ValueError("ESM-IF1 currently supports entities=None or [0] only")

        # fixed_pos can be implemented later; be explicit for now
        if fixed_pos not in (None, {}):
            raise NotImplementedError("ESM-IF1 wrapper does not support fixed_pos yet")

        out: list[SystemInstance] = []
        with model_param_context(self._load_model, self._delete_model, self.keep_model_after_build):
            with torch.no_grad():
                for i in range(num_designs):
                    if status_callback:
                        status_callback("running", (i + 1) / num_designs * 100, f"Generating {i+1}/{num_designs}")

                    seq = self.model.sample(self._coords, temperature=temperature)  # returns string
                    inst = self.system.rep_to_instance()
                    inst[0].rep[:] = np.array(list(seq), dtype="U1")
                    out.append(inst)

        # optional: attach normalized score like MPNN
        scores = self.score(out)
        wt_score = self.score([self.system.rep_to_instance()])[0]
        for inst, s in zip(out, scores):
            inst.score = s - wt_score

        return out

    def score(
        self,
        instances: Sequence[SystemInstance],
        status_callback: StatusCallback | None = None,
    ) -> np.ndarray:
        self.ready_or_raise()
        self._validate_instances(instances)

        scores = []
        with model_param_context(self._load_model, self._delete_model, self.keep_model_after_build):
            with torch.no_grad():
                for i, inst in enumerate(instances):
                    if status_callback:
                        status_callback("running", (i + 1) / len(instances) * 100, f"Scoring {i+1}/{len(instances)}")

                    seq = "".join(inst[0].rep)
                    if len(seq) > self.max_seq_len:
                        raise ValueError(f"Sequence length {len(seq)} exceeds max_seq_len={self.max_seq_len}")
                    if len(seq) != len(self._native_seq):
                        raise ValueError("Sequence length does not match structure length")


                    ll, _ = if_util.score_sequence(                   
                         self.model, self.alphabet, self._coords, seq                 
                           )
                    scores.append(float(ll))

        return np.asarray(scores, dtype=float)
