"""
ESMFold wrapper for single-sequence protein structure prediction.

Uses facebook/esmfold_v1 via HuggingFace transformers. Fast prediction
without requiring MSA input.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ESMFoldResult:
    """Container for ESMFold output."""

    sequence: str
    pdb_string: str
    plddt: np.ndarray
    ptm: float
    predicted_aligned_error: np.ndarray = field(default_factory=lambda: np.array([]))

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.write_text(self.pdb_string)
        logger.info(f"Saved structure to {path}")
        return path

    @property
    def mean_plddt(self) -> float:
        return float(np.mean(self.plddt))

    @property
    def confidence(self) -> str:
        mp = self.mean_plddt
        if mp >= 90:
            return "very high"
        if mp >= 70:
            return "confident"
        if mp >= 50:
            return "low"
        return "very low"

    def __repr__(self) -> str:
        return (
            f"ESMFoldResult(len={len(self.sequence)}, "
            f"mean_plddt={self.mean_plddt:.2f} [{self.confidence}], "
            f"pTM={self.ptm:.3f})"
        )


class ESMFoldPredictor:
    """Wrapper around facebook/esmfold_v1."""

    def __init__(self, device: str = "cuda", chunk_size: int = 128):
        self.device = device
        self.chunk_size = chunk_size
        self._model = None
        self._tokenizer = None

    def _load_model(self) -> None:
        if self._model is not None:
            return

        import torch  # noqa: F401
        from transformers import AutoTokenizer, EsmForProteinFolding

        logger.info("Loading ESMFold (first call can take minutes)...")
        self._tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
        self._model = EsmForProteinFolding.from_pretrained(
            "facebook/esmfold_v1", low_cpu_mem_usage=True
        ).to(self.device)
        self._model.esm = self._model.esm.half()
        self._model.trunk.set_chunk_size(self.chunk_size)
        logger.info(f"ESMFold loaded on {self.device}")

    def predict(self, sequence: str) -> ESMFoldResult:
        """Predict structure for a single sequence."""
        import torch

        self._load_model()
        sequence = sequence.strip().upper().replace("*", "")
        if len(sequence) < 10:
            raise ValueError("Sequence too short (<10 residues).")
        if len(sequence) > 1024:
            logger.warning(f"Long sequence ({len(sequence)}aa) may exceed GPU memory.")

        with torch.no_grad():
            inp = self._tokenizer(
                [sequence], return_tensors="pt", add_special_tokens=False
            )["input_ids"].to(self.device)
            output = self._model(inp)

        pdb_str = self._to_pdb(output)[0]
        plddt = output["plddt"][0].cpu().numpy()
        ptm = float(output.get("ptm", torch.tensor(0.0)).cpu().item())

        return ESMFoldResult(
            sequence=sequence, pdb_string=pdb_str, plddt=plddt, ptm=ptm
        )

    def predict_batch(self, sequences: list[str]) -> list[ESMFoldResult]:
        return [self.predict(s) for s in sequences]

    @staticmethod
    def _to_pdb(outputs) -> list[str]:
        from transformers.models.esm.openfold_utils.protein import (
            Protein as OFProtein,
            to_pdb,
        )
        from transformers.models.esm.openfold_utils.feats import atom14_to_atom37

        final_pos = atom14_to_atom37(outputs["positions"][-1], outputs).cpu().numpy()
        outputs = {k: v.to("cpu").numpy() for k, v in outputs.items()}
        mask = outputs["atom37_atom_exists"]
        pdbs = []
        for i in range(outputs["aatype"].shape[0]):
            pred = OFProtein(
                aatype=outputs["aatype"][i],
                atom_positions=final_pos[i],
                atom_mask=mask[i],
                residue_index=outputs["residue_index"][i] + 1,
                b_factors=outputs["plddt"][i],
                chain_index=outputs.get("chain_index", [None])[i],
            )
            pdbs.append(to_pdb(pred))
        return pdbs
