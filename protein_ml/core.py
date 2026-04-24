"""
High-level entry points: StructurePredictor and StructureAnalyzer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Union

import numpy as np

from .models.esmfold_wrapper import ESMFoldPredictor, ESMFoldResult

logger = logging.getLogger(__name__)


class StructurePredictor:
    """Unified interface to different protein structure predictors."""

    def __init__(
        self,
        model: Literal["esmfold", "omegafold", "alphafold2"] = "esmfold",
        device: str = "cuda",
        **kwargs,
    ):
        self.model_name = model
        self.device = device
        self._impl = self._load(model, device, **kwargs)

    @staticmethod
    def _load(model: str, device: str, **kwargs):
        if model == "esmfold":
            return ESMFoldPredictor(device=device, **kwargs)
        raise NotImplementedError(f"Predictor '{model}' not yet wrapped")

    def predict(self, sequence: str) -> ESMFoldResult:
        return self._impl.predict(sequence)

    def predict_batch(self, sequences: list[str]) -> list[ESMFoldResult]:
        return self._impl.predict_batch(sequences)


@dataclass
class StructureAnalyzer:
    """Analyze a predicted or experimental structure."""

    structure: ESMFoldResult

    def mean_plddt(self) -> float:
        return self.structure.mean_plddt

    def confidence(self) -> str:
        return self.structure.confidence

    def secondary_structure(self) -> str:
        """
        Return a per-residue DSSP-style secondary-structure string.
        Requires DSSP to be installed.
        """
        try:
            from Bio.PDB import PDBParser, DSSP
        except ImportError:
            raise ImportError("Install biopython: pip install biopython")

        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as f:
            f.write(self.structure.pdb_string)
            pdb_path = f.name

        parser = PDBParser(QUIET=True)
        model = parser.get_structure("x", pdb_path)[0]
        try:
            dssp = DSSP(model, pdb_path)
            return "".join(dssp[key][2] for key in dssp.keys())
        except Exception as e:
            logger.warning(f"DSSP failed ({e}); is it installed?")
            return "?" * len(self.structure.sequence)

    def find_pockets(self, method: Literal["fpocket", "p2rank"] = "fpocket") -> list[dict]:
        """
        Detect putative ligand-binding pockets. Requires fpocket or P2Rank.
        Returns a list of pocket dicts with keys: score, volume, residues.
        """
        import subprocess
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as f:
            f.write(self.structure.pdb_string)
            pdb_path = f.name

        if method == "fpocket":
            try:
                subprocess.run(
                    ["fpocket", "-f", pdb_path], check=True, capture_output=True
                )
            except (FileNotFoundError, subprocess.CalledProcessError) as e:
                logger.warning(f"fpocket not available or failed: {e}")
                return []

            # Parse fpocket output (simplified)
            info_file = Path(pdb_path).with_suffix("").as_posix() + "_out/" + \
                        Path(pdb_path).stem + "_info.txt"
            pockets: list[dict] = []
            if Path(info_file).exists():
                with open(info_file) as f:
                    for line in f:
                        if "Pocket" in line and "Score:" in line:
                            pockets.append({"raw": line.strip()})
            return pockets

        raise NotImplementedError(method)
