"""Validation tests ensuring all Colab notebooks obey nbformat v4, zero outputs, and valid AST."""

from __future__ import annotations

import ast
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def test_all_notebooks_nbformat_v4_zero_outputs_valid_ast():
    nb_files = sorted(NB_DIR.glob("*.ipynb"))
    assert len(nb_files) >= 2

    for nb_path in nb_files:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4, f"{nb_path.name}: expected nbformat == 4"
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) > 0

        for idx, cell in enumerate(nb["cells"]):
            ctype = cell["cell_type"]
            src = "".join(cell["source"])
            if ctype == "markdown":
                assert "outputs" not in cell, f"{nb_path.name} cell {idx}: markdown must not have outputs"
                assert "execution_count" not in cell, f"{nb_path.name} cell {idx}: markdown must not have execution_count"
            elif ctype == "code":
                assert cell.get("outputs") == [], f"{nb_path.name} cell {idx}: outputs must be empty"
                assert cell.get("execution_count") is None, f"{nb_path.name} cell {idx}: execution_count must be None"
                cleaned = "\n".join(
                    ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))
                )
                ast.parse(cleaned, filename=f"{nb_path.name}#cell_{idx}")
            else:
                raise AssertionError(f"Unexpected cell_type={ctype} in {nb_path.name}")
