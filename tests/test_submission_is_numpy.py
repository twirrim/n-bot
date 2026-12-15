import ast
from pathlib import Path

SOLUTION = Path(__file__).resolve().parents[1] / "learned-ascender"


def test_submission_does_not_import_torch() -> None:
    offenders = []
    for path in SOLUTION.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(name == "torch" or name.startswith("torch.") for name in names):
                offenders.append(str(path.relative_to(SOLUTION)))
    assert offenders == []
