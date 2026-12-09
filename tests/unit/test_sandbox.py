"""Unit tests verifying Python/SymPy TIR sandbox correctness, security blocks, and timeout."""

from math_rlvr.sandbox.python_executor import execute_python_math, extract_python_blocks


def test_sandbox_executes_valid_sympy_math():
    code = "import sympy as sp\nx = sp.Symbol('x')\nprint(sp.solve(x**2 - 9, x))"
    res = execute_python_math(code, timeout_seconds=5.0)
    assert res.ok is True
    assert "-3" in res.stdout and "3" in res.stdout


def test_sandbox_blocks_unsafe_imports_builtins_and_dunders():
    for evil in [
        "import os\nprint(os.listdir('.'))",
        "from subprocess import run\nrun(['echo', 'hi'])",
        "open('secret.txt', 'w').write('x')",
        "print(().__class__.__bases__[0].__subclasses__())",
    ]:
        res = execute_python_math(evil, timeout_seconds=2.0)
        assert res.ok is False
        assert res.blocked_reason is not None


def test_sandbox_enforces_timeout():
    res = execute_python_math("while True:\n    pass", timeout_seconds=0.5)
    assert res.ok is False
    assert res.timed_out is True


def test_extract_python_blocks():
    text = "Let us compute:\n```python\nprint(2 + 3)\n```\n```output\n5\n```"
    assert extract_python_blocks(text) == ["print(2 + 3)"]
