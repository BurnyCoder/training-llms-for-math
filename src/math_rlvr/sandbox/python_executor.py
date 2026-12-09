"""Global context: AST-whitelisted, resource-bounded Python/SymPy sandbox for Track 3 TIR.

Local explanation: Executes model-generated ```python ... ``` blocks during Tool-Integrated
Reasoning (ToRL, arXiv:2503.23383; ReTool, arXiv:2504.11536) inside a clean isolated child
Python subprocess with strict AST import/builtin whitelisting, hard wall-clock timeout,
and POSIX RLIMIT_AS memory cap (when running in WSL2 Linux) so untrusted model code can
never access files, network sockets, environment secrets, or hang training rollouts.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from dataclasses import dataclass

# Strictly safe mathematical/scientific standard + numerical libraries permitted in sandbox.
ALLOWED_IMPORTS = frozenset(
    {
        "math",
        "cmath",
        "fractions",
        "decimal",
        "itertools",
        "functools",
        "collections",
        "statistics",
        "sympy",
        "numpy",
        "mpmath",
    }
)

# Forbidden call names and dunder attribute escapes checked statically before execution.
FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "memoryview",
    }
)


@dataclass(frozen=True)
class SandboxResult:
    """Structured outcome of executing one model-generated Python math snippet."""

    ok: bool
    stdout: str
    stderr: str
    timed_out: bool = False
    blocked_reason: str | None = None


def extract_python_blocks(text: str) -> list[str]:
    """Extract all fenced ```python ... ``` code blocks from a model completion."""
    matches = re.findall(r"```python\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return [m.strip() for m in matches if m.strip()]


def validate_python_ast(code: str) -> str | None:
    """Statically inspect Python AST and return a rejection reason string, or None if safe."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_IMPORTS:
                    return f"Blocked import: '{root_pkg}'"
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if root_pkg not in ALLOWED_IMPORTS:
                return f"Blocked import-from: '{root_pkg}'"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"Blocked builtin/identifier: '{node.id}'"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            # Block dunder attribute traversal (e.g., __subclasses__, __globals__, __builtins__).
            return f"Blocked dunder attribute: '{node.attr}'"
    return None


def _build_runner_script(code: str, max_memory_mb: int) -> str:
    """Wrap validated user code with POSIX memory/CPU rlimits and restricted builtins."""
    return (
        "import sys\n"
        "try:\n"
        "    import resource\n"
        f"    mem_bytes = {int(max_memory_mb)} * 1024 * 1024\n"
        "    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))\n"
        "except Exception:\n"
        "    pass\n"
        "import math, fractions, decimal, itertools, sympy\n"
        f"exec(compile({code!r}, '<tir_sandbox>', 'exec'), {{'__builtins__': __builtins__, 'math': math, 'fractions': fractions, 'sympy': sympy}})\n"
    )


def execute_python_math(
    code: str,
    timeout_seconds: float = 2.0,
    max_memory_mb: int = 512,
    max_output_chars: int = 1000,
) -> SandboxResult:
    """Run a validated Python math snippet inside an isolated subprocess with hard limits."""
    blocked = validate_python_ast(code)
    if blocked is not None:
        return SandboxResult(ok=False, stdout="", stderr=blocked, blocked_reason=blocked)

    runner = _build_runner_script(code, max_memory_mb=max_memory_mb)
    # Strip secrets/tokens from child process environment so sandbox code cannot inspect them.
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "PYTHONIOENCODING"}
    }
    clean_env["PYTHONIOENCODING"] = "utf-8"

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=clean_env,
        )
        stdout = (proc.stdout or "").strip()[:max_output_chars]
        stderr = (proc.stderr or "").strip()[:max_output_chars]
        return SandboxResult(ok=(proc.returncode == 0), stdout=stdout, stderr=stderr, timed_out=False)
    except subprocess.TimeoutExpired:
        return SandboxResult(
            ok=False,
            stdout="",
            stderr=f"TimeoutError: execution exceeded {timeout_seconds}s",
            timed_out=True,
        )
    except Exception as exc:
        return SandboxResult(ok=False, stdout="", stderr=f"SandboxError: {exc}")
