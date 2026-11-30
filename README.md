# HPC Optimization Project

Python starter project for the High-Performance Computing assignment.

## Open in IntelliJ IDEA
1. Extract the ZIP file.
2. Open the extracted hpc-optimization-project folder in IntelliJ IDEA.
3. Ensure Python support is installed and enabled.
4. Configure a Python 3.12 (or compatible Python 3.11+) interpreter using a local virtual environment (.venv).

## Windows terminal setup (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m pytest
```

If Python 3.12 is unavailable, select an installed compatible Python version.

## Development plan
Select a technique from the assigned empirical study before implementing the baseline.
Preserve the baseline, measure it, implement the optimized version, verify equivalent
outputs, and compare repeated measurements under identical conditions.

No optimization technique or benchmark results have been selected or fabricated.
NumPy can be added later if the chosen technique requires it.
