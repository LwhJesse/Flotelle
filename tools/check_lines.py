# SPDX-License-Identifier: MIT
"""Enforce the project's 40,000-line source-code ceiling."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {'.h', '.hpp', '.cpp', '.cu', '.cuh', '.c', '.py', '.cmake'}
EXCLUDED = {'.git', '.github', '.venv', '__pycache__'}
files = []
for path in ROOT.rglob('*'):
    if not path.is_file() or any(part in EXCLUDED or part.startswith('build') for part in path.relative_to(ROOT).parts):
        continue
    if path.suffix in EXTENSIONS or path.name == 'CMakeLists.txt':
        files.append(path)
count = sum(len(path.read_text(encoding='utf-8').splitlines()) for path in files)
print(f'Flotelle source lines: {count}/40000 in {len(files)} files')
sys.exit(0 if count <= 40000 else 1)
