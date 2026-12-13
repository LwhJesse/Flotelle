from pathlib import Path
import subprocess
import sys
import tempfile


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    common = [sys.argv[1], '--case', 'sod', '--nx', '16', '--cfl', '0.1']
    for method in ('local_time', 'bdf2'):
        def advance(name, steps, *options):
            return subprocess.run([*common, '--integrator', method, '--steps', str(steps),
                                   '--output', name + '.vtu', '--checkpoint', name + '.chk', *options],
                                  check=True, cwd=root, capture_output=True, text=True).stdout

        advance('first', 1)
        advance('restart', 3, '--restart', 'first.chk')
        summary = advance('full', 4)
        assert (' time=0 ' in summary) == (method == 'local_time')
        assert (root / 'first.vtu').read_bytes() != (root / 'full.vtu').read_bytes()
        for suffix in ('vtu', 'chk'):
            assert (root / f'full.{suffix}').read_bytes() == (root / f'restart.{suffix}').read_bytes()

    result = subprocess.run([*common, '--steps', '1', '--checkpoint', 'state.h5'],
                            cwd=root, capture_output=True, text=True)
    if sys.argv[2] == 'ON':
        assert result.returncode == 0 and (root / 'state.h5').read_bytes().startswith(b'\x89HDF')
        subprocess.run([*common, '--steps', '1', '--restart', 'state.h5'], check=True, cwd=root)
    else:
        assert result.returncode == 1 and 'FLOTELLE_HDF5' in result.stderr and not (root / 'state.h5').exists()

    for suffix in (['chk', 'h5'] if sys.argv[2] == 'ON' else ['chk']):
        path = root / ('identity.' + suffix)
        base = [sys.argv[1], '--case', 'uniform', '--steps', '1', '--nx', '8']
        subprocess.run(base + ['--checkpoint', str(path)], cwd=root, check=True)
        original = path.read_bytes()
        resume = base + ['--restart', str(path), '--output', 'changed.vtu']
        subprocess.run(resume + ['--eos', 'ideal_gas'], cwd=root, check=True)
        for key, value in [('eos', 'van_der_waals'), ('flux', 'rusanov'), ('case', 'sod'), ('nx', '9')]:
            result = subprocess.run(resume + ['--' + key, value, '--checkpoint', str(path)], cwd=root,
                                    capture_output=True, text=True)
            assert result.returncode == 1 and 'restart identity mismatch: option.' + key in result.stderr, result
            assert path.read_bytes() == original
        base = [sys.argv[1], '--case', 'diffusion', '--steps', '1', '--nx', '8']
        subprocess.run(base + ['--checkpoint', str(path)], cwd=root, check=True)
        result = subprocess.run(base + ['--restart', str(path), '--discretization', 'scalar_dg'], cwd=root,
                                capture_output=True, text=True)
        assert result.returncode == 1 and 'option.discretization' in result.stderr, result
