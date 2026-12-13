import math
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as tree


with tempfile.TemporaryDirectory() as directory:
    command = [sys.argv[1], '--plugin', sys.argv[2], '--case', 'vertex_decay', '--nx', '3', '--ny', '2',
               '--param.rate', '2', '--dt', '0.1', '--integrator', 'euler', '--steps', '2',
               '--output', 'values.vtu', '--checkpoint', 'state.chk']
    for segment in (1, 2):
        restart = [] if segment == 1 else ['--restart', 'state.chk']
        subprocess.run(command + restart, cwd=directory, check=True)
        root = tree.parse(Path(directory) / 'values.vtu')
        array = root.find(".//PointData/DataArray[@Name='amplitude']")
        values = list(map(float, array.text.split()))
        assert len(values) == 12 and all(math.isclose(value, 0.8 ** (2 * segment)) for value in values)
    assert subprocess.run(command + ['--param.unknown', '3'], cwd=directory).returncode != 0
    path = Path(directory) / 'state.chk'
    original = path.read_bytes()
    for saved, replacement, reason in [(b'decay-v1', b'decay-v2', 'version.case'),
                                       (b'plugin.0', b'plugin.1', 'plugin.0')]:
        assert original.count(saved) == 1
        path.write_bytes(original.replace(saved, replacement))
        result = subprocess.run(command + ['--restart', 'state.chk'], cwd=directory, capture_output=True, text=True)
        assert result.returncode == 1 and 'restart identity mismatch: ' + reason in result.stderr
    path.write_bytes(original)
    result = subprocess.run(command + ['--restart', 'state.chk', '--param.rate', '3'], cwd=directory,
                            capture_output=True, text=True)
    assert result.returncode == 1 and 'option.param.rate' in result.stderr and path.read_bytes() == original
