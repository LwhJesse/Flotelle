from pathlib import Path
import math
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

source, build = map(Path, sys.argv[1:3])
compiler = sys.argv[3]
os.environ.pop('LD_LIBRARY_PATH', None)
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    prefix = root / 'install'
    project = root / 'project'
    subprocess.run(['cmake', '--install', str(build), '--prefix', str(prefix)], check=True)
    isolated = shutil.copytree(source, root / 'src')
    subprocess.run(['cmake', '-S', str(isolated), '-B', str(project),
                    f'-DCMAKE_CXX_COMPILER={compiler}',
                    f'-DFlotelle_DIR={prefix}/lib/cmake/Flotelle', '-DCMAKE_BUILD_TYPE=Debug'], check=True)
    subprocess.run(['cmake', '--build', str(project), '--parallel', '2'], check=True)
    plugin = next(project.glob('*flotelle_external_plugin.so'))
    subprocess.run(['ctest', '--test-dir', str(project), '--output-on-failure', '--no-tests=error'], check=True)
    runner = prefix / 'bin' / 'flotelle_run'
    model = next(project.glob('*transported.so'))
    flow = [str(runner), '--plugin', str(plugin), '--plugin', str(model), '--backend', 'external_reverse',
            '--case', 'flat_plate', '--nx', '4', '--ny', '3',
            '--auxiliary', 'pair', '--dt', '0.001', '--output', str(root / 'pair.vtu')]
    def field(name):
        data = ET.parse(root / 'pair.vtu').find(f'.//DataArray[@Name="{name}"]')
        return list(map(float, data.text.split()))
    for method in ('ssp_rk3', 'backward_euler', 'bdf2'):
        args = flow + ['--integrator', method]
        if method != 'ssp_rk3':
            args += ['--preconditioner', 'pair_check']
        saved = root / 'pair.chk'
        subprocess.run(args + ['--steps', '1', '--checkpoint', str(saved)], check=True)
        q = 1 - .002 + .002**2/2 - .002**3/6 if method == 'ssp_rk3' else 1/1.002
        assert len(field('q')) == 12 and all(abs(v - q) < 1e-9 for v in field('q'))
        assert min(field('r')) > .5
        subprocess.run(args + ['--steps', '2', '--restart', str(saved), '--checkpoint', str(saved)], check=True)
        resumed = (root / 'pair.vtu').read_bytes()
        subprocess.run(args + ['--steps', '3', '--checkpoint', str(root / 'whole.chk')], check=True)
        assert resumed == (root / 'pair.vtu').read_bytes()
        assert saved.read_bytes() == (root / 'whole.chk').read_bytes()
        if method == 'bdf2':
            old = 1
            for _ in range(2):
                q, old = (2*q - .5*old) / 1.502, q
            assert all(abs(v - q) < 1e-9 for v in field('q'))
    implicit = flow + ['--integrator', 'bdf2', '--preconditioner', 'pair_check']
    pseudo = [*flow[:flow.index('--dt')], '--integrator', 'local_time']
    subprocess.run(pseudo + ['--steps', '1', '--checkpoint', str(root / 'local.chk')], cwd=root, check=True)
    subprocess.run(pseudo + ['--steps', '2', '--restart', str(root / 'local.chk'),
                             '--checkpoint', str(root / 'split.chk')], cwd=root, check=True)
    subprocess.run(pseudo + ['--steps', '3', '--checkpoint', str(root / 'full.chk')], cwd=root, check=True)
    assert (root / 'split.chk').read_bytes() == (root / 'full.chk').read_bytes()
    for extra, error in [(['--pair_mu', '0', '--restart', str(saved)], 'identity mismatch'),
                         (['--pair_mu', '-1'], 'invalid option'),
                         (['--case', 'uniform', '--physics', 'euler'], 'viscous'),
                         (['--case', 'sod', '--physics', 'navier_stokes'], 'missing tracer wall'),
                         (['--auxiliary.second', 'pair'], 'duplicate auxiliary field'),
                         (['--preconditioner', 'frozen_wave'], 'layout mismatch'),
                         (['--integrator', 'local_time'], 'local_step uses CFL')]:
        result = subprocess.run((flow if 'local_time' in extra else implicit) + extra, capture_output=True, text=True)
        assert result.returncode == 1 and error in result.stderr, result.stderr
    subprocess.run(flow + ['--steps', '0'], check=True)
    force = field('wall_force')
    subprocess.run(flow + ['--steps', '0', '--pair_mu', '0'], check=True)
    assert abs(force[0]) > 0 and abs(force[0] - 2 * field('wall_force')[0]) < 1e-12
    subprocess.run(flow + ['--steps', '2', '--pair_mu', '0'], check=True)
    velocity = field('velocity_x')
    subprocess.run(flow + ['--steps', '2', '--auxiliary.extra', 'tracer'], check=True)
    assert velocity != field('velocity_x') and field('tracer') == field('q')
    subprocess.run(flow + ['--case', 'sod', '--auxiliary', 'tracer', '--steps', '1'], check=True)
    assert 0.125 * math.exp(-.002) < field('tracer')[2] < field('tracer')[1] < 0.998
    assert abs(sum(field('tracer')) - 6.75 * math.exp(-.002)) < 1e-10
    adaptive = subprocess.run([*flow[:flow.index('--dt')], '--cfl', '0.4', '--steps', '1'],
                              cwd=root, check=True, capture_output=True, text=True)
    assert 'time=0.0004 ' in adaptive.stdout
    for target in ('bad_plugin', 'bad_sdk'):
        bad = next(project.glob(f'*flotelle_{target}.so'))
        rejected = subprocess.run([str(runner), '--plugin', str(bad), '--steps', '0'],
                                  capture_output=True, text=True, cwd=root)
        assert rejected.returncode == 1 and 'API or C++ SDK ABI is incompatible' in rejected.stderr
    common = [str(runner), '--plugin', str(plugin), '--case', 'external_decay',
              '--integrator', 'external_rk2', '--nx', '5', '--ny', '2',
              '--dt', '0.1', '--stage_fraction', '0.75', '--output', str(root / 'state.vtu')]
    for option, reason in (('--stage_fraction', 'invalid option'), ('--stage_faction', 'unknown option')):
        rejected = subprocess.run(common + [option, '0'], capture_output=True, text=True)
        assert rejected.returncode == 1 and reason in rejected.stderr
    checkpoint = root / 'state.chk'
    subprocess.run(common + ['--steps', '2', '--checkpoint', str(checkpoint)], check=True)
    subprocess.run(common + ['--steps', '2', '--restart', str(checkpoint), '--checkpoint', str(checkpoint)], check=True)
    subprocess.run(common + ['--steps', '4', '--checkpoint', str(root / 'full.chk'),
                              '--output', str(root / 'full.vtu')], check=True)
    for suffix in ('chk', 'vtu'):
        assert (root / f'full.{suffix}').read_bytes() == (root / f'state.{suffix}').read_bytes()
    custom = root / 'state.external'
    subprocess.run(common + ['--steps', '2', '--checkpoint', str(custom)], check=True)
    assert not custom.exists() and custom.with_suffix('.external.payload').is_file()
    subprocess.run(common + ['--steps', '2', '--restart', str(custom), '--checkpoint', str(custom)], check=True)
    assert custom.with_suffix('.external.payload').read_bytes() == (root / 'full.chk').read_bytes()
    data = ET.parse(root / 'state.vtu').find('.//CellData/DataArray[@Name="external_state"]')
    values = list(map(float, data.text.split()))
    assert len(values) == 10
    assert all(math.isclose(value, 0.82 ** 4, rel_tol=1e-10) for value in values)
    subprocess.run([str(runner), '--plugin', str(plugin), '--case', 'external_decay', '--nx', '5',
                    '--integrator', 'bdf2', '--preconditioner', 'external_probe', '--dt', '0.1',
                    '--steps', '2', '--output', str(root / 'implicit.vtu')], check=True)
    data = ET.parse(root / 'implicit.vtu').find('.//CellData/DataArray[@Name="external_state"]')
    assert all(math.isclose(float(value), (2 / 1.2 - 0.5) / 1.7, rel_tol=1e-8) for value in data.text.split())
    for pre in ('external_physics', 'frozen_wave', 'identity'):
        subprocess.run([str(runner), '--plugin', str(plugin), '--case', 'sod', '--nx', '8',
                        '--integrator', 'backward_euler', '--dt', '0.0001', '--steps', '2',
                        '--preconditioner', pre, '--output', str(root / f'{pre}.vtu')], check=True)
    def sod(name):
        return list(map(float, ET.parse(root / f'{name}.vtu').find('.//CellData/DataArray[@Name="sod"]').text.split()))
    for pre in ('external_physics', 'frozen_wave'):
        assert len(sod(pre)) == 32
        assert max(abs(a-b) for a, b in zip(sod(pre), sod('identity'))) < 1e-9
    for flux, trace in [('external_rusanov', 'external_constant'), ('rusanov', 'first_order')]:
        subprocess.run([str(runner), '--plugin', str(plugin), '--case', 'sod', '--flux', flux,
                        '--reconstruction', trace, '--nx', '16', '--steps', '4',
                        '--output', str(root / f'{trace}.vtu')], check=True)
    assert (root / 'first_order.vtu').read_bytes() == (root / 'external_constant.vtu').read_bytes()
    for output, extra in [('limited', ['--shock_sensor', 'full_fallback']), ('muscl', [])]:
        subprocess.run([str(runner), '--plugin', str(plugin), '--case', 'sod', '--flux', 'rusanov',
                        '--nx', '16', '--steps', '4', '--output', str(root / f'{output}.vtu'), *extra], check=True)
    assert (root / 'limited.vtu').read_bytes() == (root / 'first_order.vtu').read_bytes()
    assert (root / 'limited.vtu').read_bytes() != (root / 'muscl.vtu').read_bytes()
    subprocess.run([str(runner), '--plugin', str(plugin), '--case', 'uniform',
                    '--discretization', 'external_fvm', '--nx', '5', '--ny', '2',
                    '--steps', '2', '--output', str(root / 'external_flow.vtu')], check=True)
