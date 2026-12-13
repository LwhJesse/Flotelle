from pathlib import Path
import math
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as tree


with tempfile.TemporaryDirectory() as directory:
    for name in ('wedge', 'airfoil', 'flat_plate'):
        case = Path(sys.argv[2]) / (name + '.case')
        subprocess.run([sys.argv[1], '--config', case, '--output', 'flow.vtu'], cwd=directory, check=True)
        root = tree.parse(Path(directory) / 'flow.vtu')
        arrays = {node.get('Name'): list(map(float, node.text.split())) for node in root.findall('.//DataArray')}
        pressure = arrays['pressure']
        drag, lift = arrays['wall_force']
        assert min(pressure) > 0
        if name == 'wedge':
            assert max(pressure[:32]) > 1.2 and abs(pressure[0] - 1) < 1e-6
        if name == 'airfoil':
            assert abs(lift) < 1e-10 and max(pressure) - min(pressure) > 1e-3
            assert max(abs(pressure[index] - pressure[47-index]) for index in range(24)) < 1e-10
        if name == 'flat_plate':
            velocity = arrays['velocity_x']
            assert 0 < velocity[12] < 0.95 * velocity[-12] and drag > 0

    def run(name, nx, ny, steps, *options):
        subprocess.run([sys.argv[1], '--config', Path(sys.argv[2]) / (name + '.case'),
                        '--nx', str(nx), '--ny', str(ny), '--steps', str(steps),
                        *options, '--output', 'flow.vtu'], cwd=directory, check=True)
        return {node.get('Name'): list(map(float, node.text.split()))
                for node in tree.parse(Path(directory) / 'flow.vtu').findall('.//DataArray')}

    def rms(errors):
        values = [error**2 for error in errors]
        return math.sqrt(sum(values) / len(values))

    pressure = run('wedge', 32, 24, 180, '--integrator', 'local_time', '--cfl', '.9')['pressure']
    theta = math.radians(10)
    low, high = math.pi / 6, math.pi / 3
    for _ in range(60):
        beta = (low + high) / 2
        turn = 2 * (4 * math.sin(beta)**2 - 1) / (math.tan(beta) * (4 * (1.4 + math.cos(2 * beta)) + 2))
        if turn < math.tan(theta):
            low = beta
        else:
            high = beta
    ratio = 1 + 2.8 / 2.4 * (4 * math.sin(beta)**2 - 1)
    angles, jumps = [], []
    for i in range(16, 24):
        x = (i + .5) / 32 - .25
        ramp = x * math.tan(theta)
        row = pressure[i::32]
        jumps.append(row[0] / ratio - 1)
        mid = (1 + ratio) / 2
        j = next(j for j, p in enumerate(row) if p < mid)
        assert j > 0
        fraction = (row[j-1] - mid) / (row[j-1] - row[j])
        y = ramp + (j - .5 + fraction) * (1 - ramp) / 24
        angles.append(math.degrees(math.atan2(y, x) - beta))
    print('shock angle RMS degrees', rms(angles), 'pressure ratio relative RMS', rms(jumps))
    assert rms(angles) < .6 and rms(jumps) < .02

    # Pairwise means from a 96 x 48 RK2 run at t = 0.18, see docs/status.md.
    reference = [-0.02174302, -0.1369592, -0.26579589, -0.38731375, -0.49871954, -0.59721799, -0.66355439, -0.67122556, -0.62579555, -0.55296463, -0.46441905, -0.35710745, -0.22215267, -0.05154653, 0.14827766, 0.34158082, 0.48159883, 0.56177396, 0.62349599, 0.7081581, 0.82364346, 0.93575032, 0.98289772, 0.95840688]
    air = run('airfoil', 48, 24, 120, '--integrator', 'rk2', '--dt', '.0015')
    cp_error = rms((p - 1) / .063 - r for p, r in zip(air['pressure'][:48], reference + reference[::-1]))
    fx, fy = air['wall_force']
    force_error = math.hypot(fx - .009776283590607006, fy) / .063
    print('airfoil Cp RMS', cp_error, 'force coefficient error', force_error)
    assert cp_error < .12 and force_error < .02

    def blasius(eta):
        # f''' = -f f''/2. Integrate with midpoint steps <= .001.
        f, u, g = 0., 0., .332057336215
        count = math.ceil(eta * 1000)
        h = eta / count
        for _ in range(count):
            fm, um, gm = f + h*u/2, u + h*g/2, g - h*f*g/4
            f, u, g = f + h*um, u + h*gm, g - h*fm*gm/2
        return u

    mu, speed, dy = .0002, .3*math.sqrt(1.4), .01
    plate = run('flat_plate', 24, 20, 1400, '--integrator', 'local_time', '--reconstruction',
                'muscl', '--plate_mu', str(mu), '--cfl', '.9')
    profiles, friction = [], []
    for i in range(9, 15):
        x = (i + .5) / 24
        column = plate['velocity_x'][i::24]
        for j, u in enumerate(column):
            eta = (j + .5)*dy*math.sqrt(speed / (mu*x))
            if eta <= 5:
                profiles.append(u/speed - blasius(eta))
        shear = mu*(3*column[0] - column[1]/3)/dy
        friction.append(shear/.063 / (.664 / math.sqrt(speed*x/mu)) - 1)
    print('Blasius velocity RMS', rms(profiles), 'skin friction relative RMS', rms(friction))
    assert rms(profiles) < .15 and rms(friction) < .35
