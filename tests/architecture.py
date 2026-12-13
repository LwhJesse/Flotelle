from pathlib import Path
import re
import sys

root = Path(sys.argv[1]).resolve()
headers = root / 'include/flotelle'
implementations = {'fvm.h', 'physics.h', 'time.h', 'fem.h', 'fsi.h', 'transport.h', 'reaction.h', 'flow_case.h',
                   'multigrid.h', 'linalg.h', 'mesh_motion.h', 'materials.h', 'adjoint.h',
                   'parallel.h', 'adaptation.h', 'nonlinear.h', 'device_fvm.h', 'face_flux.h', 'cuda_stream.h', 'overset.h', 'ad.h', 'reverse_ad.h'}
concrete = re.compile(r'\b(Euler|EulerFvm|EulerNumericalFlux|BoundaryCondition|NavierStokes|ScalarAdvectionDg|'
                      r'ElasticityFem|TimeIntegrator|IntegratorKind|FluxKind|Reconstruction|Jacobi|ILU0|'
                      r'IdealGas|NeoHookean|J2Plasticity|MaxwellSolid|LinearElasticity|CudaStream|CartesianOverset|CartesianAmr|'
                      r'ResidentEuler|EulerPreconditioner|ConservativeLayout|advance_planar_fsi|advance_deforming_fsi|LaplacianMeshMotion)\b')
names = re.compile(r'"(euler|navier_stokes|euler_fvm|scalar_dg|scalar_fvm|bdf2|local_time|ssp_rk3|'
                   r'green_gauss|least_squares|rusanov|roe|ideal_gas|sutherland|neo_hookean|linear_elasticity|resident_rk2|'
                   r'cuda|device_jacobi|frozen_wave|fgmres|backward_euler|weno5?|teno5?|muscl|gmres|cg|amg|hllc|sod|couette|vortex|advection|diffusion)"')
visited = set()


def inspect(path, chain):
    if path in visited:
        return
    visited.add(path)
    chain = [*chain, path.name]
    assert path.name not in implementations, ' -> '.join(chain)
    code = re.sub(r'//[^\n]*|/\*.*?\*/', '', path.read_text(), flags=re.S)
    for target in re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', code, re.M):
        included = (root / 'include' / target if target.startswith('flotelle/') else path.parent / target)
        if included.is_file():
            inspect(included.resolve(), chain)
    if path.name in {'main.cpp', 'modules.cpp', 'simulation.cpp', 'modules.h', 'registry.h', 'coupling.cpp'}:
        assert not re.search(r'\bswitch\s*\(\s*(?:name|method|backend|solver|integrator)\s*\)|'
                             r'\b(?:name|method|backend|solver|integrator)\s*==\s*"', code), path
        match = names.search(code)
        assert not match, f'{path}: concrete selection {match.group()}'
    match = concrete.search(re.sub(r'"(?:\\.|[^"\\])*"', '', code))
    assert not match, f'{path}: concrete dependency {match.group()}'


for name in ('core', 'mesh', 'field', 'dof', 'operator', 'linear_operator', 'memory', 'nonlinear_solver', 'registry', 'checkpoint', 'constitutive', 'interfaces', 'modules', 'coupling'):
    inspect(headers / f'{name}.h', [])
for name in ('main', 'modules', 'simulation', 'coupling', 'mesh', 'dof', 'auxiliary'):
    inspect(root / f'src/{name}.cpp', [])

for name in ('linalg', 'nonlinear', 'time'):
    path = root / f'src/{name}.cpp'
    code = path.read_text()
    assert not re.search(r'#include .*\b(physics|fvm|device_fvm|transport|adjoint|fsi|materials)\.h', code)
    assert not re.search(r'\b(EulerFvm|EulerPreconditioner|NavierStokes|ResidentEuler|ScalarAdvectionDg)\b', code)

# Keep execution, vector and linear solver code independent of physical models,
# including transitive dependencies via helper headers.
def forbid(path, pattern, seen=None):
    if seen is None:
        seen = set()
    if path in seen:
        return
    seen.add(path)
    code = re.sub(r'//[^\n]*|/\*.*?\*/', '', path.read_text(), flags=re.S)
    match = re.search(pattern, code)
    assert not match, f'{path}: forbidden dependency {match.group()}'
    for target in re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', code, re.M):
        included = root / 'include' / target if target.startswith('flotelle/') else path.parent / target
        if included.is_file():
            forbid(included.resolve(), pattern, seen)


physics = (r'\b(?:physics|materials|face_flux|fvm|device_fvm|fem|adjoint|fsi|transport|reaction)\.h|'
           r'\b(?:Euler|NavierStokes|EulerFvm|EulerPreconditioner|IdealGas|Rusanov|ScalarAdvectionDg)\b')
for name in ('cuda.cu', 'device.cpp', 'linalg.cpp', 'distributed_linalg.cpp', 'nonlinear.cpp', 'time.cpp'):
    forbid(root / 'src' / name, physics)
execution = physics + (r'|(?i:euler(?!ian\b)|navier_?stokes|rusanov|hllc|ideal_?gas|device_?fvm|scalar_?dg|'
                       r'\b(?:ns|dg|fvm|fem|muscl|weno|teno)\b)|\b(?:StageLimiterImpl|DgFlux|NSFlux)\b')
for name in ('core.h', 'memory.h', 'parallel.h', 'cuda_stream.h'):
    forbid(headers / name, execution)
for name in ('cuda.cu', 'parallel.cpp', 'device.cpp', 'repartition.cpp', 'partitioned_case.cpp'):
    forbid(root / 'src' / name, execution + r'|\b(?:AuxiliaryModel|DeviceAuxiliaryKernel|TransportClosure)\b')
for name in ('simulation.cpp', 'time.cpp', 'main.cpp'):
    forbid(root / 'src' / name, r'\b(?:AuxiliaryModel|AuxiliarySystem|DeviceAuxiliaryKernel|TransportClosure)\b')
forbid(root / 'src/cuda.cu', r'\b(?:DeviceJacobi|ResidentRk2|modules\.h|interfaces\.h)\b')
for path in headers.rglob('*.h'):
    for target in re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', path.read_text(), re.M):
        if target.startswith('flotelle/'):
            assert (root / 'include' / target).is_file(), (path, target)
        assert 'src' not in Path(target).parts and '..' not in Path(target).parts, (path, target)
forbid(root / 'src/fvm_cuda.cu', r'\b(?:ad|reverse_ad|adjoint)\.h')
forbid(root / 'src/fem.cpp', r'\b(?:physics|materials)\.h|\b(?:LinearElasticity|NeoHookean|J2Plasticity|MaxwellSolid)\b|std::visit\b')
for path in [*headers.glob('*.h'), *root.glob('src/*.*')]:
    code = path.read_text()
    assert not re.search(r'\b(?:ResidentEuler|periodic_rusanov)\b', code), path
    if path.name != 'main.cpp':
        assert not re.search(r'\bPluginHost\s+(?:\w+\s*[;{(])|\bPluginHost\s*\{\}', code), path
    if path.name == 'fvm.cpp':
        assert 'NavierStokes' not in code, path
    if path.name == 'overset.h':
        assert 'CartesianOverset' not in code.split('class OversetOperator final')[-1], path
