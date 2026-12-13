# SPDX-License-Identifier: MIT
import pathlib
import subprocess
import sys
import tempfile


def run(command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"command failed: {' '.join(command)}\n"
                         f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")


runner = pathlib.Path(sys.argv[1])
with tempfile.TemporaryDirectory(prefix="flotelle_scalar_") as temporary:
    work = pathlib.Path(temporary)
    configurations = [(case, method, integrator, nz)
                      for case, method in (("advection", "scalar_fvm"), ("diffusion", "scalar_fvm"),
                                           ("advection", "scalar_dg"), ("diffusion", "scalar_dg"))
                      for integrator in ("ssp_rk3", "bdf2") for nz in (1, 4)]
    for case, method, integrator, nz in configurations:
        prefix = work / f"{case}_{method}_{integrator}_{nz}"
        common = [str(runner), "--case", case, "--nx", "20", "--ny", "4", "--nz", str(nz),
                  "--discretization", method, "--integrator", integrator, "--cfl", "0.1"]
        run(common + ["--steps", "8", "--output", str(prefix) + "_full.vtu",
                      "--checkpoint", str(prefix) + "_full.chk"])
        run(common + ["--steps", "4", "--output", str(prefix) + "_first.vtu",
                      "--checkpoint", str(prefix) + ".chk"])
        run(common + ["--steps", "4", "--restart", str(prefix) + ".chk",
                      "--output", str(prefix) + "_resumed.vtu", "--checkpoint", str(prefix) + "_resumed.chk"])
        for extension in ("vtu", "chk"):
            full = pathlib.Path(f"{prefix}_full.{extension}").read_bytes()
            resumed = pathlib.Path(f"{prefix}_resumed.{extension}").read_bytes()
            if full != resumed:
                raise SystemExit(f"scalar restart mismatch: {prefix.name}.{extension}")
