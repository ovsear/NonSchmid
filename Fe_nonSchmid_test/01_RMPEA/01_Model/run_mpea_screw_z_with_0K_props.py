#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPEA BCC screw dislocation workflow based on run_fe_screw_z_original.py.

Main changes relative to the Fe script:
1. Use a local EAM/alloy potential file, e.g. HfNbZrTiTa.eam.alloy.
2. Specify alloy composition by an array in the order [Hf, Nb, Zr, Ti, Ta].
3. Generate an exact random chemical distribution from a user seed.
4. First calculate 0 K relaxed lattice constant and effective elastic constants.
5. Then build the same-oriented 1/2<111> screw dislocation with an increased z thickness.
6. Re-randomize the relaxed dislocation configuration and minimize it again with atom stress dump.

Notes:
- This script assumes LAMMPS metal units.
- The elastic constants are estimated by finite-strain stress response of the 0 K random alloy.
- The dislocation construction still uses iprPy/atomman's dislocation_monopole generator for the geometry.
- Because iprPy first builds a mono-symbol dislocation, this script randomizes the dislocation dump
  and performs a second MPEA minimization with the boundary atoms fixed.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import atomman as am
import atomman.unitconvert as uc
from iprPy.calculation.dislocation_monopole.dislocation_monopole import dislocation_monopole

try:
    import atomman.lammps as lmp
except Exception:
    lmp = None


# ================================================================
# User settings
# ================================================================

@dataclass
class Settings:
    # LAMMPS executable
    lammps_command: str = "lmp_cpu_py"
    mpi_command: Optional[str] = None

    # Local potential
    potential_file: str = "HfNbZrTiTa.eam.alloy"
    elements: Tuple[str, ...] = ("Hf", "Nb", "Zr", "Ti", "Ta")

    # Composition in the same order as elements: [Hf, Nb, Zr, Ti, Ta]
    composition_percent: Tuple[float, ...] = (0.0, 0.0, 50.0, 15.0, 35.0)

    # Random chemical seed. Change this for another chemical realization.
    alloy_seed: int = 20260618

    # Initial lattice guess only for the 0 K bulk relaxation.
    # It does not need to be exact; it should only be close enough to avoid bad overlap.
    a0_guess_angstrom: float = 3.40

    # Bulk random alloy supercell for 0 K a0 and elastic constants.
    # Larger is better for MPEA statistics; 10 gives 2000 atoms for BCC.
    bulk_nx: int = 10
    bulk_ny: int = 10
    bulk_nz: int = 10

    # Elastic finite strain values. Keep small enough for linear elasticity.
    strain_values: Tuple[float, ...] = (-0.006, -0.004, -0.002, 0.002, 0.004, 0.006)

    # Dislocation dimensions. Original Fe script used:
    # x = 24 a [\bar{1}2\bar{1}], y = 40 a [\bar{1}01], z = N a [111].
    # Here N_line=None means choose N so that z length is close to x/y length.
    N_line: Optional[int] = None
    x_mult: float = 24.0
    y_mult: float = 40.0

    # Boundary and minimization settings
    boundaryshape: str = "box"
    boundarywidth_angstrom: float = 6.0
    boundaryscale: bool = False

    etol: float = 0.0
    ftol_eVA: float = 1.0e-6
    maxiter: int = 100000
    maxeval: int = 1000000
    dmax_angstrom: float = 0.01

    # iprPy dynamic anneal is off by default.
    annealtemp: float = 0.0
    annealsteps: Optional[int] = None
    iprpy_randomseed: Optional[int] = None

    # Work directory
    workdir: str = "mpea_screw_work"

    # Whether to run stages
    run_0K_properties: bool = True
    run_dislocation: bool = True


SET = Settings()


# ================================================================
# Basic helpers
# ================================================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def run_cmd(cmd: Sequence[str], cwd: Path, log_name: str) -> None:
    """Run a command and write stdout/stderr to a log file."""
    with open(cwd / log_name, "w", encoding="utf-8") as fout:
        p = subprocess.run(cmd, cwd=str(cwd), stdout=fout, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed with code {p.returncode}: {' '.join(cmd)}. See {cwd / log_name}")


def run_lammps(infile: Path, cwd: Path, lammps_command: str, mpi_command: Optional[str] = None) -> None:
    if mpi_command is None:
        cmd = [lammps_command, "-in", infile.name]
    else:
        cmd = mpi_command.split() + [lammps_command, "-in", infile.name]
    run_cmd(cmd, cwd, infile.stem + ".screen")


def normalize_composition(comp: Sequence[float]) -> np.ndarray:
    comp = np.asarray(comp, dtype=float)
    if np.any(comp < 0):
        raise ValueError("composition_percent cannot contain negative values")
    s = comp.sum()
    if s <= 0:
        raise ValueError("composition_percent sum must be positive")
    return comp / s


def exact_counts(natoms: int, comp: Sequence[float]) -> np.ndarray:
    """Integer counts whose sum is natoms and fractions are as close as possible to comp."""
    frac = normalize_composition(comp)
    raw = frac * natoms
    counts = np.floor(raw).astype(int)
    remainder = natoms - counts.sum()
    order = np.argsort(raw - counts)[::-1]
    for i in order[:remainder]:
        counts[i] += 1
    return counts


def random_types_exact(natoms: int, comp: Sequence[float], rng: np.random.Generator, type_offset: int = 0) -> np.ndarray:
    counts = exact_counts(natoms, comp)
    types: List[int] = []
    for i, c in enumerate(counts):
        if c > 0:
            types.extend([type_offset + i + 1] * int(c))
    types = np.asarray(types, dtype=int)
    rng.shuffle(types)
    if len(types) != natoms:
        raise RuntimeError("Internal type generation error")
    return types


def write_lammps_data_atomic(
    filename: Path,
    box: Tuple[float, float, float, float, float, float],
    atom_ids: np.ndarray,
    atom_types: np.ndarray,
    positions: np.ndarray,
    natomtypes: int,
    tilt: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """Write a minimal atom_style atomic LAMMPS data file."""
    xlo, xhi, ylo, yhi, zlo, zhi = box
    xy, xz, yz = tilt
    with open(filename, "w", encoding="utf-8") as f:
        f.write("LAMMPS data file generated by run_mpea_screw_z_with_0K_props.py\n\n")
        f.write(f"{len(atom_ids)} atoms\n")
        f.write(f"{natomtypes} atom types\n\n")
        f.write(f"{xlo:.16g} {xhi:.16g} xlo xhi\n")
        f.write(f"{ylo:.16g} {yhi:.16g} ylo yhi\n")
        f.write(f"{zlo:.16g} {zhi:.16g} zlo zhi\n")
        if abs(xy) > 0 or abs(xz) > 0 or abs(yz) > 0:
            f.write(f"{xy:.16g} {xz:.16g} {yz:.16g} xy xz yz\n")
        f.write("\nAtoms # atomic\n\n")
        for i, t, r in zip(atom_ids, atom_types, positions):
            f.write(f"{int(i)} {int(t)} {r[0]:.16g} {r[1]:.16g} {r[2]:.16g}\n")


def make_random_bcc_data(
    filename: Path,
    a0: float,
    nx: int,
    ny: int,
    nz: int,
    comp: Sequence[float],
    seed: int,
    natomtypes: int,
) -> None:
    """Create a random BCC solid solution data file."""
    positions = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                positions.append((i * a0, j * a0, k * a0))
                positions.append(((i + 0.5) * a0, (j + 0.5) * a0, (k + 0.5) * a0))
    positions = np.asarray(positions, dtype=float)
    atom_ids = np.arange(1, len(positions) + 1, dtype=int)
    rng = np.random.default_rng(seed)
    atom_types = random_types_exact(len(positions), comp, rng, type_offset=0)
    box = (0.0, nx * a0, 0.0, ny * a0, 0.0, nz * a0)
    write_lammps_data_atomic(filename, box, atom_ids, atom_types, positions, natomtypes=natomtypes)


def pair_coeff_line(potential_file: Path, elements_for_types: Sequence[str]) -> str:
    return f"pair_coeff * * {potential_file.resolve()} " + " ".join(elements_for_types)


def parse_key_value_file(path: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return out


# ================================================================
# Stage 1: 0 K lattice constant
# ================================================================

def write_bulk_relax_input(workdir: Path, set_: Settings, potential_file: Path) -> Path:
    infile = workdir / "in.01_bulk_relax"
    pc = pair_coeff_line(potential_file, set_.elements)
    with open(infile, "w", encoding="utf-8") as f:
        f.write(f"""
clear
units metal
atom_style atomic
boundary p p p
read_data bulk_initial.data

pair_style eam/alloy
{pc}

neighbor 2.0 bin
neigh_modify delay 10 every 1 check yes

thermo 50
thermo_style custom step pe pxx pyy pzz pxy pxz pyz lx ly lz vol

fix boxrelax all box/relax iso 0.0 vmax 0.001
min_style cg
min_modify line quadratic
minimize {set_.etol} {set_.ftol_eVA} {set_.maxiter} {set_.maxeval}
unfix boxrelax

variable a0 equal lx/{set_.bulk_nx}
variable ecoh equal pe/atoms
print "a0 ${{a0}}" file bulk_0K_summary.txt
print "ecoh_eV_per_atom ${{ecoh}}" append bulk_0K_summary.txt
print "lx ${{lx}}" append bulk_0K_summary.txt
print "ly ${{ly}}" append bulk_0K_summary.txt
print "lz ${{lz}}" append bulk_0K_summary.txt
print "vol ${{vol}}" append bulk_0K_summary.txt

write_data bulk_0K_relaxed.data
write_dump all custom bulk_0K_relaxed.dump id type x y z modify sort id
""")
    return infile


def compute_0K_lattice_constant(workdir: Path, set_: Settings, potential_file: Path) -> Tuple[float, Dict[str, float]]:
    make_random_bcc_data(
        workdir / "bulk_initial.data",
        a0=set_.a0_guess_angstrom,
        nx=set_.bulk_nx,
        ny=set_.bulk_ny,
        nz=set_.bulk_nz,
        comp=set_.composition_percent,
        seed=set_.alloy_seed,
        natomtypes=len(set_.elements),
    )
    infile = write_bulk_relax_input(workdir, set_, potential_file)
    run_lammps(infile, workdir, set_.lammps_command, set_.mpi_command)
    summary = parse_key_value_file(workdir / "bulk_0K_summary.txt")
    if "a0" not in summary:
        raise RuntimeError("Could not parse a0 from bulk_0K_summary.txt")
    return summary["a0"], summary


# ================================================================
# Stage 2: finite-strain elastic constants
# ================================================================

def write_elastic_input(
    workdir: Path,
    set_: Settings,
    potential_file: Path,
    j: int,
    strain: float,
) -> Path:
    """j uses Voigt order: 0 xx, 1 yy, 2 zz, 3 yz, 4 xz, 5 xy."""
    infile = workdir / f"in.02_elastic_j{j+1}_{strain:+.6f}"
    pc = pair_coeff_line(potential_file, set_.elements)

    if j == 0:
        deform = f"change_box all x scale {1.0 + strain:.16g} remap units box"
    elif j == 1:
        deform = f"change_box all y scale {1.0 + strain:.16g} remap units box"
    elif j == 2:
        deform = f"change_box all z scale {1.0 + strain:.16g} remap units box"
    elif j == 3:
        deform = f"change_box all triclinic\nvariable d equal {strain:.16g}*lz\nchange_box all yz delta ${{d}} remap units box"
    elif j == 4:
        deform = f"change_box all triclinic\nvariable d equal {strain:.16g}*lz\nchange_box all xz delta ${{d}} remap units box"
    elif j == 5:
        deform = f"change_box all triclinic\nvariable d equal {strain:.16g}*ly\nchange_box all xy delta ${{d}} remap units box"
    else:
        raise ValueError("j must be 0..5")

    with open(infile, "w", encoding="utf-8") as f:
        f.write(f"""
clear
units metal
atom_style atomic
boundary p p p
read_data bulk_0K_relaxed.data

pair_style eam/alloy
{pc}

neighbor 2.0 bin
neigh_modify delay 10 every 1 check yes

{deform}

thermo 20
thermo_style custom step pe pxx pyy pzz pyz pxz pxy lx ly lz xy xz yz vol

min_style cg
min_modify line quadratic
minimize {set_.etol} {set_.ftol_eVA} {set_.maxiter} {set_.maxeval}

# LAMMPS pressure is positive in compression. Use sigma = -p.
# metal pressure unit: bar. 1 GPa = 10000 bar.
variable sxx equal -pxx/10000.0
variable syy equal -pyy/10000.0
variable szz equal -pzz/10000.0
variable syz equal -pyz/10000.0
variable sxz equal -pxz/10000.0
variable sxy equal -pxy/10000.0
print "{j} {strain:.16g} ${{sxx}} ${{syy}} ${{szz}} ${{syz}} ${{sxz}} ${{sxy}}" file elastic_j{j+1}_{strain:+.6f}.stress
""")
    return infile


def compute_elastic_constants(workdir: Path, set_: Settings, potential_file: Path) -> Tuple[np.ndarray, Dict[str, float]]:
    rows = []
    for j in range(6):
        for eps in set_.strain_values:
            infile = write_elastic_input(workdir, set_, potential_file, j, eps)
            run_lammps(infile, workdir, set_.lammps_command, set_.mpi_command)
            stress_file = workdir / f"elastic_j{j+1}_{eps:+.6f}.stress"
            vals = np.loadtxt(stress_file, ndmin=1)
            # vals = [j, eps, sxx, syy, szz, syz, sxz, sxy]
            rows.append(vals)

    rows = np.asarray(rows, dtype=float)
    C = np.zeros((6, 6), dtype=float)
    for j in range(6):
        sub = rows[rows[:, 0] == j]
        x = sub[:, 1]
        stresses = sub[:, 2:8]
        for i in range(6):
            # Fit sigma_i = C_ij * eps_j + intercept
            coeff = np.polyfit(x, stresses[:, i], 1)
            C[i, j] = coeff[0]

    Csym = 0.5 * (C + C.T)

    cubic = {
        "C11_GPa": float((Csym[0, 0] + Csym[1, 1] + Csym[2, 2]) / 3.0),
        "C12_GPa": float((Csym[0, 1] + Csym[0, 2] + Csym[1, 0] + Csym[1, 2] + Csym[2, 0] + Csym[2, 1]) / 6.0),
        "C44_GPa": float((Csym[3, 3] + Csym[4, 4] + Csym[5, 5]) / 3.0),
    }

    np.savetxt(workdir / "elastic_Cij_raw_GPa.txt", C, fmt="%18.10f")
    np.savetxt(workdir / "elastic_Cij_sym_GPa.txt", Csym, fmt="%18.10f")
    with open(workdir / "elastic_cubic_projection.json", "w", encoding="utf-8") as f:
        json.dump(cubic, f, indent=2)
    return Csym, cubic


# ================================================================
# Stage 3: atomman/iprPy potential and dislocation construction
# ================================================================

def make_atomman_eam_alloy_potential(potential_file: Path, elements: Sequence[str]):
    """Create an atomman LAMMPS Potential object for a local EAM/alloy file."""
    # atomman >= 1.3 delegates to the potentials package and accepts a potential_LAMMPS model.
    key_impl = str(uuid.uuid4())
    key_model = str(uuid.uuid4())
    model = {
        "potential-LAMMPS": {
            "key": key_impl,
            "id": "HfNbZrTiTa-local--LAMMPS--v1",
            "potential": {"key": key_model, "id": "HfNbZrTiTa-local"},
            "units": "metal",
            "atom_style": "atomic",
            "status": "active",
            "atom": [{"element": e} for e in elements],
            "pair_style": {"type": "eam/alloy"},
            "pair_coeff": {
                "term": [
                    {"file": potential_file.name},
                    {"symbols": True},
                ]
            },
        }
    }
    if lmp is None:
        raise RuntimeError("Could not import atomman.lammps")
    return lmp.Potential(model=model, pot_dir=str(potential_file.parent))


def make_bcc_unit_cell(a0_angstrom: float, symbol: str = "Zr") -> am.System:
    """Create a conventional BCC unit cell for atomman/iprPy."""
    box = am.Box.cubic(uc.set_in_units(a0_angstrom, "angstrom"))
    atoms = am.Atoms(
        atype=[1, 1],
        pos=uc.set_in_units(
            np.asarray([[0.0, 0.0, 0.0], [0.5 * a0_angstrom, 0.5 * a0_angstrom, 0.5 * a0_angstrom]]),
            "angstrom",
        ),
    )
    return am.System(atoms=atoms, box=box, scale=False, symbols=[symbol])


def locate_defect_dump(results: dict, workdir: Path) -> Path:
    candidates = []
    for key in ("dumpfile_defect", "dumpfile", "dumpfile_disl", "defect_dump"):
        if key in results:
            candidates.append(Path(str(results[key])))
    candidates.extend([Path("disl.dump"), Path("disl_relaxed.dump"), Path("relaxed.dump")])

    for c in candidates:
        if c.is_absolute() and c.exists():
            return c
        if (workdir / c).exists():
            return workdir / c
        if Path(c).exists():
            return Path(c)
    raise FileNotFoundError("Could not locate iprPy defect dump. Check printed results keys and file names.")


# ================================================================
# LAMMPS dump parser for randomizing dislocation species
# ================================================================

def read_lammps_custom_dump_last_frame(path: Path):
    """Read the last frame of a LAMMPS custom dump containing id type x y z."""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    item_indices = [i for i, line in enumerate(lines) if line.startswith("ITEM: TIMESTEP")]
    if not item_indices:
        raise ValueError(f"No ITEM: TIMESTEP found in {path}")
    start = item_indices[-1]

    i = start
    assert lines[i].startswith("ITEM: TIMESTEP")
    timestep = int(lines[i + 1].strip())
    i += 2
    assert lines[i].startswith("ITEM: NUMBER OF ATOMS")
    natoms = int(lines[i + 1].strip())
    i += 2
    assert lines[i].startswith("ITEM: BOX BOUNDS")
    box_header = lines[i].strip()
    triclinic = ("xy" in box_header and "xz" in box_header and "yz" in box_header)
    if triclinic:
        xlo_bound, xhi_bound, xy = map(float, lines[i + 1].split()[:3])
        ylo_bound, yhi_bound, xz = map(float, lines[i + 2].split()[:3])
        zlo_bound, zhi_bound, yz = map(float, lines[i + 3].split()[:3])
        # Convert LAMMPS bounds to true box bounds.
        xlo = xlo_bound - min(0.0, xy, xz, xy + xz)
        xhi = xhi_bound - max(0.0, xy, xz, xy + xz)
        ylo = ylo_bound - min(0.0, yz)
        yhi = yhi_bound - max(0.0, yz)
        zlo = zlo_bound
        zhi = zhi_bound
        tilt = (xy, xz, yz)
    else:
        xlo, xhi = map(float, lines[i + 1].split()[:2])
        ylo, yhi = map(float, lines[i + 2].split()[:2])
        zlo, zhi = map(float, lines[i + 3].split()[:2])
        tilt = (0.0, 0.0, 0.0)
    box = (xlo, xhi, ylo, yhi, zlo, zhi)
    i += 4

    assert lines[i].startswith("ITEM: ATOMS")
    cols = lines[i].strip().split()[2:]
    i += 1
    data = np.loadtxt(lines[i:i + natoms], ndmin=2)
    colmap = {c: k for k, c in enumerate(cols)}

    atom_ids = data[:, colmap["id"]].astype(int)
    atom_types = data[:, colmap["type"]].astype(int)

    def get_coord(names):
        for name in names:
            if name in colmap:
                return data[:, colmap[name]]
        raise KeyError(f"None of {names} found in dump columns {cols}")

    x = get_coord(["x", "xu", "xs"])
    y = get_coord(["y", "yu", "ys"])
    z = get_coord(["z", "zu", "zs"])
    positions = np.column_stack([x, y, z])

    order = np.argsort(atom_ids)
    return timestep, box, tilt, atom_ids[order], atom_types[order], positions[order]


def randomize_dislocation_dump_to_data(
    dump_path: Path,
    out_data: Path,
    comp: Sequence[float],
    seed: int,
    nelements: int,
) -> Dict[str, dict]:
    """Convert iprPy dislocation dump to a 2*nelements-type MPEA LAMMPS data file.

    Active atom types: 1..nelements.
    Boundary atom types: nelements+1..2*nelements.
    Boundary atoms are identified as all original types other than the minimum original type.
    For a mono-symbol iprPy dislocation this normally means active=1, boundary=2.
    """
    timestep, box, tilt, atom_ids, old_types, positions = read_lammps_custom_dump_last_frame(dump_path)
    min_old_type = int(old_types.min())
    active_mask = old_types == min_old_type
    boundary_mask = ~active_mask

    rng = np.random.default_rng(seed)
    new_types = np.zeros_like(old_types)
    new_types[active_mask] = random_types_exact(active_mask.sum(), comp, rng, type_offset=0)
    if boundary_mask.sum() > 0:
        new_types[boundary_mask] = random_types_exact(boundary_mask.sum(), comp, rng, type_offset=nelements)

    write_lammps_data_atomic(
        out_data,
        box=box,
        atom_ids=atom_ids,
        atom_types=new_types,
        positions=positions,
        natomtypes=2 * nelements,
        tilt=tilt,
    )

    def count_fraction(types: np.ndarray, offset: int):
        counts = np.array([(types == offset + i + 1).sum() for i in range(nelements)], dtype=int)
        frac = counts / counts.sum() if counts.sum() > 0 else np.zeros(nelements)
        return counts.tolist(), frac.tolist()

    acount, afrac = count_fraction(new_types[active_mask], 0)
    bcount, bfrac = count_fraction(new_types[boundary_mask], nelements) if boundary_mask.sum() > 0 else ([], [])
    summary = {
        "timestep": timestep,
        "natoms": int(len(atom_ids)),
        "active_atoms": int(active_mask.sum()),
        "boundary_atoms": int(boundary_mask.sum()),
        "active_counts": acount,
        "active_fractions": afrac,
        "boundary_counts": bcount,
        "boundary_fractions": bfrac,
    }
    with open(out_data.with_suffix(".composition.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def write_dislocation_mpea_min_input(workdir: Path, set_: Settings, potential_file: Path) -> Path:
    infile = workdir / "in.03_dislocation_mpea_min_stress"
    elements_twice = list(set_.elements) + list(set_.elements)
    pc = pair_coeff_line(potential_file, elements_twice)
    n = len(set_.elements)
    mobile_types = " ".join(str(i) for i in range(1, n + 1))
    boundary_types = " ".join(str(i) for i in range(n + 1, 2 * n + 1))
    with open(infile, "w", encoding="utf-8") as f:
        f.write(f"""
clear
units metal
atom_style atomic
boundary s s p
read_data disl_mpea_initial.data

pair_style eam/alloy
{pc}

neighbor 2.0 bin
neigh_modify delay 10 every 1 check yes

group mobile type {mobile_types}
group boundary type {boundary_types}
fix freeze boundary setforce 0.0 0.0 0.0

thermo 100
thermo_style custom step pe pxx pyy pzz pxy pxz pyz fmax fnorm

min_style cg
min_modify line quadratic
minimize {set_.etol} {set_.ftol_eVA} {set_.maxiter} {set_.maxeval}

# Per-atom virial stress tensor in LAMMPS order:
# c_s[1]=xx, c_s[2]=yy, c_s[3]=zz, c_s[4]=xy, c_s[5]=xz, c_s[6]=yz.
# Units are pressure*volume, i.e. bar*Angstrom^3 in metal units.
compute s all stress/atom NULL

dump d1 all custom 1 disl_mpea_min_stress.dump id type x y z c_s[1] c_s[2] c_s[3] c_s[4] c_s[5] c_s[6]
dump_modify d1 sort id
run 0
undump d1

write_data disl_mpea_minimized.data
write_dump all custom disl_mpea_minimized.dump id type x y z modify sort id
""")
    return infile


def run_dislocation_stage(workdir: Path, set_: Settings, potential_file: Path, a0: float, cubic: Dict[str, float]) -> dict:
    # Build atomman potential and monatomic BCC seed cell.
    potential = make_atomman_eam_alloy_potential(potential_file, set_.elements)
    # Choose a symbol that is present in the composition. For [0,0,50,15,35], this is Zr.
    comp = np.asarray(set_.composition_percent, dtype=float)
    base_symbol = set_.elements[int(np.argmax(comp))]
    ucell = make_bcc_unit_cell(a0, symbol=base_symbol)

    C = am.ElasticConstants(
        C11=uc.set_in_units(cubic["C11_GPa"], "GPa"),
        C12=uc.set_in_units(cubic["C12_GPa"], "GPa"),
        C44=uc.set_in_units(cubic["C44_GPa"], "GPa"),
    )

    # Keep the same crystallographic setup as the original script.
    burgers = 0.5 * np.array([1.0, 1.0, 1.0])
    xi_uvw = np.array([1.0, 1.0, 1.0])
    slip_hkl = np.array([-1.0, 0.0, 1.0])
    m = np.array([1.0, 0.0, 0.0])
    n = np.array([0.0, 1.0, 0.0])

    # Increase z thickness: choose N_line so z ~= x,y if not user specified.
    if set_.N_line is None:
        N_line = int(round(max(set_.x_mult * np.sqrt(6.0), set_.y_mult * np.sqrt(2.0)) / np.sqrt(3.0)))
    else:
        N_line = int(set_.N_line)

    amin = uc.set_in_units(set_.x_mult * np.sqrt(6.0) * a0, "angstrom")
    bmin = uc.set_in_units(set_.y_mult * np.sqrt(2.0) * a0, "angstrom")
    cmin = uc.set_in_units(float(N_line) * np.sqrt(3.0) * a0, "angstrom")

    print("\nDislocation target dimensions")
    print(f"a0 = {a0:.8f} Å")
    print(f"N_line = {N_line}")
    print(f"x length = {set_.x_mult}*sqrt(6)*a0 = {set_.x_mult*np.sqrt(6.0)*a0:.3f} Å")
    print(f"y length = {set_.y_mult}*sqrt(2)*a0 = {set_.y_mult*np.sqrt(2.0)*a0:.3f} Å")
    print(f"z length = {N_line}*sqrt(3)*a0 = {N_line*np.sqrt(3.0)*a0:.3f} Å")

    old_cwd = Path.cwd()
    os.chdir(workdir)
    try:
        results = dislocation_monopole(
            set_.lammps_command,
            ucell,
            potential,
            C,
            burgers,
            xi_uvw,
            slip_hkl,
            mpi_command=set_.mpi_command,
            m=m,
            n=n,
            amin=amin,
            bmin=bmin,
            cmin=cmin,
            shift=None,
            shiftscale=True,
            shiftindex=0,
            etol=set_.etol,
            ftol=uc.set_in_units(set_.ftol_eVA, "eV/angstrom"),
            maxiter=set_.maxiter,
            maxeval=set_.maxeval,
            dmax=uc.set_in_units(set_.dmax_angstrom, "angstrom"),
            annealtemp=set_.annealtemp,
            annealsteps=set_.annealsteps,
            randomseed=set_.iprpy_randomseed,
            boundaryshape=set_.boundaryshape,
            boundarywidth=uc.set_in_units(set_.boundarywidth_angstrom, "angstrom"),
            boundaryscale=set_.boundaryscale,
        )
    finally:
        os.chdir(old_cwd)

    with open(workdir / "iprpy_dislocation_results_keys.txt", "w", encoding="utf-8") as f:
        for key, value in results.items():
            f.write(f"{key}: {value}\n")

    defect_dump = locate_defect_dump(results, workdir)
    print(f"iprPy defect dump found: {defect_dump}")

    comp_summary = randomize_dislocation_dump_to_data(
        defect_dump,
        workdir / "disl_mpea_initial.data",
        comp=set_.composition_percent,
        seed=set_.alloy_seed,
        nelements=len(set_.elements),
    )
    print("MPEA dislocation composition summary:")
    print(json.dumps(comp_summary, indent=2))

    infile = write_dislocation_mpea_min_input(workdir, set_, potential_file)
    run_lammps(infile, workdir, set_.lammps_command, set_.mpi_command)
    return results


# ================================================================
# Main
# ================================================================

def main() -> None:
    workdir = Path(SET.workdir).resolve()
    ensure_dir(workdir)

    potential_file = Path(SET.potential_file).resolve()
    if not potential_file.exists():
        raise FileNotFoundError(
            f"Potential file not found: {potential_file}\n"
            "Set Settings.potential_file to the correct local path of HfNbZrTiTa.eam.alloy."
        )

    if len(SET.elements) != len(SET.composition_percent):
        raise ValueError("elements and composition_percent must have the same length")

    # Copy the potential into workdir for provenance, but still use the absolute path in LAMMPS input.
    try:
        shutil.copy2(potential_file, workdir / potential_file.name)
    except Exception:
        pass

    with open(workdir / "settings.json", "w", encoding="utf-8") as f:
        json.dump(SET.__dict__, f, indent=2, default=str)

    print("Elements:", SET.elements)
    print("Composition percent:", SET.composition_percent)
    print("Alloy seed:", SET.alloy_seed)

    if SET.run_0K_properties:
        a0, bulk_summary = compute_0K_lattice_constant(workdir, SET, potential_file)
        Csym, cubic = compute_elastic_constants(workdir, SET, potential_file)
    else:
        # Manual fallback if you want to skip stage 1.
        a0 = SET.a0_guess_angstrom
        cubic = {"C11_GPa": 150.0, "C12_GPa": 100.0, "C44_GPa": 40.0}
        bulk_summary = {"a0": a0}
        Csym = np.zeros((6, 6))

    print("\n0 K bulk summary:")
    print(json.dumps(bulk_summary, indent=2))
    print("\nCubic-projected elastic constants used for dislocation:")
    print(json.dumps(cubic, indent=2))

    if SET.run_dislocation:
        run_dislocation_stage(workdir, SET, potential_file, a0, cubic)

    print("\nDone.")
    print(f"Workdir: {workdir}")
    print("Important outputs:")
    print("  bulk_0K_relaxed.data")
    print("  elastic_Cij_sym_GPa.txt")
    print("  elastic_cubic_projection.json")
    print("  disl_mpea_minimized.data")
    print("  disl_mpea_min_stress.dump")


if __name__ == "__main__":
    main()
