import json
import numpy as np
import pandas as pd

import atomman as am
import atomman.unitconvert as uc

from calc_dislocation_monopole_crss_original_patch import crss

from pathlib import Path

pot_dir = Path("../potential").resolve()
pot_file = "Fe_Mishin2006.eam.alloy"

builder = am.build_lammps_potential(
    pair_style="eam/alloy",
    elements="Fe",
    symbols="Fe",
    paramfile=pot_file,
    units="metal",
    atom_style="atomic",
    id="local-Fe-Mishin2006",
    potid="local-Fe-Mishin2006"
)

potential = builder.potential()
potential.pot_dir = str(pot_dir)

print("potential units =", potential.units)
print("potential atom_style =", potential.atom_style)
print("potential pair_info:")
print(potential.pair_info(["Fe", "Fe"]))

# =========================
# 手动参数
# =========================
lammps_command = 'lmp_cpu_py'
mpi_command = 'mpirun -np 8'

# potential_id = '2006--Chamati-H--Fe--LAMMPS--ipr1'
system_file = 'disl.dump'
symbols = ('Fe', 'Fe')

# 原始 CRSS 定义：
# 位错线 z；主滑移面 xz；chi 绕 z 旋转。
chi_angle = 0.0

# 每步 5 MPa，300 步扫到 1.5 GPa
sigma = uc.set_in_units(0.005, 'GPa')
rss_steps = 200

tau_1 = uc.set_in_units(0.0, 'GPa')
tau_2 = uc.set_in_units(0.0, 'GPa')
press = uc.set_in_units(0.0, 'GPa')

# 暂用近似弹性常数；正式复现时应换成该 Fe 势函数的 0 K 弹性常数
C = am.ElasticConstants(
    C11=uc.set_in_units(243.0, 'GPa'),
    C12=uc.set_in_units(145.0, 'GPa'),
    C44=uc.set_in_units(116.0, 'GPa')
)

# potential = am.load_lammps_potential(id=potential_id, getfiles=True)
system = am.load('atom_dump', system_file, symbols=symbols)

print('system pbc =', system.pbc)
print('system natypes =', system.natypes)
print('system symbols =', symbols)
print(system.box)

# 对当前已经旋转好的 disl.dump，先不额外变换 C
axes = None

results = crss(
    lammps_command,
    system,
    potential,
    C,
    symbols=symbols,
    mpi_command=mpi_command,
    chi=chi_angle,
    sigma=sigma,
    tau_1=tau_1,
    tau_2=tau_2,
    press=press,
    rss_steps=rss_steps,
    axes=axes,
    etol=0.0,
    ftol=uc.set_in_units(1e-6, 'eV/angstrom'),
    maxiter=100000,
    maxeval=1000000
)

rss_GPa = uc.get_in_units(results['rss'], 'GPa')
E_eV = uc.get_in_units(results['E_total'], 'eV')

df = pd.DataFrame({
    'strain_step': results['strain_step'],
    'rss_GPa': rss_GPa,
    'E_total_eV': E_eV,
    'p_xx_GPa': uc.get_in_units(results['p_xx'], 'GPa'),
    'p_yy_GPa': uc.get_in_units(results['p_yy'], 'GPa'),
    'p_zz_GPa': uc.get_in_units(results['p_zz'], 'GPa'),
    'p_xy_GPa': uc.get_in_units(results['p_xy'], 'GPa'),
    'p_xz_GPa': uc.get_in_units(results['p_xz'], 'GPa'),
    'p_yz_GPa': uc.get_in_units(results['p_yz'], 'GPa'),
})

df.to_csv('crss_chi0_original_raw.csv', index=False)

relax_indices = results['relax_indices']
print('Saved crss_chi0_original_raw.csv')
print('relax_indices =', relax_indices[:20])

if len(relax_indices) > 0:
    i = int(relax_indices[0])
    print('First candidate relaxation event:')
    print(df.iloc[max(i-5, 0):i+6])
