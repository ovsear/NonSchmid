import numpy as np
import atomman as am
import atomman.unitconvert as uc

from iprPy.calculation.dislocation_monopole.dislocation_monopole import dislocation_monopole

# =========================
# 手动参数区
# =========================
lammps_command = 'lmp_cpu_py'
mpi_command = None

potential_id = '2006--Chamati-H--Fe--LAMMPS--ipr1'

# 位错线沿 z，因此 c 方向是周期方向，只需要较短；
# a、b 是横向非周期方向，需要足够大。
amin = uc.set_in_units(120.0, 'angstrom')
bmin = uc.set_in_units(120.0, 'angstrom')
cmin = uc.set_in_units(10.0, 'angstrom')

boundaryshape = 'cylinder'
boundarywidth = uc.set_in_units(10.0, 'angstrom')
boundaryscale = False

# 静态最小化
etol = 0.0
ftol = uc.set_in_units(1.0e-6, 'eV/angstrom')
maxiter = 100000
maxeval = 1000000
dmax = uc.set_in_units(0.01, 'angstrom')

annealtemp = 0.0
annealsteps = None
randomseed = None

# =========================
# 加载 Fe 势函数和 BCC 单胞
# =========================
potential = am.load_lammps_potential(id=potential_id, getfiles=True)
ucell = am.load('crystal', potential=potential, family='A2--W--bcc')

print('Loaded unit cell:')
print(ucell)

# =========================
# 弹性常数
# 先用近似值跑通；后续应换成该势函数自己的 0 K 弹性常数。
# =========================
C = am.ElasticConstants(
    C11=uc.set_in_units(243.0, 'GPa'),
    C12=uc.set_in_units(145.0, 'GPa'),
    C44=uc.set_in_units(116.0, 'GPa')
)

# =========================
# BCC 1/2<111> 螺位错
# =========================
burgers = 0.5 * np.array([1.0, 1.0, 1.0])
xi_uvw = np.array([1.0, 1.0, 1.0])

# 参考 {110} 滑移面，且 [111] 在该面内
slip_hkl = np.array([1.0, -1.0, 0.0])

# 关键：让位错线方向变成 z，滑移面变成 xz，法向变成 y
m = np.array([1.0, 0.0, 0.0])   # x
n = np.array([0.0, 1.0, 0.0])   # y

# 对 bcc screw，shiftindex 可能影响核心落点；
# 第一轮先用 0，后续可以扫描 0,1,2...
shift = None
shiftscale = True
shiftindex = 0

results = dislocation_monopole(
    lammps_command,
    ucell,
    potential,
    C,
    burgers,
    xi_uvw,
    slip_hkl,
    mpi_command=mpi_command,
    m=m,
    n=n,
    amin=amin,
    bmin=bmin,
    cmin=cmin,
    shift=shift,
    shiftscale=shiftscale,
    shiftindex=shiftindex,
    etol=etol,
    ftol=ftol,
    maxiter=maxiter,
    maxeval=maxeval,
    dmax=dmax,
    annealtemp=annealtemp,
    annealsteps=annealsteps,
    randomseed=randomseed,
    boundaryshape=boundaryshape,
    boundarywidth=boundarywidth,
    boundaryscale=boundaryscale
)

print('Results:')
for key, value in results.items():
    print(key, value)
