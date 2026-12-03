"""Slit with a shorter box along z and/or non-periodic z boundaries: accuracy and cost vs the cubic periodic reference.

Cases (each in its own process, the C library keeps one global grid):
  ref         cubic box L = 40 A, MAZE_Z_BC=pbc + slab correction (production setup)
  Lz, bc      box 40 x 40 x Lz, MAZE_Z_BC = pbc | dirichlet | neumann (slab correction on for pbc/dirichlet, off for neumann)
The slit (|z - Lz/2| < H, uniaxial eps_par/eps_perp, eps_out outside) and the ions are the same in every case: the
configuration is shifted by (Lz - 40)/2 along z, a whole number of grid planes.

Static check (one configuration, tol 1e-7):
  phi_t  = phi minus its xy-plane average (k != 0 part), compared on the planes inside the slit,
           rel_max = max|phi_t - phi_t_ref| / max|phi_t_ref|, rel_rms likewise with the RMS.
           The k = 0 part differs between boundary conditions by construction (tinfoil vs isolated), the slab correction
           restores it only in energies and forces, so it is tested through those:
  F      = electrostatic + slab-correction forces (fcs_elec + fcs_noel - fcs_noel without electrostatics is not available,
           so fcs_tot is compared; walls and ion-ion terms are identical in all cases): max |F - F_ref| / rms |F_ref|
  E      = V_elec + V_notelec (walls + ion-ion + slab correction): E - E_ref in kT
Timing: Verlet MD (no thermostat) at the production tolerance (tol 1e-5): mean wall time per step and multigrid cycles.

Usage: python3 zbox_compare.py [--model point|cav] [--eps-out 1] [--eps-perp 3.24] [--lz 20,24,30,40] [--steps 50]
                               [--threads 4] [--out results_dir]
Needs the library built in maze_poisson/libmaze_poisson.so. Writes <out>/summary.md (default out/, git-ignored; reference results in results/)."""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
A0 = 0.529177210903
KT_HA = 298.15 * 3.166811563e-6
L_REF, H_GRID, SLIT_H = 40.0, 0.5, 5.025
EPS_PAR = 86.4
RADII = (1.5, 3.0)
WALL_S0 = '1.914,4.684'
LJ = {('P', 'P'): 3.32, ('P', 'M'): 5.41, ('M', 'M'): 7.07}


def make_config(seed=7, n_pair=10):
    """10 Na + 10 Cl in the 40 x 40 slit centred at z = 20 A, no pair closer than 0.95 sigma_WCA (Angstrom)."""
    rng = np.random.default_rng(seed)
    pos, typ = [], []
    for t in ['P'] * n_pair + ['M'] * n_pair:
        dzmax = 2.0 if t == 'P' else 0.3
        while True:
            r = np.array([rng.uniform(0, L_REF), rng.uniform(0, L_REF), 20.0 + rng.uniform(-dzmax, dzmax)])
            ok = True
            for q, u in zip(pos, typ):
                d = r - q; d[:2] -= L_REF * np.round(d[:2] / L_REF)
                if np.linalg.norm(d) < 0.95 * LJ[tuple(sorted((t, u), key='PM'.index))]:
                    ok = False; break
            if ok:
                pos.append(r); typ.append(t); break
    return np.array(pos), typ


def run_case(a):
    """Child process: one box / boundary condition."""
    os.environ.update({
        'MAZE_EPS_PERP': str(a.eps_perp), 'MAZE_EPS_OUT': str(a.eps_out), 'MAZE_ST_WALL': '1', 'MAZE_MG_SEMI': '1',
        'MAZE_LJ_WCA': '1', 'MAZE_WALL_1004': '0.0937,0.0937', 'MAZE_WALL_1004_REP': '1',
        'MAZE_WALL': f'{a.lz / 2},{SLIT_H},{WALL_S0}', 'MAZE_Z_BC': a.bc,
        'MAZE_SLAB_CORR': '1', 'OMP_NUM_THREADS': str(a.threads)})
    if a.model == 'point':
        os.environ['MAZE_NO_CAVITY'] = '1'
    sys.path.insert(0, REPO)
    from maze_poisson.myio.input.dct import initialize_from_dict   # import order as in the run drivers (avoids a circular import)
    from maze_poisson.solver import SolverMD
    from maze_poisson.c_api import capi

    wd = os.path.join(a.out, 'work_' + a.tag); os.makedirs(wd, exist_ok=True)
    pos, typ = make_config()
    pos[:, 2] += (a.lz - L_REF) / 2
    with open(f'{wd}/start.csv', 'w') as f:
        f.write('type,x,y,z,vx,vy,vz\n')
        rng = np.random.default_rng(11)
        for t, r in zip(typ, pos):
            v = rng.normal(0, 1e-4, 3)
            f.write(f'{t},{r[0]:.6f},{r[1]:.6f},{r[2]:.6f},{v[0]:.10e},{v[1]:.10e},{v[2]:.10e}\n')
    with open(f'{wd}/species.csv', 'w') as f:
        f.write(f'type,charge,mass,radius\nP,1.0,22.99,{RADII[0]}\nM,-1.0,35.45,{RADII[1]}\n')
    with open(f'{wd}/lj.csv', 'w') as f:
        f.write('type1,type2,sigma,epsilon\n' + ''.join(f'{p},{q},{s},{0.1553 * 4.184}\n' for (p, q), s in LJ.items()))
    N = int(round(L_REF / H_GRID))
    gs = dict(N=N, N_p=len(typ), L_ang=L_REF, L_z_ang=a.lz, eps_s=EPS_PAR, eps_int=1.0, N_typs=2,
              particles_file=f'{wd}/species.csv', input_file=f'{wd}/start.csv', I=0.0, w_ang=0.0)
    md = dict(N_steps=a.steps, T=298.15, dt_fs=2.0, potential='LJ', potential_params_file=f'{wd}/lj.csv',
              integrator='VERLET', thermostat=False, method='MAZE-MULTIGRID', tol=1e-7, poisson_boltzmann=True,
              eps_map='SPHERE', pb_force='STRESS_TENSOR', stress_tensor_bc='PBC', probe_radius_ang=0.0)
    out = dict(path=f'{wd}/', print_energy=False, print_solute=False, print_temperature=False, stride=10**9, format='csv')
    if a.phase == 'md':
        md['tol'] = 1e-5   # production tolerance for the timing
    g, o, m = initialize_from_dict({'grid_setting': gs, 'md_variables': md, 'output_settings': out})
    s = SolverMD(g, m, o)
    capi.solver_initialize(); s.initialize_str_maps(); s.initialize_grid(); s.initialize_particles(); s.initialize_integrator()
    nz = s.N_z
    if a.phase == 'md':   # MPI cannot be re-initialised in one process: static and MD parts run in separate processes
        s.initialize_md()
        ts, its = [], []
        for _ in range(a.steps):
            t0 = time.perf_counter(); s.md_loop_iter(); ts.append(time.perf_counter() - t0); its.append(s.n_iters)
        p_end = np.empty((len(typ), 3)); capi.get_pos(p_end)
        p_end *= A0   # bohr -> A
        p_end[:, 2] -= (a.lz - L_REF) / 2
        json.dump(dict(t_step=float(np.median(ts)), t_step_mean=float(np.mean(ts)), mg_cycles=float(np.mean(its)),
                       pos_end=p_end.tolist()), open(f'{a.out}/{a.tag}_md.json', 'w'))
        return
    # ---- static solve at tol 1e-7 ----
    t0 = time.perf_counter()
    s.update_charges(); s.update_eps_k2(); s.initialize_field()
    t_init = time.perf_counter() - t0
    s.compute_forces()
    phi = np.empty((N, N, nz)); capi.get_field(phi)
    F = np.empty((len(typ), 3)); capi.get_fcs_tot(F); F = F.ravel()
    E = capi.get_energy_elec() + s.potential_notelec
    zc = a.lz / 2; k = np.arange(nz) * H_GRID
    sl = np.abs(k - zc) <= SLIT_H + 1e-9
    phit = phi[:, :, sl] - phi[:, :, sl].mean(axis=(0, 1), keepdims=True)
    np.save(f'{wd}/phit.npy', phit)
    json.dump(dict(tag=a.tag, lz=a.lz, bc=a.bc, nz=nz, points=N * N * nz, t_init=t_init, F=F.tolist(), E=E),
              open(f'{a.out}/{a.tag}_static.json', 'w'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='point'); ap.add_argument('--eps-out', type=float, default=1.0)
    ap.add_argument('--eps-perp', type=float, default=3.24); ap.add_argument('--lz', default='20,24,30,40')
    ap.add_argument('--steps', type=int, default=50); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    ap.add_argument('--case', action='store_true'); ap.add_argument('--bc', default='pbc')
    ap.add_argument('--tag', default=''); ap.add_argument('--lz1', type=float, default=40.0); ap.add_argument('--phase', default='static')
    a = ap.parse_args()
    if a.case:
        a.lz = a.lz1; run_case(a); return
    os.makedirs(a.out, exist_ok=True)
    cases = [('ref', 40.0, 'pbc')]
    for lz in sorted({float(x) for x in a.lz.split(',')}, reverse=True):
        for bc in ('pbc', 'dirichlet', 'neumann'):
            if (lz, bc) != (40.0, 'pbc'):
                cases.append((f'Lz{lz:g}_{bc}', lz, bc))
    for tag, lz, bc in cases:
        for phase in ('static', 'md'):
            print(f'running {tag} ({phase}) ...', flush=True)
            cmd = [sys.executable, os.path.abspath(__file__), '--case', '--phase', phase, '--tag', tag, '--lz1', str(lz),
                   '--bc', bc, '--model', a.model, '--eps-out', str(a.eps_out), '--eps-perp', str(a.eps_perp),
                   '--steps', str(a.steps), '--threads', str(a.threads), '--out', a.out]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(f'{a.out}/{tag}_{phase}.json'):
                print(r.stdout[-2000:], r.stderr[-3000:]); sys.exit(f'case {tag} ({phase}) failed')
    R = {t: {**json.load(open(f'{a.out}/{t}_static.json')), **json.load(open(f'{a.out}/{t}_md.json'))} for t, _, _ in cases}
    ref = R['ref']; Fr = np.array(ref['F']); phr = np.load(f'{a.out}/work_ref/phit.npy')
    Pr = np.array(ref['pos_end'])
    rows = []
    for t, lz, bc in cases:
        r = R[t]; F = np.array(r['F']); ph = np.load(f'{a.out}/work_{t}/phit.npy')
        dph = ph - phr
        dpos = Pr - np.array(r['pos_end']); dpos[:, :2] -= L_REF * np.round(dpos[:, :2] / L_REF)
        rows.append([t, f"{lz:g}", bc, f"{r['nz']}", f"{r['points'] / 1e3:.0f}k",
                     f"{np.abs(dph).max() / np.abs(phr).max():.1e}", f"{np.sqrt((dph ** 2).mean() / (phr ** 2).mean()):.1e}",
                     f"{np.abs(F - Fr).max() / np.sqrt((Fr ** 2).mean()):.1e}", f"{(r['E'] - ref['E']) / KT_HA:+.1e}",
                     f"{np.abs(dpos).max():.1e}",
                     f"{r['t_init']:.2f}", f"{1e3 * r['t_step']:.0f}", f"{r['mg_cycles']:.1f}", f"{ref['t_step'] / r['t_step']:.2f}x"])
    head = ['case', 'Lz [A]', 'z BC', 'nz', 'nodes', 'phi_t rel max', 'phi_t rel rms', 'F max/rms', 'dE [kT]',
            f"|dr| after {a.steps} steps [A]", 'init solve [s]', 'step [ms]', 'MG cycles/step', 'speed-up']
    md = [f"# z-box comparison: model {a.model}, eps_perp {a.eps_perp}, eps_par {EPS_PAR}, eps_out {a.eps_out}, slit H {SLIT_H} A, "
          f"h {H_GRID} A, {a.threads} threads\n", 'Reference: cubic 40 A box, periodic z + slab correction. '
          'phi_t = phi minus its xy-plane mean, on the planes inside the slit. Step time = median over the MD steps (tol 1e-5).\n',
          '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(x) + ' |' for x in rows]
    open(f'{a.out}/summary.md', 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
