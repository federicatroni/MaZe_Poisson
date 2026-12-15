"""Checks of the rectangular box Lx x Ly x Lz (ny != nx, same h) on the slit setup of tests/slit_zbox (point ions and cavities,
uniaxial slab eps_par 86.4 / eps_perp 3.24, eps_out 1, WCA ion-ion, Steele 10-4 repulsive walls, ST forces, semi-coarsening MG).

  regress    the square / cubic code path is unchanged: library under test vs a reference library (--ref-repo, e.g. the
             previous commit), boxes 40 x 40 x 40 and 40 x 40 x 20: static forces and energy, and positions after --steps
             Verlet steps.
  replicate  periodicity along y (and x): box Lx x 2Ly with the configuration repeated along y must give the same force on
             each copy and twice the energy of the box Lx x Ly (same for 2Lx x Ly). Exact up to the solver tolerance.
  transpose  x <-> y symmetry of a non-square box: configuration in 44 x 48 vs the transposed configuration in 48 x 44.
  fd         electrostatic force = -dU_elec/dr in a 44 x 48 x 24 box (ny, nz != n), z BCs --fd-bc: a few ions are moved by
             +-h along x, y, z (whole grid steps: the grid sees the same relative position) and F_elec is compared with
             -(U+ - U-)/2h. With q.E finite differences (central stencil over +-h) this is the discrete identity the forces
             satisfy (conservative scheme), not the continuum derivative; walls and WCA are left out (steep on a 0.5 A step).
             Along x and y it holds to ~1e-12; along z the slab breaks translation invariance and it holds to O(h^2) (~1e-4).

--force st (default): stress-tensor forces, CIC (cavity and point ions). --force qe: q.E finite-difference forces with
cubic B-splines (pb_force PB_ROUX, cas SPL_CUBIC, w = 0): point ions only.

Every case runs in its own process (the C library keeps one global grid). Static solves at tol 1e-9.
Usage: python3 xybox_check.py [--ref-repo DIR] [--model point,cav] [--force st|qe] [--tests ...] [--steps 30] [--threads 2] [--out DIR]
Needs maze_poisson/libmaze_poisson.so built from library/ (and the same in --ref-repo for 'regress')."""
import argparse, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
A0 = 0.529177210903
KT_HA = 298.15 * 3.166811563e-6
H_GRID, SLIT_H, EPS_PAR, EPS_PERP = 0.5, 5.025, 86.4, 3.24
RADII = (1.5, 3.0)
WALL_S0 = '1.914,4.684'
LJ = {('P', 'P'): 3.32, ('P', 'M'): 5.41, ('M', 'M'): 7.07}


def make_config(lx, ly, seed=7, n_pair=10):
    """n_pair Na + n_pair Cl in the slit (centre z = 0 here), no pair closer than 0.95 sigma_WCA (A)."""
    rng = np.random.default_rng(seed)
    pos, typ = [], []
    for t in ['P'] * n_pair + ['M'] * n_pair:
        dzmax = 2.0 if t == 'P' else 0.3
        while True:
            r = np.array([rng.uniform(0, lx), rng.uniform(0, ly), rng.uniform(-dzmax, dzmax)])
            ok = True
            for q, u in zip(pos, typ):
                d = r - q; d[0] -= lx * np.round(d[0] / lx); d[1] -= ly * np.round(d[1] / ly)
                if np.linalg.norm(d) < 0.95 * LJ[tuple(sorted((t, u), key='PM'.index))]:
                    ok = False; break
            if ok:
                pos.append(r); typ.append(t); break
    return np.array(pos), typ


def child(a):
    os.environ.update({
        'MAZE_EPS_PERP': str(EPS_PERP), 'MAZE_EPS_OUT': '1.0', 'MAZE_ST_WALL': '1', 'MAZE_MG_SEMI': '1',
        'MAZE_LJ_WCA': '1', 'MAZE_WALL_1004': '0.0937,0.0937', 'MAZE_WALL_1004_REP': '1',
        'MAZE_WALL': f'{a.lz / 2},{SLIT_H},{WALL_S0}', 'MAZE_Z_BC': a.bc, 'MAZE_SLAB_CORR': '1',
        'OMP_NUM_THREADS': str(a.threads)})
    if a.model == 'point':
        os.environ['MAZE_NO_CAVITY'] = '1'
    sys.path.insert(0, a.repo)
    from maze_poisson.myio.input.dct import initialize_from_dict
    from maze_poisson.solver import SolverMD
    from maze_poisson.c_api import capi
    cfg = np.load(a.config)
    pos, typ = cfg['pos'].copy(), [str(t) for t in cfg['types']]
    pos[:, 2] += a.lz / 2
    wd = os.path.join(a.out, 'work_' + a.tag); os.makedirs(wd, exist_ok=True)
    with open(f'{wd}/start.csv', 'w') as f:
        f.write('type,x,y,z,vx,vy,vz\n')
        for t, r, v in zip(typ, pos, cfg['vel']):
            f.write(f'{t},{r[0]:.10f},{r[1]:.10f},{r[2]:.10f},{v[0]:.12e},{v[1]:.12e},{v[2]:.12e}\n')
    with open(f'{wd}/species.csv', 'w') as f:
        f.write(f'type,charge,mass,radius\nP,1.0,22.99,{RADII[0]}\nM,-1.0,35.45,{RADII[1]}\n')
    with open(f'{wd}/lj.csv', 'w') as f:
        f.write('type1,type2,sigma,epsilon\n' + ''.join(f'{p},{q},{s},{0.1553 * 4.184}\n' for (p, q), s in LJ.items()))
    gs = dict(N=int(round(a.lx / H_GRID)), N_p=len(typ), L_ang=a.lx, L_z_ang=a.lz, eps_s=EPS_PAR, eps_int=1.0, N_typs=2,
              particles_file=f'{wd}/species.csv', input_file=f'{wd}/start.csv', I=0.0, w_ang=0.0,
              cas='SPL_CUBIC' if a.force == 'qe' else 'CIC')
    if a.ly != a.lx:
        gs['L_y_ang'] = a.ly
    md = dict(N_steps=a.steps, T=298.15, dt_fs=2.0, potential='LJ', potential_params_file=f'{wd}/lj.csv',
              integrator='VERLET', thermostat=False, method='MAZE-MULTIGRID', tol=1e-9 if a.phase == 'static' else 1e-7,
              poisson_boltzmann=True, eps_map='SPHERE', pb_force='PB_ROUX' if a.force == 'qe' else 'STRESS_TENSOR', stress_tensor_bc='PBC',
              probe_radius_ang=0.0)
    out = dict(path=f'{wd}/', print_energy=False, print_solute=False, print_temperature=False, stride=10**9, format='csv')
    g, o, m = initialize_from_dict({'grid_setting': gs, 'md_variables': md, 'output_settings': out})
    s = SolverMD(g, m, o)
    capi.solver_initialize(); s.initialize_str_maps(); s.initialize_grid(); s.initialize_particles(); s.initialize_integrator()
    res = dict(tag=a.tag)
    if a.phase == 'static':
        s.update_charges(); s.update_eps_k2(); s.initialize_field(); s.compute_forces()
        F = np.empty((len(typ), 3)); capi.get_fcs_tot(F); Fe = np.empty((len(typ), 3)); capi.get_fcs_elec(Fe)
        res.update(F=F.tolist(), E=capi.get_energy_elec() + s.potential_notelec, Fe=Fe.tolist(), Ee=capi.get_energy_elec())
    else:
        s.initialize_md()
        for _ in range(a.steps):
            s.md_loop_iter()
        p = np.empty((len(typ), 3)); capi.get_pos(p)
        res.update(pos=(p * A0).tolist())
    json.dump(res, open(f'{a.out}/{a.tag}_{a.phase}.json', 'w'))


def run(args, tag, cfg, lx, ly, lz, model, phase, repo=REPO, bc='pbc'):
    np.savez(f'{args.out}/{tag}_cfg.npz', **cfg)
    cmd = [sys.executable, os.path.abspath(__file__), '--child', '--repo', repo, '--config', f'{args.out}/{tag}_cfg.npz',
           '--tag', tag, '--lx', str(lx), '--ly', str(ly), '--lz', str(lz), '--model', model, '--phase', phase,
           '--steps', str(args.steps), '--threads', str(args.threads), '--out', args.out, '--bc', bc, '--force', args.force]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit(f'case {tag} failed')
    return json.load(open(f'{args.out}/{tag}_{phase}.json'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--child', action='store_true'); ap.add_argument('--repo', default=REPO); ap.add_argument('--config')
    ap.add_argument('--tag'); ap.add_argument('--lx', type=float); ap.add_argument('--ly', type=float); ap.add_argument('--lz', type=float)
    ap.add_argument('--phase', default='static'); ap.add_argument('--bc', default='pbc')
    ap.add_argument('--model', default='point,cav'); ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    ap.add_argument('--ref-repo', default=None); ap.add_argument('--tests', default='regress,replicate,transpose')
    ap.add_argument('--force', default='st', choices=('st', 'qe')); ap.add_argument('--fd-ions', type=int, default=4); ap.add_argument('--fd-bc', default='neumann,robin,pbc')
    a = ap.parse_args()
    if a.child:
        return child(a)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(3)
    if a.force == 'qe' and 'cav' in a.model.split(','):
        raise SystemExit('--force qe: point ions only (--model point)')
    ftag = '' if a.force == 'st' else '_qe'
    lines = [f'# Rectangular box checks ({", ".join(a.model.split(","))}, forces {a.force}), static tol 1e-9; |dF| in units of rms(F); dE in kT\n']
    summary = {}
    for model in a.model.split(','):
        if 'regress' in a.tests and a.ref_repo:
            for lz in ((40.0, 20.0) if a.force == 'st' else (40.0,)):
                p, t = make_config(40.0, 40.0)
                cfg = dict(pos=p, types=np.array(t), vel=rng.normal(0, 1e-4, p.shape))
                for ph in ('static', 'md'):
                    new = run(a, f'reg{ftag}_{model}_{lz:g}_new', cfg, 40, 40, lz, model, ph)
                    ref = run(a, f'reg{ftag}_{model}_{lz:g}_ref', cfg, 40, 40, lz, model, ph, repo=a.ref_repo)
                    if ph == 'static':
                        F1, F0 = np.array(new['F']), np.array(ref['F'])
                        d = dict(dF=float(np.abs(F1 - F0).max() / np.sqrt((F0 ** 2).mean())), dE=(new['E'] - ref['E']) / KT_HA)
                    else:
                        d = dict(dpos_A=float(np.abs(np.array(new['pos']) - np.array(ref['pos'])).max()))
                    summary[f'regress {model} 40x40x{lz:g} {ph}'] = d
        if 'replicate' in a.tests:
            for ax, (lx, ly) in (('y', (40.0, 40.0)), ('x', (40.0, 40.0))):
                p, t = make_config(lx, ly, seed=11)
                cfg1 = dict(pos=p, types=np.array(t), vel=np.zeros_like(p))
                sh = np.array([0.0, ly, 0.0]) if ax == 'y' else np.array([lx, 0.0, 0.0])
                cfg2 = dict(pos=np.vstack([p, p + sh]), types=np.array(t + t), vel=np.zeros((2 * len(p), 3)))
                one = run(a, f'rep{ftag}_{model}_{ax}_1', cfg1, lx, ly, 20.0, model, 'static')
                big = (lx, 2 * ly) if ax == 'y' else (2 * lx, ly)
                two = run(a, f'rep{ftag}_{model}_{ax}_2', cfg2, big[0], big[1], 20.0, model, 'static')
                F1, F2 = np.array(one['F']), np.array(two['F']); n = len(F1); rms = np.sqrt((F1 ** 2).mean())
                summary[f'replicate {model} {lx:g}x{ly:g} -> {big[0]:g}x{big[1]:g} (along {ax})'] = dict(
                    dF_copy1=float(np.abs(F2[:n] - F1).max() / rms), dF_copy2=float(np.abs(F2[n:] - F1).max() / rms),
                    dE=(two['E'] - 2 * one['E']) / KT_HA)
        if 'transpose' in a.tests:
            lx, ly = 44.0, 48.0
            p, t = make_config(lx, ly, seed=5)
            v = rng.normal(0, 3e-4, p.shape)   # bohr/au: ions cross the box faces within the MD check
            cfg = dict(pos=p, types=np.array(t), vel=v)
            pt = p[:, [1, 0, 2]].copy()
            cfgT = dict(pos=pt, types=np.array(t), vel=v[:, [1, 0, 2]].copy())
            r1 = run(a, f'tr{ftag}_{model}_a', cfg, lx, ly, 20.0, model, 'static')
            r2 = run(a, f'tr{ftag}_{model}_b', cfgT, ly, lx, 20.0, model, 'static')
            F1, F2 = np.array(r1['F']), np.array(r2['F'])[:, [1, 0, 2]]
            summary[f'transpose {model} 44x48 vs 48x44'] = dict(dF=float(np.abs(F2 - F1).max() / np.sqrt((F1 ** 2).mean())),
                                                               dE=(r2['E'] - r1['E']) / KT_HA)
            m1 = run(a, f'tr{ftag}_{model}_a', cfg, lx, ly, 20.0, model, 'md')
            m2 = run(a, f'tr{ftag}_{model}_b', cfgT, ly, lx, 20.0, model, 'md')
            P1, P2 = np.array(m1['pos']), np.array(m2['pos'])[:, [1, 0, 2]]
            dP = P2 - P1; dP[:, 0] -= lx * np.round(dP[:, 0] / lx); dP[:, 1] -= ly * np.round(dP[:, 1] / ly)
            disp = np.array(m1['pos']) - p; disp[:, 2] -= 20.0 / 2
            summary[f'transpose {model} 44x48 vs 48x44, {a.steps} Verlet steps'] = dict(
                dpos_A=float(np.abs(dP).max()), max_disp_A=float(np.abs(disp).max()))
        if 'fd' in a.tests:
            lx, ly, lz = 44.0, 48.0, 24.0
            p, t = make_config(lx, ly, seed=9)
            cfg = dict(pos=p, types=np.array(t), vel=np.zeros_like(p))
            for bc in a.fd_bc.split(','):
                r0 = run(a, f'fd{ftag}_{model}_{bc}_0', cfg, lx, ly, lz, model, 'static', bc=bc)
                F0 = np.array(r0['Fe']); rms = np.sqrt((F0 ** 2).mean()); err2 = []
                for ion in list(range(0, len(p), max(1, len(p) // a.fd_ions)))[:a.fd_ions]:
                    for k in range(3):
                        U = {}
                        for m in (1, -1):
                            q = p.copy(); q[ion, k] += m * H_GRID
                            U[m] = run(a, f'fd{ftag}_{model}_{bc}_{ion}{k}{m}', dict(cfg, pos=q), lx, ly, lz, model, 'static', bc=bc)['Ee']
                        d = H_GRID / A0
                        f2 = -(U[1] - U[-1]) / (2 * d)
                        err2.append(abs(f2 - F0[ion, k]) / rms)
                summary[f'fd {model} {bc} 44x48x24 (88 x 96 x 48), F_elec vs -(U+ - U-)/2h, {a.fd_ions} ions x 3 axes'] = dict(
                    max_dF=max(err2), median_dF=float(np.median(err2)))
    for k, v in summary.items():
        lines.append(f'- {k}: ' + ', '.join(f'{q} = {x:.2e}' for q, x in v.items()))
    open(f'{a.out}/summary.md', 'w').write('\n'.join(lines) + '\n')
    json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
