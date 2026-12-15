"""Slit with a shorter box along z and/or non-periodic z boundaries: accuracy and cost.

Cases (each in its own process, the C library keeps one global grid):
  Lz, bc      box 40 x 40 x Lz, MAZE_Z_BC = pbc | dirichlet | neumann | robin (slab correction skipped for neumann)
  reference   accuracy: the tallest box (--ref-lz, default 80 A) with --ref-bc (default neumann); the other two boundary
              conditions at that Lz show how converged the reference is.
  baseline    speed-up: the production setup, cubic 40 A box, periodic z + slab correction.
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

Usage: python3 zbox_compare.py [--model point|cav] [--eps-out 1] [--eps-perp 3.24] [--lz 12,20,24,30,40] [--ref-lz 80] [--ref-bc neumann]
                               [--bcs pbc,dirichlet,neumann,robin] [--reuse] [--steps 50]
                               [--threads 4] [--out results_dir]
Needs the library built in maze_poisson/libmaze_poisson.so. Writes <out>/summary.md (default out/, git-ignored; reference results in results/)."""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
A0 = 0.529177210903
KT_HA = 298.15 * 3.166811563e-6
L_REF, H_GRID, SLIT_H = 40.0, 0.5, 5.025
LY = L_REF   # [xy-box] box side along y (L_REF = Lx); set by --lx/--ly/--h


def set_box(a):
    global L_REF, LY, H_GRID
    L_REF, LY, H_GRID = a.lx, (a.ly if a.ly else a.lx), a.h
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
            r = np.array([rng.uniform(0, L_REF), rng.uniform(0, LY), L_REF / 2 + rng.uniform(-dzmax, dzmax)])
            ok = True
            for q, u in zip(pos, typ):
                d = r - q; box = np.array([L_REF, LY]); d[:2] -= box * np.round(d[:2] / box)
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
    if a.frames:   # frames of a trajectory: pos [nf, n_p, 3] in A (40 A box, slit at z = 20 A), types 'P'/'M'
        fr = np.load(a.frames); frames = fr['pos'].copy(); typ = [str(t) for t in fr['types']]
        frames[:, :, :2] %= np.array([L_REF, LY])
        frames[:, :, 2] += a.lz / 2 - a.frames_zc   # slit centre of the frames -> Lz / 2 (whole grid planes)
        pos = frames[0].copy()
    else:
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
    gs = dict(N=N, N_p=len(typ), L_ang=L_REF, L_z_ang=a.lz, L_y_ang=LY, eps_s=EPS_PAR, eps_int=1.0, N_typs=2,
              particles_file=f'{wd}/species.csv', input_file=f'{wd}/start.csv', I=0.0, w_ang=0.0,
              cas='SPL_CUBIC' if a.force == 'qe' else 'CIC')
    md = dict(N_steps=a.steps, T=298.15, dt_fs=2.0, potential='LJ', potential_params_file=f'{wd}/lj.csv',
              integrator='VERLET', thermostat=False, method='MAZE-MULTIGRID', tol=1e-7, poisson_boltzmann=True,
              eps_map='SPHERE', pb_force='PB_ROUX' if a.force == 'qe' else 'STRESS_TENSOR',
              stress_tensor_bc='PBC', probe_radius_ang=0.0)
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
    zc = a.lz / 2; k = np.arange(nz) * H_GRID
    sl = np.abs(k - zc) <= SLIT_H + 1e-9
    if a.frames:   # ---- static solve at tol 1e-7 on every frame ----
        Ft, Fe, Es, PH = [], [], [], []
        for x in frames:
            capi.solver_set_pos(np.ascontiguousarray(x / A0))
            s.update_charges(); s.update_eps_k2(); s.initialize_field(); s.compute_forces()
            f = np.empty((len(typ), 3)); capi.get_fcs_tot(f); Ft.append(f)
            f = np.empty((len(typ), 3)); capi.get_fcs_elec(f); Fe.append(f)
            Es.append(capi.get_energy_elec() + s.potential_notelec)
            phi = np.empty((N, int(round(LY / H_GRID)), nz)); capi.get_field(phi)
            PH.append((phi[:, :, sl] - phi[:, :, sl].mean(axis=(0, 1), keepdims=True)).astype(np.float32))
        np.savez(f'{wd}/frames_out.npz', F_tot=np.array(Ft), F_elec=np.array(Fe), E=np.array(Es), phit=np.array(PH))
        json.dump(dict(tag=a.tag, lz=a.lz, bc=a.bc, nz=nz, points=N * N * nz, n_frames=len(frames)),
                  open(f'{a.out}/{a.tag}_static.json', 'w'))
        return
    # ---- static solve at tol 1e-7 ----
    t0 = time.perf_counter()
    s.update_charges(); s.update_eps_k2(); s.initialize_field()
    t_init = time.perf_counter() - t0
    s.compute_forces()
    phi = np.empty((N, int(round(LY / H_GRID)), nz)); capi.get_field(phi)
    F = np.empty((len(typ), 3)); capi.get_fcs_tot(F); F = F.ravel()
    E = capi.get_energy_elec() + s.potential_notelec
    phit = phi[:, :, sl] - phi[:, :, sl].mean(axis=(0, 1), keepdims=True)
    np.save(f'{wd}/phit.npy', phit)
    json.dump(dict(tag=a.tag, lz=a.lz, bc=a.bc, nz=nz, points=N * N * nz, t_init=t_init, F=F.tolist(), E=E),
              open(f'{a.out}/{a.tag}_static.json', 'w'))


def frames_summary(a, cases, rtag):
    """Per frame: e_tot = max|F - F_ref| / rms(F_ref, total force), e_el = max|F - F_ref| / rms(F_elec_ref) (same force
    electrostatic force of the reference; walls and ion-ion terms are identical in all cases and cancel in F - F_ref),
    phi_t relative rms. Mean and max over the frames."""
    ref = np.load(f'{a.out}/work_{rtag}/frames_out.npz')
    rows, res = [], {}
    for t, lz, bc in cases:
        d = np.load(f'{a.out}/work_{t}/frames_out.npz')
        dF = np.abs(d['F_tot'] - ref['F_tot']).max(axis=(1, 2))
        e_tot = dF / np.sqrt((ref['F_tot'] ** 2).mean(axis=(1, 2)))
        e_el = dF / np.sqrt((ref['F_elec'] ** 2).mean(axis=(1, 2)))
        dph = d['phit'].astype(float) - ref['phit']
        e_phi = np.sqrt((dph ** 2).mean(axis=(1, 2, 3)) / (ref['phit'].astype(float) ** 2).mean(axis=(1, 2, 3)))
        dE = (d['E'] - ref['E']) / KT_HA
        res[t] = dict(lz=lz, bc=bc, e_tot=e_tot.tolist(), e_el=e_el.tolist(), e_phi=e_phi.tolist(), dE=dE.tolist())
        rows.append([t, f'{lz:g}', bc, f'{e_tot.mean():.1e}', f'{e_tot.max():.1e}', f'{e_el.mean():.1e}', f'{e_el.max():.1e}',
                     f'{e_phi.mean():.1e}', f'{np.abs(dE).mean():.1e}', f'{np.abs(dE).max():.1e}'])
    json.dump(res, open(f'{a.out}/frames_summary.json', 'w'))
    head = ['case', 'Lz [A]', 'z BC', 'F err/rms(F_tot) mean', 'max', 'F err/rms(F_elec) mean', 'max', 'phi_t rel rms mean',
            '|dE| [kT] mean', 'max']
    nf = len(ref['E'])
    md = [f"# z-box comparison on {nf} trajectory frames: model {a.model}, forces {a.force}, eps_perp {a.eps_perp}, eps_par {EPS_PAR}, eps_out {a.eps_out}\n",
          f'Reference: {rtag}. Per frame: max over ions and components of |F - F_ref|, divided by the rms of the total (or of the '
          'electrostatic) reference force, same force scheme as the case; then mean and max over the frames.\n',
          '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(x) + ' |' for x in rows]
    open(f'{a.out}/summary.md', 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='point'); ap.add_argument('--eps-out', type=float, default=1.0)
    ap.add_argument('--eps-perp', type=float, default=3.24); ap.add_argument('--lz', default='12,20,24,30,40')
    ap.add_argument('--ref-lz', type=float, default=80.0); ap.add_argument('--ref-bc', default='neumann')
    ap.add_argument('--bcs', default='pbc,dirichlet,neumann,robin'); ap.add_argument('--reuse', action='store_true')
    ap.add_argument('--frames', default=None, help='npz with pos [nf, n_p, 3] (A, 40 A box) and types: static check on every frame, no MD')
    ap.add_argument('--steps', type=int, default=50); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    ap.add_argument('--case', action='store_true'); ap.add_argument('--bc', default='pbc')
    ap.add_argument('--lx', type=float, default=40.0); ap.add_argument('--ly', type=float, default=None); ap.add_argument('--h', type=float, default=0.5)
    ap.add_argument('--nz', default=None, help='box heights as grid planes (overrides --lz)'); ap.add_argument('--ref-nz', type=int, default=None)
    ap.add_argument('--base-nz', type=int, default=None, help='speed-up baseline height in planes (default Lz = Lx)')
    ap.add_argument('--frames-zc', type=float, default=20.0, help='slit centre z of the --frames positions (A)')
    ap.add_argument('--force', default='st', choices=('st', 'qe'), help='st: stress tensor + CIC; qe: q.E + cubic spline (point ions)')
    ap.add_argument('--tag', default=''); ap.add_argument('--lz1', type=float, default=40.0); ap.add_argument('--phase', default='static')
    a = ap.parse_args()
    set_box(a)
    if a.case:
        a.lz = a.lz1; run_case(a); return
    os.makedirs(a.out, exist_ok=True)
    if a.nz:   # [xy-box] box heights as numbers of grid planes
        a.lz = ','.join(f'{int(n) * H_GRID:.10g}' for n in a.nz.split(','))
    if a.ref_nz:
        a.ref_lz = float(f'{a.ref_nz * H_GRID:.10g}')
    base_lz = float(f'{a.base_nz * H_GRID:.10g}') if a.base_nz else L_REF
    lzs = sorted({float(x) for x in a.lz.split(',')} | {a.ref_lz, base_lz}, reverse=True)
    cases = [(f'Lz{lz:g}_{bc}', lz, bc) for lz in lzs for bc in a.bcs.split(',')]
    rtag, btag = f'Lz{a.ref_lz:g}_{a.ref_bc}', f'Lz{base_lz:g}_pbc'
    for tag, lz, bc in cases:
        for phase in ('static', 'md'):
            if a.reuse and os.path.exists(f'{a.out}/{tag}_{phase}.json'):
                continue
            print(f'running {tag} ({phase}) ...', flush=True)
            if a.frames and phase == 'md':
                continue
            cmd = [sys.executable, os.path.abspath(__file__), '--case', '--phase', phase, '--tag', tag, '--lz1', str(lz),
                   '--bc', bc, '--model', a.model, '--eps-out', str(a.eps_out), '--eps-perp', str(a.eps_perp),
                   '--steps', str(a.steps), '--threads', str(a.threads), '--out', a.out,
                   '--lx', str(a.lx), '--ly', str(a.ly or a.lx), '--h', str(a.h), '--frames-zc', str(a.frames_zc), '--force', a.force]
            if a.frames:
                cmd += ['--frames', os.path.abspath(a.frames)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(f'{a.out}/{tag}_{phase}.json'):
                print(r.stdout[-2000:], r.stderr[-3000:]); sys.exit(f'case {tag} ({phase}) failed')
    if a.frames:
        frames_summary(a, cases, rtag); return
    R = {t: {**json.load(open(f'{a.out}/{t}_static.json')), **json.load(open(f'{a.out}/{t}_md.json'))} for t, _, _ in cases}
    ref = R[rtag]; base = R[btag]; Fr = np.array(ref['F']); phr = np.load(f'{a.out}/work_{rtag}/phit.npy')
    Pr = np.array(ref['pos_end'])
    rows = []
    for t, lz, bc in cases:
        r = R[t]; F = np.array(r['F']); ph = np.load(f'{a.out}/work_{t}/phit.npy')
        dph = ph - phr
        dpos = Pr - np.array(r['pos_end']); box = np.array([L_REF, LY]); dpos[:, :2] -= box * np.round(dpos[:, :2] / box)
        rows.append([t, f"{lz:g}", bc, f"{r['nz']}", f"{r['points'] / 1e3:.0f}k",
                     f"{np.abs(dph).max() / np.abs(phr).max():.1e}", f"{np.sqrt((dph ** 2).mean() / (phr ** 2).mean()):.1e}",
                     f"{np.abs(F - Fr).max() / np.sqrt((Fr ** 2).mean()):.1e}", f"{(r['E'] - ref['E']) / KT_HA:+.1e}",
                     f"{np.abs(dpos).max():.1e}",
                     f"{r['t_init']:.2f}", f"{1e3 * r['t_step']:.0f}", f"{r['mg_cycles']:.1f}", f"{base['t_step'] / r['t_step']:.2f}x"])
    head = ['case', 'Lz [A]', 'z BC', 'nz', 'nodes', 'phi_t rel max', 'phi_t rel rms', 'F max/rms', 'dE [kT]',
            f"|dr| after {a.steps} steps [A]", 'init solve [s]', 'step [ms]', 'MG cycles/step', 'speed-up vs 40 A pbc']
    md = [f"# z-box comparison: model {a.model}, forces {a.force}, eps_perp {a.eps_perp}, eps_par {EPS_PAR}, eps_out {a.eps_out}, slit H {SLIT_H} A, "
          f"h {H_GRID} A, {a.threads} threads\n", f'Accuracy reference: {rtag} ({L_REF:g} x {LY:g} x {a.ref_lz:g} A, z BC {a.ref_bc}). Speed-up vs {btag} (periodic + slab correction). '
          'phi_t = phi minus its xy-plane mean, on the planes inside the slit. Step time = median over the MD steps (tol 1e-5).\n',
          '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(x) + ' |' for x in rows]
    open(f'{a.out}/summary.md', 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
