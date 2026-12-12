"""Replay of the independent auditor's steering-insensitive stress script (checks/stress.py)
on the v3/v4 code. Only change: the patched _run_methods accepts the raw_views argument added in
v3. Output lines are JSON: exp, seed, f, median errors per method.
Run: PYTHONPATH=. python audit/replay/auditor_stress.py E4 > results/v4/auditor_stress_E4.jsonl"""
import copy,json,sys,warnings
import numpy as np
import fpsim.scenarios as S
from fpsim import update as U
from fpsim.network import antenna_gain_db
from fpsim.propagation import rsrp_uma_statistical
from fpsim.fingerprint import errors,FingerprintDB
warnings.filterwarnings('ignore',category=RuntimeWarning)
orig=S.survey
def save_survey(model,net,grid,rng,passes):
    global before,survey_state
    if before is None: before=net.copy()
    survey_state=copy.deepcopy(rng.bit_generator.state)
    return orig(model,net,grid,rng,passes)
S.survey=save_survey
def patched(ctx,model,net,grid,cfg,rng,survey_after,held,prus,extra=None,eval_mask=None,raw_views=None):
    points=S.random_street_points_from(grid[eval_mask],cfg.n_test,rng)
    rtest=copy.deepcopy(rng.bit_generator.state)
    gt_test=model.rsrp_matrix(net,points)
    base_db=U.twin(ctx); stale=U.stale(ctx)
    rows=np.where(ctx.affected)[0]
    uma_delta=stale.copy()
    for c in ctx.changed:
        p=grid[rows]
        a=rsrp_uma_statistical(ctx.twin_after.view.cells[c],p)
        old=ctx.db_old.F[rows,c]
        if c not in ctx.new_cells:
            b=rsrp_uma_statistical(ctx.twin_before.view.cells[c],p)
            a=np.where(np.isfinite(old),old+(a-b),a)
        U._write(uma_delta,c,rows,a,ctx.floor)
    for f in ([0,.25,.50] if not ctx.new_cells else [0]):
        def alternate(gt,xy):
            m=gt.copy()
            for c in ctx.changed:
                old,now=before.cells[c],net.cells[c]
                g=lambda cell: antenna_gain_db(cell,xy[:,0]-cell.x,xy[:,1]-cell.y)
                dg=g(now)-g(old)
                m[:,c]+=10*np.log10((1-f)+f*10**(-dg/10))
            return m
        rg=np.random.default_rng();rg.bit_generator.state=rtest
        test=S.measure(model,net,points,rg,true_map=alternate(gt_test,points) if f else gt_test)
        survey=survey_after
        if f:
            rg.bit_generator.state=survey_state
            m=alternate(model.rsrp_matrix(net,grid),grid)
            survey=FingerprintDB.from_survey(grid,[S.measure(model,net,grid,rg,max_report=None,true_map=m) for _ in range(cfg.survey_passes)])
        dbs={'stale':stale,'twin':base_db,'resurvey':U.resurvey(ctx,survey),'full':survey,'umad':uma_delta,'uma':U.uma(ctx)}
        out={k:np.median(errors(db.locate(test.rsrp),test.pos)) for k,db in dbs.items()}
        print(json.dumps({'exp':sys.argv[1],'seed':cfg.seed,'f':f,**out}),flush=True)
    return {},{},{}
S._run_methods=patched
for seed in range(9):
    before=None
    (S.e4_reconfiguration if sys.argv[1]=='E4' else S.e1_site_addition)(S.Config(seed=seed,eval_area='true'))
