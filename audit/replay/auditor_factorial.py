"""Auditor's controlled E4 mask cross-over (v4 review, review/factorial.py), unchanged. Args: seeds."""
import sys,copy,warnings,json
import numpy as np
from fpsim import scenarios as S, update as U
from fpsim.fingerprint import errors
warnings.filterwarnings("ignore",category=RuntimeWarning)
survey_orig=S.survey
def survey(model,net,*a,**kw):
    global before
    if before is None: before=net.copy()
    return survey_orig(model,net,*a,**kw)
S.survey=survey
def score(ctx,model,net,grid,cfg,rng,survey_after,held,prus,extra=None,eval_mask=None,raw_views=None):
    stale,twin=ctx.db_old,U.twin(ctx)
    for kind in ('nominal','stressed'):
        model.steer_f=0 if kind=='nominal' else .5
        mask=S._affected_truth(model,before,net,grid,ctx.changed,best_old=U.best_server(stale))
        model.steer_f=.5
        gen=copy.deepcopy(rng)
        pts=S.random_street_points_from(grid[mask],cfg.n_test,gen)
        te=S.measure(model,net,pts,gen)
        e=[np.nanmedian(errors(d.locate(te.rsrp),pts)) for d in (stale,twin,survey_after)]
        print(json.dumps(dict(seed=cfg.seed,area=kind,mask_n=int(mask.sum()),stale=e[0],twin=e[1],full=e[2],gain=e[0]-e[1],den=e[0]-e[2])),flush=True)
    return {},{},{}
S._run_methods=score
for seed in map(int,sys.argv[1:]):
    before=None
    S.e4_reconfiguration(S.Config(seed=seed,eval_area='true',truth_steer_insensitive=.5))
