"""CPU-only PA18 routine optimization. All trajectories are offline; angles are radians."""
import argparse
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from ruckig import InputParameter, Ruckig, Trajectory
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARM = ROOT / "robot/pa18"
NATIVE = ARM / "native_fr"
PROFILE = NATIVE / "profiles/settle"
ST = np.array([-.001534, -2.058602, 1.503301, .676486])
DR = np.array([0., -.5246214294568893, .023009711818284616, 1.2762720155208536])
with np.load(PROFILE / "plan.npz") as plan:
    FR = plan["q"][-1].copy()
    saved_q = plan["q"].copy()
    TIP_TARGET = plan["goal"].copy()
    TIP_PATH = cKDTree(plan["xyz"])
    MARGINS = plan["live_margins"].copy()
JOINT_TOL = np.deg2rad(5.)
LAG = np.array([.25, .57, .26, .55])
NAMES = ("st_to_dr", "dr_to_st", "st_to_fr", "fr_to_st")
GOALS = (DR, ST, FR, ST)
DT = .01
# Use arc length so the saved end dwell does not become an intermediate path stop.
arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(saved_q,axis=0),axis=1))]
arc /= arc[-1]
knots = np.linspace(0,1,41)
shape = np.column_stack([np.interp(knots,arc,axis) for axis in saved_q.T])
shape += (ST-shape[0])*(1-knots[:,None])**6
FORWARD = CubicSpline(knots,shape)

def build_tools(folder):
    library = folder / "scene.so"
    subprocess.run([
        "c++", "-std=c++17", "-O3", "-fPIC", "-shared",
        str(HERE / "scene.cpp"), str(HERE / "mesh_gap.cc"), str(NATIVE / "src/geometry.cpp"),
        "-I" + str(NATIVE / "src"), "-I/usr/include/eigen3",
        "-lfcl", "-lcrypto", "-o", str(library),
    ], check=True)
    os.environ["PA18_ROUTINE_SCENE"] = str(library)


@lru_cache(maxsize=1)
def geometry():
    lib = ctypes.CDLL(os.environ["PA18_ROUTINE_SCENE"])
    lib.load_scene.argtypes = [ctypes.c_char_p]
    if lib.load_scene(os.fsencode(PROFILE / "plan.bin")):
        raise RuntimeError("invalid PA18 scene")
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.probe.argtypes = [arr, ctypes.c_int, arr]
    lib.probe.restype = None
    lib.minimum_self_gap.argtypes = [arr, ctypes.c_int]
    lib.minimum_self_gap.restype = ctypes.c_double
    lib.add_mesh.argtypes = [ctypes.c_int, arr, ctypes.c_int]
    with np.load(ARM / "st_return/meshes.npz") as models:
        for index, part in enumerate(("wrist", "base", "upper")):
            triangles = np.ascontiguousarray(models[part], dtype=np.float64)
            if not lib.add_mesh(index, triangles, len(triangles)):
                raise RuntimeError(f"could not load {part} mesh")
    return lib


def route(u, leg, elbow):
    s = 1-u if leg in (1,3) else u
    if leg == 2: return FORWARD(s)
    # Returning from FR is a folding motion, with its own collision-checked path.
    end = FR if leg == 3 else DR
    if leg == 3: elbow = -.35
    q = ST + s[:,None]*(end-ST)
    q[:,2] += 4*s*(1-s)*elbow
    if leg < 2: q[:,3] -= .45*4*s*(1-s)
    return q

def clock(v,a,j,distance):
    inp=InputParameter(1)
    inp.target_position=[distance]
    inp.max_velocity=[v]; inp.max_acceleration=[a]; inp.max_jerk=[j]
    tr=Trajectory(1)
    if Ruckig(1).calculate(inp,tr).value<0: raise ValueError("infeasible progression")
    return tr

def portion(params,leg,start,finish):
    v,a,j,elbow,fr_rate,stop=params
    if leg==2:
        v*=fr_rate; a*=fr_rate**2; j*=fr_rate**3
    tr=clock(v,a,j,finish-start)
    fine=np.linspace(0,tr.duration,max(80,int(np.ceil(tr.duration/.005))+1))
    u=np.array([tr.at_time(t)[0][0] for t in fine]).clip(0,1)
    q=route(start+u,leg,elbow)
    # A scalar path clock limits progression; separately enforce the four joint limits.
    vels=np.diff(q,axis=0)/(fine[1]-fine[0])
    acc=np.diff(vels,axis=0)/(fine[1]-fine[0])
    jerk=np.diff(acc,axis=0)/(fine[1]-fine[0])
    stretch=max(1.,np.abs(vels).max()/.789,np.sqrt(np.abs(acc).max()/1.27),
                np.cbrt(np.abs(jerk).max()/12.))
    ticks=int(np.ceil(tr.duration*stretch/DT))
    u=np.array([tr.at_time(t)[0][0] for t in np.linspace(0,tr.duration,ticks+1)]).clip(0,1)
    return route(start+u,leg,elbow)

def commands(params,leg):
    if params[-1] < .5 or leg != 0:
        return portion(params,leg,0.,1.)
    first=portion(params,leg,0.,.5)
    second=portion(params,leg,.5,1.)
    return np.vstack((first,np.tile(first[-1],(65,1)),second[1:]))

def stop_stats(q, start, goal):
    speed=np.max(abs(np.diff(q,axis=0))/DT,axis=1)
    moved=np.maximum.accumulate(np.max(abs(q[1:]-start),axis=1))>JOINT_TOL
    outside=np.max(abs(q[1:]-goal),axis=1)>JOINT_TOL
    slow=(speed<.03)&moved&outside
    edges=np.flatnonzero(np.diff(np.r_[False,slow,False]))
    durations=(edges[1::2]-edges[::2])*DT
    stops=durations[durations>=.15]
    return len(stops),float(stops.sum())

def reward(duration,stops,stopped_s,valid):
    return 100.-duration-4*stops-2*stopped_s if valid else -1000.-duration-4*stops-2*stopped_s

def inspect(q):
    lib=geometry()
    q=np.ascontiguousarray(q,dtype=np.float64)
    table=np.empty((len(q),8))
    lib.probe(q,len(q),table)
    return table, lib.minimum_self_gap(q,len(q))

def evaluate(job,save=None):
    params,lag,stride=job
    hist=np.tile(ST,(100,1)); initial=ST
    legs=[]; traces=[]; valid=True; all_gaps=np.full(4,np.inf); self_min=np.inf
    for i,(name,goal) in enumerate(zip(NAMES,GOALS)):
        cmd=commands(params,i)
        stream=np.vstack((hist,cmd[1:],np.tile(goal,(160,1))))
        idx=np.arange(len(hist)-1,len(stream))
        measured=np.column_stack([np.interp(idx-l/DT,np.arange(len(stream)),stream[:,j])
                                  for j,l in enumerate(lag)])
        velocity=np.max(abs(np.diff(measured,axis=0))/DT,axis=1)
        err=np.max(abs(measured-goal),axis=1)
        near=(err[1:]<=JOINT_TOL)&(velocity<=.03)
        # Advance only when the full command has run and feedback stayed settled for 150 ms.
        # Retain actual command history between legs (including the tracking delay).
        settled=np.flatnonzero(np.convolve(near.astype(int),np.ones(15,int),'valid')==15)+15
        settled=settled[settled>=len(cmd)-1]
        end=int(settled[0]) if len(settled) else len(measured)-1
        measured=measured[:end+1]
        sent=stream[len(hist)-1:len(hist)+end]
        hist=stream[:len(hist)+end][-100:].copy()
        def subsample(x): return x[np.unique(np.r_[np.arange(0,len(x),stride),len(x)-1])]
        paths=np.vstack((subsample(measured),subsample(sent)))
        table,gap=inspect(paths)
        gaps=table[:,1:5].min(0)
        all_gaps=np.minimum(all_gaps,gaps); self_min=min(self_min,gap)
        clear=bool(table[:,0].all() and (gaps>=MARGINS).all() and gap>.00005)
        tip_error=0.; path_error=0.; path_ok=True
        if i == 2:
            # FR models a saved forward corridor; certify the tip path for forward extension.
            xyz=table[:len(subsample(measured)),5:]
            delta=TIP_PATH.query(xyz)[0]; near_tip=np.linalg.norm(xyz-TIP_TARGET,axis=1)<.065
            path_ok=bool((delta<=np.where(near_tip,.009,.018)).all())
            path_error=float(delta.max()*1000)
            if i==2: tip_error=float(np.linalg.norm(xyz[-1]-TIP_TARGET)*1000)
        stop_count,stop_time=stop_stats(measured,initial,goal)
        passed=bool(clear and path_ok and len(settled) and tip_error<=8)
        valid=valid and passed
        legs.append(dict(leg=name,s=round(end*DT,4),stops=stop_count,stopped_s=stop_time,
                         arrived=bool(len(settled)),clear=clear,path_ok=path_ok,
                         endpoint_deg=float(np.rad2deg(err[end])),tip_error_mm=tip_error,
                         path_error_mm=path_error,self_gap_mm=gap*1000))
        traces.append((sent,measured));initial=measured[-1]
    duration=sum(x["s"] for x in legs); stops=sum(x["stops"] for x in legs)
    stopped_s=sum(x["stopped_s"] for x in legs)
    if save:
        np.savez_compressed(save,dt=DT,**{f"{n}_{k}":x for n,pair in zip(NAMES,traces)
                           for k,x in zip(("command","measured"),pair)})
    score=reward(duration,stops,stopped_s,valid)
    if not valid:
        score -= 100*sum(not (x["arrived"] and x["path_ok"] and x["clear"] and x["tip_error_mm"]<=8) for x in legs)
        score -= 1000*np.maximum(MARGINS-all_gaps,0.).sum()
    return dict(params=list(params),lag_s=list(lag),valid=valid,time_s=duration,stops=stops,
                reward=float(score),legs=legs,
                min_scene_mm=(all_gaps*1000).tolist(),min_self_mm=self_min*1000)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"run")
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--quick", action="store_true",
                        help="run one generation of three preset candidates with full final checks")
    args=parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    generations, population = (1, 3) if args.quick else (3, 12)
    rng=np.random.default_rng(18)
    bounds=np.array([[.18,.60],[.20,1.3],[.6,4.],[-.65,-.12],[.28,1.],[0.,1.]])
    baseline=[.19,.30,.90,-.45,1.,0.]
    with tempfile.TemporaryDirectory() as tmp:
        build_tools(Path(tmp))
        with ProcessPoolExecutor(args.workers) as pool:
            records=[]
            center=bounds.mean(axis=1);spread=np.ptp(bounds,axis=1)*.30
            for epoch in range(generations):
                candidates=np.clip(rng.normal(center,spread,(population,len(bounds))),*bounds.T)
                if epoch==0:
                    candidates[0]=baseline
                    candidates[1]=[.38,1.2,3.0,-.45,.5,0.]
                    candidates[2]=[*baseline[:-1],1.]
                    if args.quick:
                        # Replay the previous full search winner against this checkout's meshes.
                        candidates[1] = [.4533438378602314, 1.0523317239079102, 2.6951020244427726,
                                         -.4034800886625791, .4868415033364545, .46741662549607954]
                jobs=[(p,LAG,5) for p in candidates]
                batch=list(pool.map(evaluate,jobs))
                records.extend(batch)
                elite=sorted(records,key=lambda x:x["reward"],reverse=True)[:4]
                vals=np.array([r["params"] for r in elite])
                center=vals.mean(0);spread=np.maximum(vals.std(0),.06*np.ptp(bounds,axis=1))
                print("generation",epoch+1,"valid",sum(x["valid"] for x in batch),
                      "best",round(elite[0]["reward"],3),flush=True)
            # Validate best candidates with every 10-ms sample and unseen joint timing perturbations.
            scenarios=[LAG,LAG+[0,-.032,.032,-.032],LAG+[0,.032,-.032,.032]]
            ranked=sorted([r for r in records if r["valid"]],key=lambda x:x["reward"],reverse=True)
            verified=None; trials=[]
            for r in ranked[:6]:
                checks=list(pool.map(evaluate,[(r["params"],l,1) for l in scenarios]))
                trials.extend(checks)
                if all(c["valid"] for c in checks):
                    verified=checks;break
            base=evaluate((baseline,LAG,1))
            if not verified:
                (args.out/"routine.npz").unlink(missing_ok=True)
            if verified:
                evaluate((verified[0]["params"],LAG,1),args.out/"routine.npz")
            output=dict(method="cross-entropy search, delayed joint replay, fixed base/open gripper",
                        order=["st","dr","st","fr","st"],dt=DT,baseline=base,train=records,
                        validation=trials,selected=verified)
            (args.out/"results.json").write_text(json.dumps(output,indent=2)+'\n')
            print("selected",None if not verified else verified[0],flush=True)
            if not verified: raise SystemExit("No trajectory passed validation")
if __name__=="__main__": main()
