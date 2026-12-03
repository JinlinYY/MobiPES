"""Official force-supervised GDML component on the mbGDML water frame splits."""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mobipes.baselines.water_target_baselines import permutations_of_atoms
from mobipes.data.datasets import mbgdml_water
from mobipes.data.splits import parent_partition
from mobipes.experiments.reporting import write_rows


def main():
    sys.path[:0]=[str(Path('.official_baselines').resolve())]
    context=mp.get_context
    if sys.platform=='win32':
        mp.get_context=lambda mode=None:context('spawn' if mode=='fork' else mode)
    try:
        from mbgdml._gdml.predict import GDMLPredict
        from mbgdml._gdml.train import GDMLTrain
    finally:
        mp.get_context=context
    xyz,y,f,groups=mbgdml_water(3)
    coords=xyz.reshape(len(xyz),9,3).astype('float64')
    data=dict(R=coords,E=y.astype('float64'),F=f.reshape(coords.shape).astype('float64'),
              Z=np.tile([8,1,1],3),name=np.array('mbGDML water 3B'),theory=np.array('MP2/def2-TZVP'))
    model=GDMLTrain(max_processes=1)
    output=Path('results/vpm/water_target_mb_GDML_energy_forces.csv')
    import csv
    rows=list(csv.DictReader(output.open())) if output.exists() else []
    done={(int(r['seed']),int(r['percent'])) for r in rows}
    with threadpool_limits(limits=4):
        for percent in (1,5,20,40):
            for seed in range(101,106):
                if (seed,percent) in done:
                    continue
                train,val,test=parent_partition(groups,seed,len(coords))
                budget=round(len(train)*percent/100)
                va=val[:budget//5]
                tr=train[:budget-len(va)]
                task=model.create_task(data,len(tr),data,len(va),sig=12,lam=1e-8,
                                       perms=permutations_of_atoms(3),use_E=True,use_E_cstr=True,
                                       idxs_train=tr,idxs_valid=va,solver='analytic')
                fitted=model.train(task)
                prediction=GDMLPredict(fitted,num_workers=0,max_processes=1)
                energy,_=prediction.predict(coords[test].reshape(len(test),-1))
                e=energy-y[test]
                rows.append(dict(seed=seed,percent=percent,train=len(tr),validation=len(va),test=len(test),
                                 mae=abs(e).mean(),rmse=np.sqrt((e**2).mean()),r2=1-(e**2).sum()/((y[test]-y[test].mean())**2).sum()))
                write_rows(output,rows)
                print(seed,percent,rows[-1]['r2'],flush=True)


if __name__=='__main__':
    main()
