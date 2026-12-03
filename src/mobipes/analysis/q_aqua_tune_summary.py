"""Summarize the validation-selected full model and component ablations."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

ROOT=Path('results/vpm')
BUDGETS=(1,5,10,20,40,60,80,100)


def read(name):
    with (ROOT/name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    tuned=read('q_aqua_final_tuned.csv')
    previous=read('q_aqua_final_model_factorial_summary.csv')
    trials=read('q_aqua_final_tuning_validation.csv')
    assert len(tuned)==40 and len(trials)==120
    assert {(int(r['seed']),int(r['percent'])) for r in tuned}=={
        (s,p) for s in range(101,106) for p in BUDGETS}
    out=[]
    for percent in BUDGETS:
        group=[r for r in tuned if int(r['percent'])==percent]
        for r in group:
            candidates=[t for t in trials if t['seed']==r['seed'] and t['percent']==r['percent']]
            assert len(candidates)==3
            assert float(r['validation_mse'])==min(float(t['validation_mse']) for t in candidates)
        old=[r for r in previous if int(r['percent'])==percent]
        full=next(r for r in old if r['variant']=='state')
        alternative=max((r for r in old if r['variant']!='state'),key=lambda r:float(r['r2_mean']))
        row=dict(percent=percent,untuned_r2=full['r2_mean'],alternative=alternative['variant'],
                 alternative_r2=alternative['r2_mean'])
        for metric in ('mae','rmse','r2'):
            numbers=[float(r[metric]) for r in group]
            row[metric+'_mean'],row[metric+'_sd']=mean(numbers),stdev(numbers)
        row['r2_gain_vs_untuned']=row['r2_mean']-float(row['untuned_r2'])
        row['r2_gain_vs_alternative']=row['r2_mean']-float(row['alternative_r2'])
        out.append(row)
        print(percent,*(f'{float(row[k]):.4f}' for k in ('untuned_r2','r2_mean','r2_sd','alternative_r2')),
              row['alternative'])
    with (ROOT/'q_aqua_final_tuned_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(Counter((r['inner'],r['outer'],r['learning_rate']) for r in tuned))


if __name__=='__main__':
    main()
