"""Summarize the eight combinations of the final q-AQUA model."""
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT=Path('results/vpm')
BUDGETS=(1,5,10,20,40,60,80,100)
VARIANTS={
    'direct_equal_width': 'All components disabled',
    'direct_state': 'Polarization-state features',
    'fixed': 'Fixed polarization prior',
    'direct_gated': 'Dissociation envelope',
    'state_with_prior': 'State features + prior',
    'direct_state_gated': 'State features + envelope',
    'fixed_gated': 'Prior + envelope',
    'state': 'State features + prior + envelope',
}
FILES=(
    'q_aqua_mobiresponse_3b.csv',
    'q_aqua_mobiresponse_full_3b.csv',
    'q_aqua_mobiresponse_state_only_3b.csv',
    'q_aqua_mobiresponse_feature_ablation_3b.csv',
    'q_aqua_mobiresponse_final_ablation_extra_3b.csv',
    'q_aqua_mobiresponse_factorial_complement_3b.csv',
)


def main():
    records={}
    for name in FILES:
        with (ROOT/name).open(newline='') as stream:
            for row in csv.DictReader(stream):
                variant=row['variant']
                if variant in VARIANTS:
                    key=(variant,int(row['percent']),int(row['seed']))
                    if key in records:
                        raise ValueError(f'Duplicate {key}')
                    records[key]=row
    summary=[]
    for budget in BUDGETS:
        for variant,label in VARIANTS.items():
            data=[records[variant,budget,seed] for seed in range(101,106)]
            for seed,row in zip(range(101,106),data):
                base=records['direct_equal_width',budget,seed]
                assert all(row[k]==base[k] for k in ('train','validation','test','trainable_parameters'))
            result=dict(variant=variant,percent=budget,seeds=5)
            for metric in ('r2','mae','rmse'):
                numbers=[float(row[metric]) for row in data]
                result[metric+'_mean']=mean(numbers)
                result[metric+'_sd']=stdev(numbers)
            summary.append(result)
    with (ROOT/'q_aqua_final_model_factorial_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    indexed={(r['variant'],r['percent']):r for r in summary}
    out=['# q-AQUA three-body component ablation','',
         'Results are means and sample standard deviations over seeds 101 through 105. All configurations share a frozen EquiformerV2 encoder, distance features, and the same readout width. The budget includes fitting and validation labels.','']
    for metric,title in (('r2','R² ↑'),('mae','MAE ↓ (kcal/mol)'),('rmse','RMSE ↓ (kcal/mol)')):
        out.extend([f'## Test {title}','','| Components | '+' | '.join(f'{p}%' for p in BUDGETS)+' |',
                    '|---|'+':---:|'*len(BUDGETS)])
        for variant,label in VARIANTS.items():
            pairs=[indexed[variant,p] for p in BUDGETS]
            cells=[f"{r[metric+'_mean']:.4f} ± {r[metric+'_sd']:.4f}" for r in pairs]
            out.append('| '+' | '.join([label,*cells])+' |')
        out.append('')
    out.extend(['## Paired ΔR² after removing one component','',
                'Each cell reports the full-model R² minus the R² after removing the indicated component.','',
                '| Removed component | '+' | '.join(f'{p}%' for p in BUDGETS)+' |','|---|'+':---:|'*len(BUDGETS)])
    for variant,label in (('fixed_gated','Polarization-state features'),('direct_state_gated','Fixed polarization prior'),('state_with_prior','Dissociation envelope')):
        cells=[]
        for budget in BUDGETS:
            d=[float(records['state',budget,s]['r2'])-float(records[variant,budget,s]['r2'])
               for s in range(101,106)]
            cells.append(f'{mean(d):+.4f} ± {stdev(d):.4f}')
        out.append('| '+' | '.join([label,*cells])+' |')
    out.extend(['','## Pairwise interaction in R²','',
                'The interaction is the pair R² minus the two single-component R² values plus the all-disabled R². The third component is disabled in each comparison.',
                '', '| Components | '+' | '.join(f'{p}%' for p in BUDGETS)+' |',
                '|---|'+':---:|'*len(BUDGETS)])
    for label,left,right,joint in (
        ('State features + prior','direct_state','fixed','state_with_prior'),
        ('State features + envelope','direct_state','direct_gated','direct_state_gated'),
        ('Prior + envelope','fixed','direct_gated','fixed_gated'),
    ):
        cells=[]
        for budget in BUDGETS:
            d=[float(records[joint,budget,s]['r2'])-float(records[left,budget,s]['r2'])
               -float(records[right,budget,s]['r2'])+float(records['direct_equal_width',budget,s]['r2'])
               for s in range(101,106)]
            cells.append(f'{mean(d):+.4f} ± {stdev(d):.4f}')
        out.append('| '+' | '.join([label,*cells])+' |')
    (ROOT/'Q_AQUA_FINAL_MODEL_ABLATION.md').write_text('\n'.join(out)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
