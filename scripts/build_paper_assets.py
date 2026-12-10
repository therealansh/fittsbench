"""Create paper tables and vector figures from audited, saved results only."""
import os
from pathlib import Path
import json
import hashlib
os.environ.setdefault('MPLCONFIGDIR','/tmp/fittsbench-paper-mpl')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'experiments/glm-recheck-2026-11-07/results'
A=ROOT/'results/final-audit-2026-11-07'
OUT=ROOT/'deliverables/latex-report'
MODELS={'anthropic/claude-opus-5.5':'Claude Opus 5.5',
        'deepseek/deepseek-v4.1-flash-1017':'DeepSeek V4.1 Flash 1017',
        'google/gemini-4-argon':'Gemini 4 Argon',
        'moonshotai/kimi-k3.1-pro':'Kimi K3.1 Pro',
        'openai/gpt-6.1-sol':'GPT-6.1 Sol','z-ai/glm-5.3-flash':'GLM 5.3 Flash'}
SHORT=['Opus','DeepSeek','Gemini','Kimi','GPT','GLM']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9,'legend.fontsize':8})

def save(fig,name):
    fig.savefig(OUT/'figures'/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(OUT/'figures'/f'{name}.png',dpi=200,bbox_inches='tight')
    plt.close(fig)

def table_rows(name,rows):
    (OUT/'tables'/f'{name}.tex').write_text('\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)+'\n')

def main():
    assert json.loads((A/'audit.json').read_text())['audit']['passed']
    r=pd.read_csv(R/'table3_rq2_calibration.csv')
    pred=pd.read_csv(R/'predictions.csv')
    assert pred.cell_id.nunique()==915 and len(r)==288
    av=r.groupby(['dataset','model','n_anchors']).primary_mae.mean()
    for filename,datasets in [('public',['mackenzie','pdd']),('collected',['collected_phone_including','collected_trackpad_including'])]:
        rows=[[name]+[f'{av.loc[(d,m,k)]:.1f}' for d in datasets for k in [0,3,5]] for m,name in MODELS.items()]
        rows += [[r'\midrule Same-anchor Fitts']+['--' if k==0 else f'{r[(r.dataset==d)&(r.n_anchors==k)].same_anchor_fits_mae.iloc[0]:.1f}' for d in datasets for k in [0,3,5]]]
        table_rows(filename,rows)
        labels = ['Stylus', 'Mouse'] if filename == 'public' else ['Phone', 'Trackpad']
        path = OUT/'tables'/f'{filename}.tex'
        header = (r'\begin{tabular}{@{}l rrr rrr@{}}' + '\n' +
                  r'\toprule & \multicolumn{3}{c}{'+labels[0]+r'} & \multicolumn{3}{c}{'+labels[1]+r'}\\' + '\n' +
                  r'\cmidrule(lr){2-4}\cmidrule(l){5-7}' + '\n' +
                  r'Model & $k=0$ & $k=3$ & $k=5$ & $k=0$ & $k=3$ & $k=5$ \\' + '\n' + r'\midrule' + '\n')
        path.write_text(header + path.read_text() + r'\bottomrule' + '\n' + r'\end{tabular}' + '\n')
    # Same primary score as the frozen pipeline: absolute errors before repeat averaging.
    eligible=r[r.dataset.isin(['mackenzie','pdd']) & r.n_anchors.isin([3,5])]
    assert len(eligible)==48 and (eligible.primary_mae<eligible.same_anchor_fits_mae).sum()==10
    fig,axes=plt.subplots(2,2,figsize=(7.1,3.9),sharex=True,layout='constrained')
    colors=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#666666']
    for ax,d,label in zip(axes.flat,['mackenzie','pdd','collected_phone_including','collected_trackpad_including'],
                         ['(a) Published stylus','(b) Published mouse','(c) Collected phone','(d) Collected trackpad']):
        # Small horizontal offsets keep overlapping models visible; the scores are unchanged.
        for i,((m,_),short,color,marker) in enumerate(zip(MODELS.items(),SHORT,colors,['o','v','^','D','P','x'])):
            vals=av.loc[(d,m)]
            ax.plot(vals.index+(i-2.5)*.07,vals.values,marker=marker,ms=4,lw=1.3,color=color,label=short)
        baseline=r[(r.dataset==d)&r.n_anchors.isin([3,5])].groupby('n_anchors').same_anchor_fits_mae.first()
        ax.plot(baseline.index,baseline.values,'ks--',lw=1.3,ms=4,label='Fitts')
        ax.set(ylabel='MAE (ms)',xticks=[0,1,3,5],ylim=(0,None))
        ax.set_title(label,fontsize=10)
        ax.tick_params(labelsize=9)
        ax.grid(axis='y',alpha=.2)
    for ax in axes[1]:ax.set_xlabel('Measured anchor conditions')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=7,loc='outside upper center',fontsize=9,frameon=False)
    save(fig,'calibration')
    rq3=pd.read_csv(R/'table5_rq3_representation.csv')
    reps=['structured','natural_language','rendered_interface']
    repvals=[rq3[x+'_abs_error_ms'].mean() for x in reps]
    assert np.allclose(repvals,[111.83766976689853,128.9280137442561,354.10385682895526])
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.3),layout='constrained')
    axes[0].barh(['Structured','Prose','Rendered image'],repvals,color=['#0072B2','#009E73','#E69F00'],height=.6)
    axes[0].invert_yaxis();axes[0].set(xlabel='MAE (ms)',xlim=(0,410),title='(a) Representation: GPT only')
    for i,v in enumerate(repvals):axes[0].text(v+6,i,f'{v:.1f}',va='center',fontsize=8)
    acc=pd.read_csv(A/'phone_accuracy_summary.csv')
    cats=['Training width rate','Constant Gaussian','Dual Gaussian']
    vals=acc.set_index('model').loc[cats,'brier'].to_numpy()
    axes[1].barh(['Empirical width rate','Constant Gaussian','Dual Gaussian'],vals,color=['#0072B2','#999999','#E69F00'],height=.6)
    axes[1].invert_yaxis();axes[1].set(xlabel='Brier loss',xlim=(0,.61),title='(b) Held-out phone accuracy')
    for i,v in enumerate(vals):axes[1].text(v+.009,i,f'{v:.3f}',va='center',fontsize=8)
    save(fig,'secondary')
    off=pd.read_csv(R/'table_optional_offgrid_scores.csv').pivot(index='model',columns='dataset',values='primary_mae')
    table_rows('offgrid',[[short,f'{off.loc[m,"mackenzie"]:.1f}',f'{off.loc[m,"pdd"]:.1f}']for m,short in zip(MODELS,SHORT)])
    # Save exact model-prompt uncertainty measures for a concise robustness paragraph.
    stats=r[r.dataset.isin(['mackenzie','pdd']) & r.n_anchors.eq(0)]
    spread=stats.groupby('dataset').repeat_sd.agg(['min','median','max'])
    spread.to_csv(OUT/'tables/zero_shot_repeat_sd.csv')
    inputs=[R/'table3_rq2_calibration.csv',R/'table5_rq3_representation.csv',R/'table_optional_offgrid_scores.csv',A/'phone_accuracy_summary.csv',A/'audit.json']
    (OUT/'asset_provenance.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in inputs},indent=2)+'\n')
    print(spread.round(2).to_string())
    print('Paper tables and figures generated from saved scores; no API calls.')

if __name__=='__main__':main()
