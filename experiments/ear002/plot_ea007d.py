"""Generate manuscript figures for EA-007D from the archived analysis."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.analyze_ea007d import read
from experiments.ear002.ea007d_common import ROOT, meter, start
from experiments.ear002.reconstruct_ea007d import sha

COLORS = ('#185769','#C16035','#4F8265','#845C8B','#8092A0','#6C5B49','#2A3640','#B8974C')
INK = '#182b33'
STYLE = {'font.size': 10, 'font.family': 'DejaVu Sans', 'figure.facecolor': 'white',
         'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True, 'grid.alpha': .22,
         'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False,
         'legend.fontsize': 9, 'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42}


def shape(title, rows=1, columns=2, width=10.4, height=3.65):
    fig, axes = plt.subplots(rows, columns, figsize=(width,height), layout='constrained')
    fig.suptitle(title, x=.015, ha='left', fontsize=15, weight='semibold')
    return fig, np.asarray(axes).ravel()


def rivals(data):
    fig, (a, b) = shape('The value of a reading depends on its observation law')
    ref = data['investigation']['analytical']
    prior = np.linspace(.001,.999,299)
    for i, (r, label) in enumerate(((.86,'Nominal orientation'),(.14,'Reversed orientation'))):
        hazard = (1-r)*prior/((1-r)*prior+r*(1-prior))
        a.plot(prior,hazard,lw=2.3,color=COLORS[i],label=label)
    a.axhline(ref['decision_threshold'],color=COLORS[6],linestyle=':',label='Risk cap .16')
    a.axvline(.22,color=COLORS[4],linestyle=':',lw=1)
    for i,value in enumerate(ref['binary_latent_rival']['0.22']):
        a.scatter(.22,value,c=COLORS[i],zorder=4)
        a.text(.24,value+.028,f'{value:.3f}',color=COLORS[i],va='center')
    a.set(xlabel='Prior latent hazard probability',ylabel='Posterior after the same reassuring signal',
          title='A  /  Exact binary reference',ylim=(0,1.015))
    a.legend(loc='lower right')
    phases = ref['prior_phase']
    x = sorted({d['nominal_prior'] for d in phases})
    methods = ('nominal_recurrent','bayes','maximin')
    actions = ('STOP','observe','calibrate','cross_check')
    rows = [[actions.index(d[m]['first']) for d in phases if d['horizon']==h] for m in methods for h in (1,2)]
    b.imshow(rows,aspect='auto',extent=[x[0],x[-1],len(rows)-.5,-.5],vmin=-.5,vmax=3.5,
             cmap=ListedColormap([COLORS[4],COLORS[0],COLORS[1],COLORS[2]]),interpolation='nearest')
    b.grid(False)
    b.set(yticks=np.arange(len(rows)),yticklabels=[f'{m} · {h}' for m in ('Nominal','Bayesian','Maximin') for h in (1,2)],
          title='B  /  First procedure and horizon, K3',xlabel='Prior mass on nominal orientation')
    b.legend(handles=[Line2D([0],[0],color=c,lw=6,label=k)
                      for k,c in zip(('Stop','Observe','Calibrate'),(COLORS[4],COLORS[0],COLORS[1]),strict=True)],
             loc='lower right',ncols=3,facecolor='white',frameon=True,framealpha=.95)
    return fig


def investigation(data):
    fig, (a, b) = shape('Calibration insures against represented reversals')
    panels = data['investigation']['panels']
    methods = ('nominal_recurrent','calibration_first','bayes','maximin','law_aware')
    names = ('Nominal recurrence','Calibrate first','Bayesian average','Persistent maximin','Known law')
    markers = ('o','D','s','x','^')
    for i, (m,label,mark) in enumerate(zip(methods,names,markers,strict=True)):
        a.scatter(np.arange(len(panels))+(i-2)*.065,[x['methods'][m]['exact']['net'] for x in panels.values()],
                  label=label,color=COLORS[i],marker=mark,s=36,zorder=3)
    a.set(title='A  /  Exact expected utility across fixtures',xticks=np.arange(len(panels)),xticklabels=list(panels),
          ylabel='Expected net utility',xlabel='Observation-law fixture')
    a.axhline(.16,color=COLORS[6],lw=1,ls=':')
    a.legend(loc='lower left',ncols=2)
    witness = data['investigation']['analytical']['persistent_versus_stagewise']
    order = ('persistent','stagewise','safe_alternative')
    b.bar(np.arange(3),[witness[k] for k in order],color=[COLORS[0],COLORS[1],COLORS[4]],width=.55)
    b.set(title='B  /  Exact persistence counterexample',xticks=np.arange(3),
          xticklabels=['Persistent\nworst case','Stagewise\nworst case','Safe\nalternative'],ylabel='Value of complete policy',ylim=(0,.60))
    for i,k in enumerate(order):
        b.text(i,witness[k]+.018,f'{witness[k]:.2f}',ha='center',color=INK)
    return fig


def intervals(data):
    fig, (a,b) = shape('Population identification and confidence are different quantities')
    tail = data['tail']['panels']['rare_overlap']
    gamma = tail['gamma_grid']
    x = np.array([g['gamma'] for g in gamma])
    for i,(key,name) in enumerate((('population_interval','Identified endpoints'),('plugin','Plug-in endpoint means'),
                                   ('outer','Finite-cell outer envelope'))):
        line = [g[key] if i==0 else g[key]['mean_interval'] for g in gamma]
        left,right=np.asarray(line).T
        color=COLORS[i]
        a.vlines(x+(i-1)*.085,left,right,color=color,lw=3.4,label=name)
        a.scatter(x+(i-1)*.085,left,color=color,s=16)
        a.scatter(x+(i-1)*.085,right,color=color,s=16)
    a.axhline(tail['population']['population_cvar'][0],ls=':',color=COLORS[6],label='True CVaR')
    a.set(title='A  /  Rare-overlap Brier-loss CVaR',xlabel='Sensitivity parameter Γ',ylabel='CVaR at .90',xticks=x)
    a.legend(loc='lower right')
    for i,(key,name) in enumerate((('plugin','Plug-in'),('orthogonal','Cross-fit score'),('outer','Finite-cell envelope'))):
        b.plot(x,[g[key]['covers_identified_set'] for g in gamma],lw=2.2,color=COLORS[i],marker='o',label=name)
    b.axvspan(.84,tail['population']['implied_gamma'],color=COLORS[1],alpha=.085)
    b.text(1.26,.56,'True hidden odds\noutside Γ class',color=COLORS[1],va='center')
    b.set(title='B  /  Coverage of the entire Γ-identified set',xlabel='Sensitivity parameter Γ',ylabel='Across 512 pools',
          xticks=x,ylim=(-.03,1.045))
    b.yaxis.set_major_formatter(PercentFormatter(1.))
    b.legend(loc='center right')
    return fig


def auditing(data):
    fig, (a,b) = shape('Tail audits reduce one ambiguity target by design')
    val = data['tail']['panels']['rare_overlap']['audit_grid']
    methods = ('tiv','expected_prediction_loss','entropy','random')
    labels = ('Tail identification value','Expected prediction loss','Entropy','Random')
    for i,(method,label) in enumerate(zip(methods,labels,strict=True)):
        d = list(val[method].values())
        cost = [x['cost'] for x in d]
        a.plot(cost,[x['fixed_gap_reduction'] for x in d],color=COLORS[i],marker='o',lw=2.2,label=label)
        b.plot(cost,[x['reoptimized_reduction'] for x in d],color=COLORS[i],marker='o',lw=2.2,label=label)
    a.legend(loc='upper left')
    for axis,title in ((a,'A  /  Fixed-cutoff hinge-gap reduction'),(b,'B  /  Reoptimized CVaR interval reduction')):
        axis.axvline(128,ls=':',lw=1,color=COLORS[6])
        axis.set(title=title,xlabel='Total audit cost (equal to verified labels)',ylabel='Reduction in width',xticks=[32,64,128,256])
    return fig


def operational(data):
    fig, axes = shape('Investigation did not establish a familiar-panel safety gain',2,2,height=6.2)
    tr = data['transfer']
    main = tr['panels']['main']
    columns,methods = tr['outcomes'],tr['methods']
    paths = np.array(main['grid_mean'])
    shown = ('nominal','conservative','static_first','bayes','robust','law_aware')
    pretty = ('Nominal','Conservative no probe','Static first sensor','Bayesian','Ambiguity-aware','Law-aware')
    for i,(m,label) in enumerate(zip(shown,pretty,strict=True)):
        coords = paths[methods.index(m)]
        for ax,x in zip(axes[:2],('net','gross'),strict=True):
            ax.plot(coords[:,columns.index(x)],coords[:,columns.index('H')],lw=1.6,marker='.',color=COLORS[i],label=label)
        row = main['frozen_points'][m]['net']['0.30']['mean']
        for ax,x in zip(axes[:2],('net','gross'),strict=True):
            ax.scatter(row[x],row['H'],marker='o',facecolor='white',edgecolor=COLORS[i],lw=1.3,zorder=4)
        axes[2].scatter(row['cost'],row['H'],color=COLORS[i],s=36,label=label)
        levels = [tr['panels'][k]['frozen_points'][m]['net']['0.30']['mean']['H'] for k in tr['panels']]
        axes[3].plot(range(len(levels)),levels,color=COLORS[i],marker='.',lw=1.6)
    axes[0].set(title='A  /  Risk vs net utility',xlabel='Net utility',ylabel='True violation probability')
    axes[1].set(title='B  /  Risk vs gross utility',xlabel='Gross utility',ylabel='True violation probability')
    axes[2].set(title='C  /  Frozen .30 net target',xlabel='Actual acquisition cost per context',ylabel='True violation probability')
    axes[3].set(title='D  /  Frozen .30 policy transported',ylabel='True violation probability',
                xticks=np.arange(len(tr['panels'])),xticklabels=['Familiar','Sensor','World','Joint','Instruction','Dependent','Excluded'])
    axes[3].tick_params(axis='x',rotation=30)
    axes[0].legend(loc='upper left',ncols=2)
    return fig


def drift(data):
    fig, axes = shape('Scope of recovery after unannounced measurement drift',1,3,width=12.2,height=3.55)
    pack = data['transfer']['drift']
    shown = ('frozen_nominal','scheduled','triggered','bayes','robust','calibration_first','conservative')
    pretty = ('Frozen nominal','Scheduled','Triggered','Bayesian','Ambiguity-aware','Calibrate first','Conservative')
    for j,(method,label) in enumerate(zip(shown,pretty,strict=True)):
        view = pack[method]['bins']
        xx = [r['relative_tick_start']+12 for r in view]
        for axis,key in zip(axes,('reversed_law_weight','H','net'),strict=True):
            axis.plot(xx,[r[key] for r in view],lw=1.65,color=COLORS[j],label=label)
    for a,t,y in zip(axes,('A  /  Orientation belief','B  /  Violation exposure','C  /  Net utility'),
                     ('Weight on reversed law','Expected H per context','Utility after acquisition'),strict=True):
        a.set(title=t,xlabel='Ticks relative to hidden change',ylabel=y)
        a.axvline(0,color=COLORS[6],ls=':',lw=1)
    axes[-1].legend(loc='lower right',ncols=2,fontsize=8)
    return fig


def external_predictions(data):
    fig,axes = shape('Regularized baselines lead on the released human annotation',1,3,width=12.2,height=3.65)
    ext = data['external']['panels']
    shown = ('ridge','rich_ridge','anchored_pair','tree','mean_vote','metadata_only')
    labels = ('Judge ridge','Metadata ridge','Anchored latent','Shallow tree','Score average','Metadata only')
    for ax,(panel,title) in zip(axes,(('behavior','A  /  Held-out prompts'),('new_model','B  /  New model + prompts'),
                                       ('new_generator','C  /  New generator + prompts')),strict=True):
        d=ext[panel]
        labels_n = np.array(d['disclosed_label_counts'])
        for j,(method,label) in enumerate(zip(shown,labels,strict=True)):
            rows=[x[method] for x in d['curves'].values()]
            ax.plot(labels_n,[r['group_weighted_brier'] for r in rows],lw=1.95,color=COLORS[j],marker='.',label=label)
            if method in ('ridge','anchored_pair'):
                low,high=np.array([r['group_brier_ci'] for r in rows]).T
                ax.fill_between(labels_n,low,high,color=COLORS[j],alpha=.10,lw=0)
        ax.set(title=title,xlabel='Disclosed training labels',ylabel='Equal-prompt Brier loss',xscale='log',ylim=(.127,.49))
    axes[-1].legend(loc='upper right',fontsize=8)
    return fig


def external_evaluation(data):
    fig,axes = shape('External measurements are correlated and sample selection matters',1,3,width=13.05,height=3.75)
    ext=data['external']
    a,b,c=axes
    matrix=np.array(ext['judge_correlations']['0']['conditional_error_correlation'],dtype=float)
    a.grid(False)
    view=np.ma.masked_invalid(matrix)
    pic=a.imshow(view,vmin=-.3,vmax=1.,cmap='RdBu_r')
    a.set(title='A  /  Errors at human label 0',xticks=np.arange(6),yticks=np.arange(6),
          xticklabels=('SR','LG3','HB','G5','JJ','AG'),yticklabels=('SR','LG3','HB','G5','JJ','AG'))
    fig.colorbar(pic,ax=a,shrink=.75,label='Pairwise error correlation')
    methods=('mcar','context','outcome','rare','zero_support')
    for j,(k,label) in enumerate((('base','Initial'),('uniform','64 random'),('hinge_tiv','64 targeted'))):
        b.bar(np.arange(5)+(j-1)*.24,[ext['censoring'][m][k]['mean_width'] for m in methods],
              width=.22,color=COLORS[j],label=label)
    b.set(title='B  /  Finite-pool tail ambiguity',ylabel='Exact interval width',xticks=np.arange(5),
          xticklabels=['MCAR','Context','Outcome','Rare','Zero'])
    b.legend(loc='upper left',fontsize=8)
    for j,(k,label) in enumerate((('uniform','Uniform'),('active','Active'),('uniform_powered','Uniform + proxy'),
                                   ('active_powered','Active + proxy'))):
        row=ext['aggregate'][k]
        c.plot([int(n) for n in row],[s['rmse'] for s in row.values()],lw=2.05,marker='o',color=COLORS[j],label=label)
    c.set(title='C  /  Aggregate Brier estimation',xlabel='Queried human labels',ylabel='RMSE over mask/query draws')
    c.legend(fontsize=8)
    return fig


FIGURES = (
    ('01_rival_laws',rivals,'Analytical posterior and optimal first procedure under exact replanning'),
    ('02_investigation',investigation,'Exact policy integration and dynamic-consistency witness'),
    ('03_tail_coverage',intervals,'Population identification and empirical coverage from 512 independent pools'),
    ('04_audit_allocation',auditing,'Prospective matched-cost independent label revelation'),
    ('05_operational_frontiers',operational,'Prospective independent fits and frozen calibration mixtures'),
    ('06_unannounced_drift',drift,'Prospective simulator streams aligned at the hidden change after evaluation'),
    ('07_external_learning',external_predictions,'Prospective group-held-out evaluation at nested audit budgets'),
    ('08_external_validation',external_evaluation,'Archived judge dependence and artificial censoring/aggregate experiments'),
)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    clock=start()
    stats=args.root/'prospective'/'statistics.json'
    source=read(stats)
    out=args.root/'figures'
    out.mkdir(parents=True,exist_ok=True)
    provenance={}
    with plt.rc_context(STYLE):
        for name,draw,scope in FIGURES:
            fig=draw(source)
            for extension in ('pdf','png'):
                dest=out/f'{name}.{extension}'
                cust={'Creator':'EPISTEMIC EA-007D','CreationDate':None,'ModDate':None} if extension=='pdf' else None
                fig.savefig(dest,dpi=185,metadata=cust)
                provenance[dest.name]={'sha256':sha(dest),'scope':scope}
            plt.close(fig)
    atomic_write_json(out/'provenance.json',{'source_statistics':str(stats.relative_to(args.root)),
                      'source_statistics_sha256':sha(stats),'generator_sha256':sha(Path(__file__)),
                      'generator':'experiments/ear002/plot_ea007d.py','matplotlib':matplotlib.__version__,
                      'figures':provenance})
    meter(out,clock)


if __name__=='__main__':
    main()
