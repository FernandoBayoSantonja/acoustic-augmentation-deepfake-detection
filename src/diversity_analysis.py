"""Saved-artifact-only analysis and dependency-free notebook execution."""
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown

from src.train import atomic_json, atomic_csv, check_marker, mark

COLORS = ['#0097FF', '#0B0F25', '#000E39', '#547DA6', '#92BEDD']
DOMAINS = ('clean_validation', 'matched_device_validation', 'rerecorded_test')


class Analysis:
    def __init__(self, directory):
        self.path = Path(directory)
        self.output = self.path/'analysis'
        self.figures = self.output/'figures'
        self.figures.mkdir(parents=True, exist_ok=True)
        self.config = json.loads((self.path/'experiment.json').read_text())
        self.metrics = pd.read_csv(self.path/'metrics.csv')
        self.predictions = pd.read_csv(self.path/'predictions.csv')
        self.ks = self.config['ks']
        plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
            'axes.spines.right': False, 'axes.labelcolor': '#0B0F25',
            'text.color': '#0B0F25', 'pdf.fonttype': 42})

    def save(self, fig, name):
        if self.config['smoke']:
            fig.suptitle('SMOKE TEST ONLY — test domain uses validation proxy', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .96))
        for extension in ('pdf', 'png'):
            fig.savefig(self.figures/f'{name}.{extension}', dpi=300, bbox_inches='tight')
        display(Image(filename=str(self.figures/f'{name}.png'), width=1000))
        plt.close(fig)

    def verify(self):
        from run_diversity import extended_metrics
        checks = []
        for k in self.ks:
            for domain in DOMAINS:
                p = self.predictions[(self.predictions.k == k) & (self.predictions.split == domain)]
                records = self.config['test' if domain == DOMAINS[2] else 'validation']
                assert p.recording_id.tolist() == [r['id'] for r in records]
                y = np.array([int(r['label'] == 'fake') for r in records])
                np.testing.assert_array_equal(p.label, y)
                assert p.recording_id.is_unique and (y == 0).sum() == (y == 1).sum()
                np.testing.assert_array_equal(p.prediction, p.logit >= 0)
                from scipy.special import expit
                np.testing.assert_allclose(p.probability, expit(p.logit), atol=1e-15)
                metrics = extended_metrics(y, p.logit.to_numpy())
                saved = self.metrics[(self.metrics.k == k) & (self.metrics.domain == domain)].iloc[0]
                for name, value in metrics.items():
                    np.testing.assert_allclose(value, saved[name], atol=1e-12, rtol=1e-12)
                checks.append(dict(k=k, domain=domain, count=len(y), real=int((y == 0).sum()),
                                   fake=int(y.sum()), status='passed'))
        atomic_csv(self.output/'validation_checks.csv', checks)
        display(pd.DataFrame(checks))

    def tables(self):
        names = ['roc_auc','eer','accuracy','balanced_accuracy','log_loss','precision','recall','f1','specificity']
        rows = []
        for row in self.metrics.to_dict('records'):
            baseline = self.path/'baseline'/row['domain']/'metrics.json'
            b = json.loads(baseline.read_text()) if baseline.exists() else None
            rows.append(dict(**row, **{f'delta_baseline_{n}': row[n]-b[n] if b else None for n in names}))
        atomic_csv(self.output/'comparative_metrics.csv', rows)
        gaps = []
        for k in self.ks:
            subset = self.metrics[self.metrics.k == k].set_index('domain')
            for domain in DOMAINS[1:]:
                gaps.append(dict(k=k, domain=domain, convention='domain minus clean validation',
                    **{n: float(subset.loc[domain,n]-subset.loc[DOMAINS[0],n]) for n in names}))
        atomic_csv(self.output/'generalization_gaps.csv', gaps)
        display(pd.DataFrame(rows)[['k','domain']+names])
        display(pd.DataFrame(gaps))
        fig, axes = plt.subplots(2, 3, figsize=(13,7))
        for j, domain in enumerate(DOMAINS):
            subset = self.metrics[self.metrics.domain == domain].sort_values('k')
            for i, name in enumerate(('roc_auc','eer')):
                ax = axes[i,j]
                ax.plot(subset.k, subset[name], 'o-', color=COLORS[0])
                baseline = self.path/'baseline'/domain/'metrics.json'
                if baseline.exists():
                    ax.axhline(json.loads(baseline.read_text())[name], color=COLORS[1], ls='--', label='Baseline')
                    ax.legend()
                ax.set(xscale='log', xlabel='K', ylabel=name, title=domain.replace('_',' '))
                ax.set_xticks(self.ks, [str(k) for k in self.ks]); ax.grid(alpha=.2)
        self.save(fig, 'auc_eer_vs_k')

    def learning(self):
        history = pd.read_csv(self.path/'training_history.csv')
        fig, axes = plt.subplots(1, 2, figsize=(12,4))
        for k, color in zip(self.ks, COLORS):
            h = history[history.k == k]
            for ax, name in zip(axes, ('train_log_loss','validation_log_loss')):
                ax.plot(h.epoch, h[name], color=color, label=f'K={k}')
                ax.set(xlabel='Epoch', ylabel='Log loss', title=name.replace('_',' '))
                ax.legend(); ax.grid(alpha=.2)
        self.save(fig, 'learning_curves')

    def curves(self):
        for curve, x, y in [('roc','fpr','tpr'), ('precision_recall','recall','precision')]:
            fig, axes = plt.subplots(1,3, figsize=(13,4))
            for ax, domain in zip(axes, DOMAINS):
                for k, color in zip(self.ks, COLORS):
                    p = pd.read_csv(self.path/f'k_{k}'/domain/f'{curve}.csv')
                    ax.plot(p[x],p[y],color=color,label=f'K={k}')
                baseline = self.path/'baseline'/domain/f'{curve}.csv'
                if baseline.exists():
                    p = pd.read_csv(baseline)
                    ax.plot(p[x],p[y],color='#777777',ls='--',label='Baseline')
                ax.set(xlabel=x,ylabel=y,title=domain.replace('_',' '),xlim=(0,1),ylim=(0,1.02))
                ax.legend(fontsize=8); ax.grid(alpha=.2)
            self.save(fig,curve)

    def confusion_and_logits(self):
        limit = max(1, float(np.abs(self.predictions.logit).max())*1.05)
        bins = np.linspace(-limit, limit, 61)
        for k in self.ks:
            fig, axes = plt.subplots(1,3,figsize=(11,3.5))
            for ax, domain in zip(axes,DOMAINS):
                row = self.metrics[(self.metrics.k == k)&(self.metrics.domain == domain)].iloc[0]
                matrix = np.array([[row.tn,row.fp],[row.fn,row.tp]],dtype=int)
                ax.imshow(matrix,cmap='Blues',vmin=0,vmax=len(self.config['validation'])//2)
                for i in range(2):
                    for j in range(2):
                        ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j] > matrix.max()/2 else '#0B0F25')
                ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['real','fake'],yticklabels=['real','fake'],
                       xlabel='Predicted',ylabel='True',title=f'K={k}: {domain.replace("_"," ")}')
            self.save(fig,f'confusion_k_{k}')
            fig, axes = plt.subplots(1,3,figsize=(12,3.5),sharex=True,sharey=True)
            for ax,domain in zip(axes,DOMAINS):
                p = self.predictions[(self.predictions.k == k)&(self.predictions.split == domain)]
                for label,color in [(0,COLORS[0]),(1,COLORS[1])]:
                    ax.hist(p[p.label == label].logit,bins=bins,density=True,histtype='step',lw=1.8,
                            label=['real','fake'][label],color=color)
                ax.axvline(0,color=COLORS[2],ls='--',label='Threshold')
                ax.set(xlim=(-limit,limit),xlabel='Raw logit',ylabel='Density',title=domain.replace('_',' '))
                ax.legend(fontsize=8)
            self.save(fig,f'logits_k_{k}')

    def responses(self):
        directory = self.path/'responses'
        f = np.load(directory/'frequency_hz.npy')
        severity = pd.read_csv(directory/'severity.csv')
        summary = []
        for k in self.ks:
            for role in ('speaker','microphone','combined'):
                subset = severity[(severity.configuration_rank < k)&(severity.role == role)]
                for metric in ('rms_gain_deviation_db','low_band_mean_gain_db','high_band_mean_gain_db'):
                    values = subset[metric].to_numpy()
                    summary.append(dict(k=k,role=role,metric=metric,available_configurations=len(values),
                        mean=float(values.mean()),std=float(values.std()),minimum=float(values.min()),
                        p10=float(np.quantile(values,.1)),median=float(np.median(values)),
                        p90=float(np.quantile(values,.9)),maximum=float(values.max())))
        atomic_csv(self.output/'severity_summary.csv',summary)
        display(pd.DataFrame(summary))
        for filename,ylabel in [('magnitude_db','Magnitude (dB)'),('phase_radians','Phase (radians)')]:
            array = np.load(directory/f'{filename}.npy',mmap_mode='r')
            bands = np.full((len(self.ks),3,3,len(f)),np.nan)
            fig,axes = plt.subplots(1,3,figsize=(13,4))
            for role_index,(ax,role) in enumerate(zip(axes,('speaker','microphone','combined'))):
                for ki,(k,color) in enumerate(zip(self.ks,COLORS)):
                    values = array[:min(k,len(array)),role_index]
                    valid = np.isfinite(values).any(axis=0)
                    quantiles = np.nanquantile(values[:,valid],[.1,.5,.9],axis=0)
                    bands[ki,role_index][:,valid] = quantiles
                    ax.plot(f[valid],quantiles[1],color=color,label=f'K={k}')
                    ax.fill_between(f[valid],quantiles[0],quantiles[2],color=color,alpha=.10)
                ax.set(xlim=(100,7500),xlabel='Frequency (Hz)',ylabel=ylabel,title=role+' (median, P10–P90)')
                if filename == 'magnitude_db': ax.set_ylim(-65,10)
                ax.legend(fontsize=8)
            np.save(self.output/f'{filename}_quantiles.npy',bands,allow_pickle=False)
            self.save(fig,filename+'_distributions')
        fig,axes = plt.subplots(1,3,figsize=(13,4))
        for ax,metric in zip(axes,('rms_gain_deviation_db','low_band_mean_gain_db','high_band_mean_gain_db')):
            groups = [severity[(severity.configuration_rank<k)&(severity.role=='combined')][metric].to_numpy() for k in self.ks]
            ax.boxplot(groups,tick_labels=[str(k) for k in self.ks],showfliers=False,
                       medianprops={'color':COLORS[0]},boxprops={'color':COLORS[1]})
            ax.set(xlabel='K',ylabel='dB',title=metric.replace('_',' '))
        self.save(fig,'severity_distributions')
        atomic_json(self.output/'response_summary_metadata.json',dict(k=self.ks,roles=['speaker','microphone','combined'],
            quantiles=[.1,.5,.9],axes=['k','role','quantile','frequency'],frequency_file='../responses/frequency_hz.npy',
            smoke_available_configurations=10 if self.config['smoke'] else 4000))

    def interpretation(self):
        if self.config['smoke']:
            display(Markdown('**Smoke outputs validate software only. No diversity conclusions are supported.** '
                'K=1/10 use 20 development recordings and two epochs; K=4000 is the historical model. '
                'The test-domain column uses two clean-validation recordings; only ten response configurations were computed.'))
        else:
            p = self.metrics[self.metrics.domain==DOMAINS[2]]
            display(Markdown(f'**Observed:** across the five prespecified K values, test AUC ranges from '
                f'{p.roc_auc.min():.6f} to {p.roc_auc.max():.6f}, EER from {p.eer.min():.6f} to '
                f'{p.eer.max():.6f}, and accuracy from {p.accuracy.min():.6f} to {p.accuracy.max():.6f}. '
                'The tables report all comparisons without choosing a winning setting. '
                '**Hypotheses:** diversity may improve transfer, but changing severity distributions and '
                'configuration assignments can also explain differences. AUC/accuracy disagreement may reflect '
                'threshold placement; no optimized threshold is evaluated. These observations do not isolate a causal diversity effect.'))
        display(Markdown('\n'.join('- '+x for x in self.config['limitations'])))
        display(Markdown('Baseline references exist only for clean validation and rerecorded test. '
            'EER is descriptive; classification uses probability 0.5 throughout. '
            'Original K=4000 artifacts are reused; unavailable historical component runtimes remain missing.'))


def execute_analysis(root, results):
    """Build and execute notebook from saved numerical results, retaining outputs."""
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    output = results/'analysis'
    output.mkdir(exist_ok=True)
    if check_marker(output,'complete.json'):
        return
    notebook_path = root/'notebooks/diversity_analysis.ipynb'
    smoke = json.loads((results/'experiment.json').read_text())['smoke']
    title = '# Device diversity — '+('SMOKE TEST ONLY' if smoke else 'exploratory single-inventory experiment')
    cells = [dict(cell_type='markdown',metadata={},source=[title+'\n\nSaved results only; no audio loading, inference or training in this notebook.'])]
    sources = [f'from pathlib import Path\nimport sys\nroot = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/"run_diversity.py").is_file())\nif str(root) not in sys.path: sys.path.insert(0, str(root))\nfrom src.diversity_analysis import Analysis\na = Analysis(root/{results.relative_to(root).as_posix()!r})\na.verify()',
               'a.tables()', 'a.learning()', 'a.curves()', 'a.confusion_and_logits()', 'a.responses()', 'a.interpretation()']
    cells += [dict(cell_type='code',metadata={},source=[s],execution_count=None,outputs=[]) for s in sources]
    for index,cell in enumerate(cells):
        cell['id'] = f'diversity-{index}'
    notebook = dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},
        'language_info':{'name':'python','version':'3'},'diversity_smoke':smoke},cells=cells)
    shell = InteractiveShell.instance()
    for count,cell in enumerate(cells[1:],1):
        cell['execution_count'] = count
        with capture_output() as captured:
            result = shell.run_cell(''.join(cell['source']),store_history=False)
        for name,value in [('stdout',captured.stdout),('stderr',captured.stderr)]:
            if value: cell['outputs'].append(dict(output_type='stream',name=name,text=value))
        for item in captured.outputs:
            data = {k:base64.b64encode(v).decode('ascii') if isinstance(v,bytes) else v for k,v in item.data.items()}
            cell['outputs'].append(dict(output_type='display_data',data=data,metadata=item.metadata))
        error = result.error_before_exec or result.error_in_exec
        if error:
            cell['outputs'].append(dict(output_type='error',ename=type(error).__name__,evalue=str(error),traceback=[]))
        atomic_json(notebook_path,notebook)
        if error: raise RuntimeError(f'Diversity analysis cell {count}: {error}') from error
    files = [p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file() and p.name!='complete.json']
    mark(output,'complete.json',files+[str(notebook_path)])
