"""Post-hoc K=10 investigation from saved parameters, responses and logits only."""

import sys
from pathlib import Path
_PUBLICATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PUBLICATION_ROOT))
sys.path.insert(0, str(_PUBLICATION_ROOT / "scripts"))
import base64
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from IPython.display import display, Markdown
from src.diversity_analysis import Analysis, COLORS
from src.train import atomic_json, digest, check_marker
from atomic_write_retry import atomic_write_retries

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results/device_diversity'
OUTPUT = RESULTS/'k10_investigation'
KS = [1,10,100,1000,4000]


def describe(values):
    x = np.asarray(values,dtype=float)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),
        std_population=float(x.std(ddof=0)),minimum=float(x.min()),
        **{f'q{q:02d}':float(np.quantile(x,q/100)) for q in (5,25,75,95)},maximum=float(x.max()))


class Focus(Analysis):
    def __init__(self):
        super().__init__(RESULTS)
        self.output = OUTPUT
        self.figures = OUTPUT/'figures'
        self.figures.mkdir(parents=True,exist_ok=True)

    def parameters(self):
        inventory = json.loads((self.path/'inventory.json').read_text())
        rows = [dict(rank=p['rank'],original_training_row=p['original_training_row'],
            original_recording_id=p['original_recording_id'],retained_in_k1=p['rank']==0,
            **{f'{role}_{key}':value for role in ('speaker','microphone') for key,value in p[role].items()}) for p in inventory]
        self.parameters_table = pd.DataFrame(rows)
        names = [c for c in self.parameters_table if c.startswith(('speaker_','microphone_'))]
        assert len(rows)==4000 and len(names)==10
        pairs = self.parameters_table.head(10)
        pairs.to_csv(self.output/'k10_exact_parameter_pairs.csv',index=False)
        self.parameters_table.to_csv(self.output/'all_parameter_pairs.csv',index=False)
        summary = [dict(k=k,parameter=name,**describe(self.parameters_table[name].iloc[:k])) for k in KS for name in names]
        pd.DataFrame(summary).to_csv(self.output/'parameter_statistics.csv',index=False)
        with pd.option_context('display.max_columns',None,'display.precision',17):
            display(pairs.drop(columns='original_recording_id'))
        display(Markdown('Rank **0**, original training row **1149**, is the exact pair retained in K=1. '
            'CSV files retain full floating-point precision and original recording IDs. SD is population SD; K=1 SD is zero, not an uncertainty estimate.'))
        fig,axes = plt.subplots(2,5,figsize=(17,7))
        for ax,name in zip(axes.flat,names):
            for k,color in zip(KS,COLORS):
                x=np.sort(self.parameters_table[name].iloc[:k])
                ax.step(x,np.arange(1,k+1)/k,where='post',color=color,label=f'K={k}')
                if k==1: ax.scatter(x,[1],color=color,s=20)
            ax.set(title=name.replace('_',' '),ylabel='Empirical CDF',ylim=(0,1.03))
            ax.legend(fontsize=7)
        self.save(fig,'parameter_distributions')

    def filtering(self):
        source=self.path/'responses'
        f=np.load(source/'frequency_hz.npy'); mask=(f>=100)&(f<=7500); frequency=f[mask]
        magnitude=np.load(source/'magnitude_db.npy',mmap_mode='r')
        phase=np.load(source/'phase_radians.npy',mmap_mode='r')
        assert magnitude.shape==phase.shape==(4000,3,4099)
        severity=pd.read_csv(source/'severity.csv')
        rows=[]
        for ri,role in enumerate(('speaker','microphone','combined')):
            gains=np.asarray(magnitude[:,ri,mask]); angles=np.asarray(phase[:,ri,mask])
            assert np.isfinite(gains).all() and np.isfinite(angles).all()
            delay=-1000*np.gradient(angles,frequency,axis=1,edge_order=2)/(2*np.pi)
            np.save(self.output/f'{role}_group_delay_ms.npy',delay,allow_pickle=False)
            relative_power=10**((gains-gains.max(axis=1,keepdims=True))/10)
            erb=np.trapezoid(relative_power,frequency,axis=1)
            occupied=np.trapezoid((gains>=gains.max(axis=1,keepdims=True)-3).astype(float),frequency,axis=1)
            for i in range(4000):
                rows.append(dict(configuration_rank=i,role=role,equivalent_bandwidth_hz=float(erb[i]),
                    occupied_minus3db_width_hz=float(occupied[i]),
                    mean_phase_rad=float(np.trapezoid(angles[i],frequency)/7400),
                    phase_span_rad=float(np.ptp(angles[i])),
                    mean_group_delay_ms=float(np.trapezoid(delay[i],frequency)/7400),
                    median_group_delay_ms=float(np.median(delay[i])),
                    p05_group_delay_ms=float(np.quantile(delay[i],.05)),
                    p95_group_delay_ms=float(np.quantile(delay[i],.95)),
                    minimum_group_delay_ms=float(delay[i].min()),maximum_group_delay_ms=float(delay[i].max())))
        np.save(self.output/'group_delay_frequency_hz.npy',frequency,allow_pickle=False)
        self.filtering_table=severity.merge(pd.DataFrame(rows),on=['configuration_rank','role'],validate='one_to_one')
        for band in ('low','high'):
            self.filtering_table[f'{band}_band_attenuation_db']=-self.filtering_table[f'{band}_band_mean_gain_db']
        self.filtering_table.to_csv(self.output/'per_configuration_filtering.csv',index=False)
        names=[c for c in self.filtering_table if c not in ('configuration_rank','original_training_row','role')]
        summary=[dict(k=k,role=role,metric=name,**describe(self.filtering_table.loc[
            (self.filtering_table.configuration_rank<k)&(self.filtering_table.role==role),name]))
            for k in KS for role in ('speaker','microphone','combined') for name in names]
        pd.DataFrame(summary).to_csv(self.output/'filtering_statistics.csv',index=False)
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        delays=np.load(self.output/'combined_group_delay_ms.npy',mmap_mode='r')
        for i in range(10):
            color=plt.cm.Blues(.35+.6*i/9)
            for ax,values in zip(axes,(magnitude[i,2,mask],phase[i,2,mask],delays[i])):
                ax.plot(frequency,values,color=color,ls='--' if i==0 else '-',lw=2.4 if i==0 else 1,
                        label=f'Pair {i}'+(' (K=1)' if i==0 else ''))
        for ax,label in zip(axes,('Magnitude (dB)','Unwrapped phase (rad)','Group delay (ms)')):
            ax.set(xlabel='Frequency (Hz)',ylabel=label); ax.legend(fontsize=6,ncol=2)
        self.save(fig,'k10_individual_combined_responses')
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for k,color in zip(KS,COLORS):
            for ax,values in zip(axes,(magnitude[:k,2,mask],phase[:k,2,mask],delays[:k])):
                quantile=np.quantile(values,[.1,.5,.9],axis=0)
                ax.plot(frequency,quantile[1],color=color,label=f'K={k}')
                ax.fill_between(frequency,quantile[0],quantile[2],color=color,alpha=.12)
        for ax,label in zip(axes,('Magnitude (dB)','Unwrapped phase (rad)','Group delay (ms)')):
            ax.set(xlabel='Frequency (Hz)',ylabel=label,title='Median and P10–P90'); ax.legend(fontsize=8)
        self.save(fig,'inventory_response_comparison')
        names=['rms_gain_deviation_db','low_band_attenuation_db','high_band_attenuation_db',
               'equivalent_bandwidth_hz','occupied_minus3db_width_hz','mean_group_delay_ms']
        fig,axes=plt.subplots(2,3,figsize=(13,7))
        for ax,name in zip(axes.flat,names):
            for k,color in zip(KS,COLORS):
                x=np.sort(self.filtering_table.loc[(self.filtering_table.role=='combined')&(self.filtering_table.configuration_rank<k),name])
                ax.step(x,np.arange(1,k+1)/k,where='post',color=color,label=f'K={k}')
            ax.set(title=name.replace('_',' '),ylabel='Empirical CDF'); ax.legend(fontsize=7)
        self.save(fig,'severity_bandwidth_delay_distributions')
        atomic_json(self.output/'definitions.json',dict(
            band_hz=[100,7500],effective_bandwidth='Equivalent rectangular bandwidth: integral of linear power response divided by maximum in-band power, over 100–7500 Hz.',
            minus3db_width='Grid-based occupied width: trapezoidal integral of indicator(gain >= in-band maximum minus 3 dB). May include disjoint intervals; not a fitted cutoff pair.',
            group_delay='-1000/(2*pi) d(unwrapped phase)/df; NumPy gradient with actual nonuniform saved frequency grid and second-order boundary differences; milliseconds.',
            phase='Saved unwrapped phase convention; absolute offset is conventional. Phase slope/group delay is the interpretable timing descriptor, not codec or acoustic latency.',
            attenuation='Negative saved band-mean gain in dB; negative attenuation denotes boost.',
            uncertainty='Finite-grid derived descriptors, not independent physical measurements. No resynthesis, new filter response evaluation, or tuning.'))

    def logits(self):
        rows=[]; separation=[]
        test=self.predictions[self.predictions.split=='rerecorded_test']
        for k in KS:
            p=test[test.k==k]; real=p[p.label==0].logit.to_numpy(); fake=p[p.label==1].logit.to_numpy()
            for label,x in [('real',real),('fake',fake)]:
                rows.append(dict(k=k,label=label,**describe(x),predicted_fake_fraction=float(np.mean(x>=0))))
            scale=np.sqrt((real.var()+fake.var())/2)
            separation.append(dict(k=k,mean_fake_minus_real=float(fake.mean()-real.mean()),
                median_fake_minus_real=float(np.median(fake)-np.median(real)),
                standardized_mean_separation=float((fake.mean()-real.mean())/scale),
                predicted_fake_fraction=float(np.mean(p.logit>=0)),predicted_real_fraction=float(np.mean(p.logit<0)),
                real_mean=float(real.mean()),fake_mean=float(fake.mean()),
                real_mean_shift_vs_k4000=float(real.mean()-test[(test.k==4000)&(test.label==0)].logit.mean()),
                fake_mean_shift_vs_k4000=float(fake.mean()-test[(test.k==4000)&(test.label==1)].logit.mean())))
        pd.DataFrame(rows).to_csv(self.output/'test_logit_statistics.csv',index=False)
        self.separation=pd.DataFrame(separation)
        self.separation.to_csv(self.output/'test_class_separation.csv',index=False)
        display(pd.DataFrame(rows)); display(self.separation)
        low,high=float(test.logit.min()),float(test.logit.max()); margin=(high-low)*.04
        bins=np.linspace(low-margin,high+margin,61)
        hist=[]; fig,axes=plt.subplots(1,5,figsize=(17,3.8),sharex=True,sharey=True)
        for ax,k in zip(axes,KS):
            p=test[test.k==k]
            for label,color in [(0,COLORS[0]),(1,COLORS[1])]:
                values=p[p.label==label].logit
                counts,_=np.histogram(values,bins=bins)
                hist.extend(dict(k=k,label=label,left=float(bins[i]),right=float(bins[i+1]),count=int(n),density=float(n/(len(values)*(bins[i+1]-bins[i])))) for i,n in enumerate(counts))
                ax.hist(values,bins=bins,density=True,histtype='step',color=color,label=['real','fake'][label],lw=1.8)
            ax.axvline(0,color=COLORS[2],ls='--'); ax.set(title=f'K={k}',xlabel='Raw logit',ylabel='Density',xlim=(bins[0],bins[-1])); ax.legend(fontsize=8)
        pd.DataFrame(hist).to_csv(self.output/'test_logit_histograms.csv',index=False)
        self.save(fig,'test_logits_identical_axes')

    def associations(self):
        descriptors=['rms_gain_deviation_db','low_band_attenuation_db','high_band_attenuation_db',
                     'equivalent_bandwidth_hz','mean_group_delay_ms']
        x=pd.DataFrame([dict(k=k,**{name:float(self.filtering_table.loc[(self.filtering_table.role=='combined')&
            (self.filtering_table.configuration_rank<k),name].mean()) for name in descriptors}) for k in KS])
        table=x.merge(self.separation,on='k').merge(self.metrics[self.metrics.domain=='rerecorded_test'],on='k')
        table.to_csv(self.output/'inventory_level_associations.csv',index=False)
        correlations=[]
        outcomes=['real_mean','fake_mean','real_mean_shift_vs_k4000','fake_mean_shift_vs_k4000','roc_auc','accuracy','predicted_fake_fraction']
        for name in descriptors:
            for outcome in outcomes:
                correlations.append(dict(descriptor=name,outcome=outcome,n_models=5,
                    pearson_r=float(np.corrcoef(table[name],table[outcome])[0,1]),
                    spearman_rho=float(spearmanr(table[name],table[outcome]).statistic)))
        pd.DataFrame(correlations).to_csv(self.output/'descriptive_correlations.csv',index=False)
        fig,axes=plt.subplots(2,3,figsize=(13,7))
        for ax,(name,outcome) in zip(axes.flat,[('rms_gain_deviation_db','real_mean'),('rms_gain_deviation_db','fake_mean'),
            ('rms_gain_deviation_db','accuracy'),('rms_gain_deviation_db','roc_auc'),('equivalent_bandwidth_hz','accuracy'),('predicted_fake_fraction','accuracy')]):
            for k,color in zip(KS,COLORS):
                r=table[table.k==k].iloc[0]; ax.scatter(r[name],r[outcome],color=color)
                ax.annotate(str(k),(r[name],r[outcome]),xytext=(4,4),textcoords='offset points',fontsize=8)
            ax.set(xlabel=name.replace('_',' '),ylabel=outcome.replace('_',' ')); ax.grid(alpha=.15)
        self.save(fig,'descriptive_associations')
        display(table[['k','roc_auc','eer','accuracy','predicted_fake_fraction']+descriptors])
        r=table[table.k==10].iloc[0]; one=table[table.k==1].iloc[0]
        text=(f'**Observed:** K=10 accuracy is {r.accuracy:.10%} (601/816), AUC {r.roc_auc:.9f}, '
            f'EER {r.eer:.9f}. It predicts fake for {r.predicted_fake_fraction:.6%} of test recordings. '
            f'K=1 has higher AUC ({one.roc_auc:.9f}) but lower accuracy ({one.accuracy:.6%}). '
            'Thus K=10’s accuracy advantage is not an across-the-board discrimination advantage. Its class distributions '
            'place the fixed zero threshold more usefully; the larger inventories mostly predict real despite meaningful ranking. '
            '**Hypotheses:** inventory severity and spectral coverage may relate to learned score offsets, but these five models '
            'cannot identify causes. Correlations are descriptive only: five dependent nested inventories, one trained model per K, '
            'severity and assignment confounding, and post-hoc selection of K=10 using observed test accuracy. '
            'No per-recording severity-to-test-logit association is identifiable: test recordings are not assigned training device pairs. '
            'Parameter diversity does not establish physical-device diversity; source independence and voice/TTS confounding remain unresolved. '
            'No threshold was optimized, and no p-values or significance claims are provided.')
        (self.output/'interpretation.md').write_text(text+'\n',encoding='utf-8')
        display(Markdown(text))


def execute():
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    started=time.perf_counter()
    notebook_path=ROOT/'notebooks/diversity_analysis.ipynb'
    OUTPUT.mkdir(exist_ok=True)
    protected={p:digest(p) for directory in (RESULTS,ROOT/'results/augmentation_comparison',ROOT/'results/stage14a_matched_validation')
               for p in directory.rglob('*') if p.is_file() and OUTPUT not in p.parents}
    for k in KS:
        assert check_marker(RESULTS/f'k_{k}','trained.json')
        for domain in ('clean_validation','matched_device_validation','rerecorded_test'):
            assert check_marker(RESULTS/f'k_{k}'/domain,'complete.json')
    assert check_marker(RESULTS/'responses','complete.json')
    backup=OUTPUT/'diversity_analysis_before_k10.ipynb'
    if not backup.exists(): shutil.copyfile(notebook_path,backup)
    notebook=json.loads(backup.read_text(encoding='utf-8'))
    codes=[c for c in notebook['cells'] if c['cell_type']=='code']
    # Existing analyses also execute, but export into a new supplementary folder.
    source=''.join(codes[0]['source'])
    source=source.replace('a.verify()',"a.output = root/'results/device_diversity/k10_investigation/reexecuted_overview'\na.figures = a.output/'figures'\na.figures.mkdir(parents=True, exist_ok=True)\na.verify()")
    codes[0]['source']=[source]
    notebook['cells'].append(dict(cell_type='markdown',id='k10-focus-title',metadata={},source=[
        '## Focused K=10 post-hoc investigation\nSaved parameters, response arrays and predictions only. Original numerical results and figures are preserved. Derived definitions and full-precision tables are exported separately.']))
    sources=['from diversity_k10_analysis import Focus\nfocus = Focus()\nfocus.parameters()',
             'focus.filtering()','focus.logits()','focus.associations()']
    for i,source in enumerate(sources):
        notebook['cells'].append(dict(cell_type='code',id=f'k10-focus-{i}',metadata={},source=[source],outputs=[],execution_count=None))
    shell=InteractiveShell.instance(); count=0
    for cell in notebook['cells']:
        if cell['cell_type']!='code': continue
        count+=1; cell['execution_count']=count; cell['outputs']=[]
        with capture_output() as captured:
            result=shell.run_cell(''.join(cell['source']),store_history=False)
        for name,value in [('stdout',captured.stdout),('stderr',captured.stderr)]:
            if value: cell['outputs'].append(dict(output_type='stream',name=name,text=value))
        for item in captured.outputs:
            data={k:base64.b64encode(v).decode('ascii') if isinstance(v,bytes) else v for k,v in item.data.items()}
            cell['outputs'].append(dict(output_type='display_data',data=data,metadata=item.metadata))
        error=result.error_before_exec or result.error_in_exec
        if error: raise RuntimeError(f'Cell {count}: {error}') from error
        print(f'Notebook cell {count} passed',flush=True)
    assert all(digest(p)==expected for p,expected in protected.items())
    atomic_json(notebook_path,notebook)
    atomic_json(OUTPUT/'validation_report.json',dict(status='passed',executed_cells=count,
        protected_existing_files_unchanged=len(protected),notebook_sha256=digest(notebook_path),
        original_notebook_sha256=digest(backup),script_sha256=digest(Path(__file__)),seconds=time.perf_counter()-started,
        training=False,inference=False,audio_loading=False,
        provenance_note='Original analysis/complete.json remains unchanged and references the archived pre-extension notebook hash. The extended notebook is authenticated here; the old marker no longer authenticates its current contents.'))


if __name__=='__main__':
    from atomic_write_retry import legacy_layout
    with legacy_layout(_PUBLICATION_ROOT):
        import argparse
        argparse.ArgumentParser(description=__doc__).parse_args()
        with atomic_write_retries():
            execute()
