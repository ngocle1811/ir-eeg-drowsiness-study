"""Reproduce the three inspected trigger-waveform panels; no model fitting."""
from audit_ab import *
import pyedflib,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
records=list(csv.DictReader((OUT/'B_reactions.csv').open(encoding='utf-8-sig')))
bad=[r for r in records if abs(float(r['stim_delta_ms']))>30]
fig,axes=plt.subplots(len(bad),1,figsize=(11,7),layout='constrained')
for ax,r in zip(np.atleast_1d(axes),bad):
    key=r['sample_id'].split('_')[1];stim=float(r['stim_s']);resp=float(r['resp_s'])
    with pyedflib.EdfReader(str(POC/'data/DROZY/psg'/f'{key}.edf')) as reader:
        idx=reader.getSignalLabels().index('PVT');fs=reader.getSampleFrequency(idx)
        start=int((stim-2)*fs);sig=reader.readSignal(idx,start=start,n=int(4*fs))
    tt=(start+np.arange(len(sig)))/fs
    ax.plot(tt,sig,lw=1,label='PVT channel')
    ax.axhline(2000,color='gray',ls=':',label='stimulus threshold')
    ax.axvline(stim,color='red',label='CSV stimulus')
    ax.axvline(resp,color='green',label='CSV response')
    ax.axvline(float(r['stim_edf_s']),color='orange',ls='--',label='nearest detected stimulus edge')
    ax.set_title(r['sample_id']+' raw row '+r['raw_row']+'; edge difference '+str(round(float(r['stim_delta_ms']),1))+' ms')
    ax.set_ylabel('uV');ax.set_xlabel('EDF/source seconds')
np.atleast_1d(axes)[0].legend(ncol=3,fontsize=8)
fig.savefig(OUT/'media/PVT_trigger_discrepancies.png',dpi=130)
