"""Reproduce the reference-standard residual plot and per-case rankings.

Usage: python plot_density_comparison.py values.csv --out output
Inputs are used as supplied, without correcting suspected source-data anomalies.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

MODELS = ['MEM3', 'Vovk', '0.1 g/cc', '3 g/cc', '7 g/cc']
LABELS = ['MEM 3', 'This Study', '0.1 g/cm³', '3 g/cm³', '7 g/cm³']
SHORT = ['MEM 3', 'This Study', '0.1 g/cm³', '3 g/cm³', '7 g/cm³']
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#A67700']
SURFACES = ['LDEF 11', 'LDEF 13', 'LDEF 3', 'Pegasus 2', 'Pegasus 3']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=r"C:\Users\maxiv\Documents\UWO\Papers\3)Sporadics\MEM3_impact_test\values.csv")
    parser.add_argument('--out', type=Path, default=r"C:\Users\maxiv\Documents\UWO\Papers\3)Sporadics\MEM3_impact_test")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv, encoding='utf-8-sig')
    assert len(df) == 20 and not df.duplicated(['satellite','BLE','min mass']).any()
    assert set(df['min mass']) == {'0','1 ug'}
    df['sigma_total'] = np.sqrt(df['err']**2 + (df['max']-df['min'])**2/4)
    assert (df['sigma_total'] > 0).all()
    residuals = (df[MODELS].sub(df['nominal'], axis=0)).div(df['sigma_total'], axis=0)
    assert np.isfinite(residuals.to_numpy()).all()
    rows = []
    for i, row in df.iterrows():
        best_abs = residuals.loc[i].abs().min()
        for model in MODELS:
            rows.append({'surface':row['satellite'], 'BLE':row['BLE'],
                         'minimum_mass_ug':0 if row['min mass']=='0' else 1,
                         'model':model, 'prediction':row[model], 'nominal':row['nominal'],
                         'sigma_total':row['sigma_total'], 'standardized_residual':residuals.loc[i,model],
                         'absolute_residual':abs(residuals.loc[i,model]),
                         'best_in_case':bool(np.isclose(abs(residuals.loc[i,model]),best_abs,rtol=0,atol=1e-12))})
    results = pd.DataFrame(rows)
    results.to_csv(args.out/'density_all_residuals.csv', index=False)
    best = results[results.best_in_case].copy()
    best.to_csv(args.out/'density_best_by_surface.csv', index=False)
    assert len(results) == 100 and len(best) == 20

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                         'axes.spines.top':True,'axes.spines.right':True,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig, ax = plt.subplots(figsize=(15,8.5))
    fig.subplots_adjust(left=.075,right=.985,bottom=.17,top=.75)
    # fig.text(.075,.955,'Density models compared using the reference standardized residual',
    #          fontsize=18,weight='bold',va='top')
    # fig.text(.075,.915,'All 100 predictions on one axis • lower absolute residual means closer agreement',
    #          fontsize=11,color='#444444')
    model_handles = [Line2D([],[],marker='o',ls='',color=c,label=l,markersize=7) for c,l in zip(COLORS,LABELS)]
    fig.legend(handles=model_handles,loc='upper left',bbox_to_anchor=(.069,.886),
               frameon=False,ncol=5,handletextpad=.5,columnspacing=1.8)
    encoding = [Line2D([],[],marker='o',ls='',color='#333333',label='0: no lower-mass cutoff',markersize=7),
                Line2D([],[],marker='^',ls='',color='#333333',label='1: 1 µg cutoff',markersize=8),
                Line2D([],[],marker='s',ls='',color='#333333',label='C-P: filled',markersize=7),
                Line2D([],[],marker='s',ls='',color='#333333',markerfacecolor='white',label='W&A: open',markersize=7)]
    fig.legend(handles=encoding,loc='upper left',bbox_to_anchor=(.069,.839),
               frameon=False,ncol=4,handletextpad=.6,columnspacing=2.2)
    ax.axhspan(-1,1,color='#eef1f4',zorder=0)
    ax.axhline(0,color='#333333',lw=1.1,zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dddddd',lw=.7)
    ticks=[]
    for si, surface in enumerate(SURFACES):
        if si: ax.axvline(si-.5,color='#cccccc',lw=.8)
        for bi,ble in enumerate(['C-P','W&A']):
            center=si+(-.22 if bi==0 else .22)
            ticks.append(center)
            for mi,model in enumerate(MODELS):
                for mass,marker,delta in [('0','o',-.012),('1 ug','^',.012)]:
                    index=df.index[(df['satellite']==surface)&(df['BLE']==ble)&(df['min mass']==mass)]
                    assert len(index)==1
                    y=residuals.loc[index[0],model]
                    ax.scatter(center+(mi-2)*.068+delta,y,s=55 if marker=='o' else 70,
                               marker=marker,edgecolor=COLORS[mi],linewidth=1.3,
                               facecolor=COLORS[mi] if ble=='C-P' else 'white',zorder=3)
        ax.text(si,-.105,surface,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=12,weight='bold')
    ax.set_xticks(ticks, ['C-P','W&A']*len(SURFACES),fontsize=10)
    ax.set_xlim(-.5,4.5)
    limit=max(30,5*np.ceil(np.abs(residuals.to_numpy()).max()/5))
    ax.set_ylim(-limit,limit)
    ax.set_yticks(np.arange(-limit,limit+1,5))
    ax.set_ylabel('Standardized residual')
    ax.tick_params(direction='in')
    # fig.text(.075,.045,r'$r = (\mathrm{prediction}-\mathrm{nominal})/\sigma_{\mathrm{tot}},\quad '
    #          r'\sigma_{\mathrm{tot}} = \sqrt{\mathrm{err}^{2}+(\mathrm{max}-\mathrm{min})^{2}/4}$',fontsize=12)
    # fig.text(.985,.045,'Shading: −1 ≤ r ≤ +1. Horizontal offsets separate symbols.',ha='right',fontsize=9,color='#555555')
    fig.savefig(args.out/'density_comparison.png',dpi=200)
    # fig.savefig(args.out/'density_comparison.svg')

    summary=plt.figure(figsize=(15,8.5))
    # summary.text(.06,.94,'Best density model for each surface, BLE and minimum-mass setting',fontsize=18,weight='bold')
    # summary.text(.06,.89,'Each cell gives the model with the smallest |r|, followed by its signed standardized residual.',fontsize=12)
    # summary.text(.06,.85,'0 = extrapolation below 1 µg with no lower-mass cutoff; 1 = minimum mass of 1 µg. Rankings use unrounded values.',fontsize=11)
    headers=['Surface','C-P | 0','C-P | 1 µg','W&A | 0','W&A | 1 µg']
    table_rows=[]
    for surface in SURFACES:
        cells=[surface]
        for ble,mass in [('C-P',0),('C-P',1),('W&A',0),('W&A',1)]:
            b=best[(best.surface==surface)&(best.BLE==ble)&(best.minimum_mass_ug==mass)].iloc[0]
            cells.append(f'{SHORT[MODELS.index(b.model)]}\n r = {b.standardized_residual:+.3f}')
        table_rows.append(cells)
    tx=summary.add_axes([.06,.37,.88,.40]);tx.axis('off')
    tab=tx.table(cellText=table_rows,colLabels=headers,loc='center',cellLoc='center',bbox=[0,0,1,1])
    tab.auto_set_font_size(False);tab.set_fontsize(12)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('#d6dce1');cell.set_linewidth(.7)
        if r==0:cell.set_facecolor('#243c50');cell.set_text_props(color='white',weight='bold')
        else:
            cell.set_facecolor('#f0f3f5' if r%2 else 'white')
            if c==0:cell.set_text_props(weight='bold')
    # summary.text(.06,.30,'Reading the comparison',fontsize=13,weight='bold')
    # summary.text(.06,.255,'Positive residuals indicate overprediction; negative residuals indicate underprediction. A best model can still have a large mismatch.',fontsize=11)
    # summary.text(.06,.215,'Vovk denotes MEM 3 with the Vovk density distributions. Constant densities are 0.1, 3 and 7 g/cm³ (100, 3000 and 7000 kg/m³).',fontsize=11)
    # summary.text(.06,.175,'All CSV values are preserved. In particular, LDEF 11 / W&A / 0 uses 3.299 and 2.009 for the 3 and 7 g/cm³ cases.',fontsize=11)
    # summary.text(.06,.135,'These are descriptive closest-match rankings using the supplied nominal values and uncertainties; they are not significance tests.',fontsize=11)
    # summary.text(.06,.065,'Sources: values(1).csv; residual definition and plotting convention from density_swap(2).pdf (Althea Moorhead, 12 Nov 2026).',fontsize=9,color='#555555')
    # with PdfPages(args.out/'density_comparison_report.pdf') as pdf:
    #     pdf.savefig(fig)
    #     pdf.savefig(summary)
    # summary.savefig(args.out/'density_summary.png',dpi=120)
    plt.close('all')
    print(best[['surface','BLE','minimum_mass_ug','model','standardized_residual']].to_string(index=False))
    print('All 100 predictions plotted; all 20 surface/BLE/cutoff cases ranked; no ties.')

if __name__=='__main__':
    main()
