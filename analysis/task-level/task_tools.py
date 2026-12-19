"""Shared test input and plotting for the three task notebooks."""
from pathlib import Path
import csv
import json
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / 'outputs'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / 'src'))
from metrics.evaluator import EarlyStoppingEvaluator, parse_prediction

MODELS = {'Qwen3-4B':'Qwen3-4B', 'qwen2.5-7b':'Qwen2.5-7B', 'phi-4-mini':'Phi-4-mini',
          'baseline/text2event':'Text2Event', 'baseline/oneie-mbert':'OneIE-mBERT'}
DATASETS = ('BKEE','GENEVA','PHEE','VHE')
TASKS = ('TI','TC','AI','AC')
COLORS = ['#225B96','#008479','#8760AC','#C15A25','#42505F']

def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]

def batches():
    for d in DATASETS:
        ref = read(ROOT/'data/curated-v4/datasets'/d/'test.jsonl')
        for model in MODELS:
            folder = ROOT/'result'/model/'on-test-set/test_predictions'
            manifest = folder/'test_scores.json'
            info = json.loads(manifest.read_bytes())['datasets'].get(d,{}) if manifest.exists() else {}
            path = folder/info.get('prediction_file','')
            if not path.is_file() or path.stem.endswith('-fix'):
                print(f'{d} · {MODELS[model]} — thiếu prediction test')
                continue
            epoch = int(info['best_epoch'])
            if path != folder/d/f'{d}-epoch-{epoch}-baseline.jsonl':
                raise ValueError(path)
            rows = read(path)
            if not rows or len(rows)!=len(ref) or len(rows)!=info.get('num_examples',len(rows)):
                raise ValueError(f'Sai số mẫu: {path}')
            for i,(r,g) in enumerate(zip(rows,ref)):
                if (r['index']!=i or r.get('id',g['id'])!=g['id'] or r['text']!=g['text']
                        or r['gold']['events']!=g['events']):
                    raise ValueError(f'{path} · mẫu {i} khác curated-v4')
            yield dict(model=model,dataset=d,epoch=epoch,samples=len(rows),
                       prediction_file=path.relative_to(ROOT).as_posix()),rows

def save(name,rows):
    if not rows:
        raise ValueError('Không có file test hợp lệ')
    with (OUT/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def plot(name,title,subtitle,tasks,rows,segments=None,show_counts=False):
    """One panel per dataset. For stacked plots the rows contain percentages."""
    index={(r['dataset'],r['model'],r['task']):r for r in rows}
    fig,axes=plt.subplots(2,2,figsize=(17,10))
    fig.subplots_adjust(left=.055,right=.98,top=.82,bottom=.10,hspace=.39,wspace=.12)
    ink='#19324A'
    fig.text(.035,.94,title,fontsize=21,weight='bold',color=ink)
    fig.text(.035,.902,subtitle,color='#445871',fontsize=12)
    legend=segments or list(zip(MODELS.values(),COLORS))
    fig.legend(handles=[Patch(color=c,label=l) for l,c in legend],loc='upper left',
               bbox_to_anchor=(.028,.897),ncol=len(legend),frameon=False,fontsize=11)
    for ax,d in zip(axes.flat,DATASETS):
        ax.set_title(d,loc='left',weight='bold',color=ink)
        ax.set(xlim=(-.6,1.6),ylim=(0,110),yticks=range(0,101,20))
        ax.set_ylabel('%',rotation=0)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#DEE6EC')
        ax.set_axisbelow(True)
        ax.tick_params(length=0,labelcolor=ink)
        ticks,labels=[],[]
        for j,task in enumerate(tasks):
            for i,m in enumerate(MODELS):
                x=j+(i-2)*.18
                ticks.append(x)
                labels.append(['Q3','Q2.5','Phi','T2E','OneIE'][i])
                r=index.get((d,m,task))
                if r is None:
                    continue
                if not segments:
                    v=r['f1_pct']
                    if show_counts:
                        ax.text(x,105,f"n={r['eligible']}",ha='center',va='center',fontsize=9,color=ink)
                    if v is None or (show_counts and not r['eligible']):
                        continue
                    ax.bar(x,v,width=.154,color=COLORS[i])
                    inside=show_counts and v>92
                    ax.text(x,v-6 if inside else v+2,f'{v:.1f}',ha='center',fontsize=10,
                            color='white' if inside else ink)
                else:
                    if show_counts:
                        n=r['eligible']
                        ax.text(x,105,f'n={n}',ha='center',va='center',fontsize=9,
                                weight='bold',color=ink)
                    bottom=0
                    for key,(_,color) in zip(('correct_pct','wrong_pct','zero_pct'),segments):
                        v=r[key]
                        if v is None:
                            break
                        ax.bar(x,v,width=.154,bottom=bottom,color=color)
                        if v>=9:
                            ax.text(x,bottom+v/2,f'{v:.1f}',color='white',ha='center',va='center',fontsize=9)
                        bottom+=v
            ax.text(j,-16,task,ha='center',weight='bold',color=ink,fontsize=11)
        ax.set_xticks(ticks,labels,fontsize=9)
    fig.text(.035,.015,'Q3 = Qwen3-4B     Q2.5 = Qwen2.5-7B     Phi = Phi-4-mini     T2E = Text2Event     OneIE = OneIE-mBERT     •     Ô trống khi thiếu dữ liệu hoặc mẫu số bằng 0.',fontsize=10,color=ink)
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=170)
    plt.show()
    plt.close(fig)

