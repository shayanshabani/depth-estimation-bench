"""Generate the report tables and line plots from the checked CSV files."""
from collections import defaultdict
import csv
from statistics import mean
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'runs' / 'colab'
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)


def read(name):
    with (DATA / name).open(newline='') as f:
        return list(csv.DictReader(f))


def save(name, rows):
    (OUT / (name + '.tex')).write_text('\n'.join(rows) + '\n')


def line(*cells):
    return ' & '.join(cells) + r' \\'


def label(name):
    model, split, *flags = name.split('_')[0].split('-')
    display = {'unet': 'U-Net', 'glpdepth': 'GLP', 'fastdepth': 'Fast',
               'densedepth': 'Dense', 'diffusion': 'Clean' if 'x0' in flags else 'Noise'}
    extra = ' rand.' if 'scratch' in flags else ' gate' if 'gated' in flags else ''
    if '_ddim' in name:
        extra = ' ' + name.split('_ddim')[1]
    return display[model] + extra + (' / L' if split == 'labeled' else ' / 50K')


summary = {r['run']: r for r in read('summary.csv')}
scores = {(r['run'], r['seed']): float(r['abs_rel']) for r in read('evaluations.csv')}
names = sorted(summary, key=lambda n: (n.split('_')[0], int(n.split('_ddim')[-1]) if '_' in n else 0))


def value(name, metric, digits=3):
    r = summary[name]
    return f"{float(r[metric+'_mean']):.{digits}f}" + r'$\pm$' + f"{float(r[metric+'_std']):.{digits}f}"


for table, metrics in [('errors', ['abs_rel', 'mae', 'rmse', 'log10']),
                       ('accuracy', ['delta1', 'delta2', 'delta3'])]:
    save(table, [line(label(n), *(value(n, m, 4 if m in ('abs_rel', 'log10') else 3)
                                 for m in metrics)) for n in names])
save('seeds', [line(label(n), *(f'{scores[n,s]:.5f}' for s in ('42','43','44')),
                    value(n, 'abs_rel', 5)) for n in names])
pairs = read('main/analysis/paired_abs_rel_all_42.csv')
save('paired', [line(label(r['a']), label(r['b']), f"{float(r['a_minus_b']):+.5f}",
                     f"[{float(r['ci_low']):+.5f}, {float(r['ci_high']):+.5f}]",
                     f"{float(r['p_holm_whole_table']):.4f}") for r in pairs])
models = ['unet','densedepth','fastdepth','glpdepth','diffusion','diffusion-x0']
titles = ['Small U-Net','DenseDepth','FastDepth','GLPDepth','Diffusion, noise','Diffusion, clean']
rows = []
for m, title in zip(models, titles):
    key = m.split('-')[0] + '-{}' + ('-x0' if m.endswith('x0') else '') + ('_ddim10' if m.startswith('diffusion') else '')
    a,b = key.format('labeled'),key.format('50k')
    rows.append(line(title, value(a,'abs_rel',4), value(b,'abs_rel',4),
                     f"{float(summary[b]['rmse_mean']):.3f}", f"{100*float(summary[b]['delta1_mean']):.2f}"))
save('benchmark',rows)
timing = read('main/l4_benchmark/l4_timing_architecture.csv')
save('speed',[line(title, f"{int(r['params'])/1e6:.3f}",
                   f"{float(r['images_per_second_mean']):.1f}" + r'$\pm$' + f"{float(r['images_per_second_std']):.1f}",
                   f"{float(r['batch_latency_ms_mean']):.2f}", f"{float(r['peak_memory_mib']):.1f}")
              for r,title in zip([timing[i] for i in (0,1,2,3,5,9)],titles)])


def plot(name, steps, series, low, high, tick, title, xlabel, errors=None):
    # Native LaTeX picture coordinates in points. Step counts are categorical.
    # The optional errors are one standard deviation for each value.
    out = [r'\setlength{\unitlength}{1pt}\begin{picture}(215,137)(0,-12)\scriptsize']
    def put(x,y,s):
        out.append(fr'\put({x:.2f},{y:.2f})'+'{'+s+'}')
    def pos(v):
        return 18 + 86*(v-low)/(high-low)
    put(118,119,r'\makebox(0,0){\bfseries '+title+'}')
    for i in range(round((high-low)/tick)+1):
        v = low+i*tick
        put(29,pos(v),r'\color{black!20}\line(1,0){177}')
        put(25,pos(v),r'\makebox(0,0)[r]{'+f'{v:.3f}'.rstrip('0').rstrip('.')+'}')
    xs = [34+i*167/(len(steps)-1) for i in range(len(steps))]
    for x,s in zip(xs,steps):
        put(x,8,r'\makebox(0,0){'+str(s)+'}')
    put(118,-5,r'\makebox(0,0){'+xlabel+'}')
    for k,(color,values) in enumerate(series):
        if errors:
            out.append(r'\color{'+color+r'}\linethickness{.5pt}')
            for x,v,e in zip(xs,values,errors[k]):
                bottom,top = pos(max(low,v-e)),pos(min(high,v+e))
                put(x,bottom,fr'\line(0,1){{{top-bottom:.2f}}}')
                put(x-2.5,bottom,r'\line(1,0){5}')
                put(x-2.5,top,r'\line(1,0){5}')
        out.append(r'\color{'+color+r'}\linethickness{1.1pt}')
        for i,(x,v) in enumerate(zip(xs,values)):
            y=pos(v)
            if i:
                out.append(fr'\qbezier({u:.2f},{w:.2f})({(u+x)/2:.2f},{(w+y)/2:.2f})({x:.2f},{y:.2f})')
            if color == 'rust':
                put(x-2,y-2,r'\rule{4pt}{4pt}')
            else:
                put(x,y,r'\circle*{4}')
            u,w=x,y
    save(name,out+[r'\end{picture}'])


for key, target, bounds in [('noise','',(.4,.8,.1)), ('clean','-x0',(.15,.3,.03))]:
    steps = [5,10,20,50]
    curves = [(color,[float(summary[f'diffusion-{split}{target}_ddim{s}']['abs_rel_mean']) for s in steps])
              for split,color in [('labeled','rust'),('50k','ocean')]]
    spread = [[float(summary[f'diffusion-{split}{target}_ddim{s}']['abs_rel_std']) for s in steps]
              for split in ('labeled','50k')]
    plot(key,steps,curves,*bounds,key.capitalize()+' target, test AbsRel','DDIM steps',spread)
for key, source, metric, bounds in [
    ('short','short/test/test_summary.csv','abs_rel_mean',(.172,.192,.004)),
    ('fps','short/benchmark/l4_timing_summary.csv','images_per_second_mean',(0,350,50))]:
    plot(key,range(1,6),[('ocean',[float(r[metric]) for r in read(source)])],*bounds,
         'Test AbsRel' if key=='short' else 'Images per second','DDIM steps',
         [[float(r[metric.replace('_mean','_std')]) for r in read(source)]])

for m, title, bounds in zip(models[:4], titles, [(.8,1.6,.2),(.5,1,.1),(.5,3.5,.5),(.5,.9,.1)]):
    curves = []
    for split, color in [('labeled','rust'),('50k','ocean')]:
        folder = DATA.parent
        if m == 'densedepth' and split == '50k':
            folder = folder / 'followup'
        histories = [read(folder / f'{m}-{split}-seed{s}/history.csv') for s in (42,43,44)]
        curves.append((color, [mean(float(r['val_mae']) for r in epoch) for epoch in zip(*histories)]))
    plot('curve-'+m, range(1,16), curves, *bounds, title+', validation MAE (m)','Epoch')

validation = read('short/validation/validation_per_seed.csv')
choice = []
for steps in range(1,6):
    values = [float(r['abs_rel']) for r in sorted(validation, key=lambda r:r['training_seed'])
              if int(r['ddim_steps']) == steps]
    choice.append(line(str(steps), *(f'{v:.5f}' for v in values+[mean(values)])))
save('choice', choice)

# Pooled AbsRel for the six most common room types, averaged over three seeds.
sources = {'unet': ('{}-50k-seed{}', ''), 'densedepth': ('followup/{}-50k-seed{}', ''),
           'fastdepth': ('{}-50k-seed{}', ''), 'glpdepth': ('{}-50k-seed{}', ''),
           'diffusion': ('{}-50k-seed{}', '_ddim10'), 'diffusion-x0': ('colab/main/runs/diffusion-50k-seed{1}-x0', '_ddim10')}
room_scores = {}
for m, (folder, suffix) in sources.items():
    for seed in (42,43,44):
        totals, images = defaultdict(lambda: [0,0]), defaultdict(int)
        for r in read(DATA.parent / folder.format(m,seed) / f'test_per_image{suffix}.csv'):
            room, pixels = r['scene'].rsplit('_',1)[0], int(r['valid_pixels'])
            totals[room][0] += pixels*float(r['abs_rel'])
            totals[room][1] += pixels
            images[room] += 1
        for room,(error,pixels) in totals.items():
            room_scores.setdefault((m,room),[]).append(error/pixels)
common = sorted(images,key=lambda room:-images[room])[:6]
save('rooms',[line(room.replace('_',' ').capitalize(), str(images[room]),
                   *(f'{mean(room_scores[m,room]):.3f}' for m in models)) for room in common])
