"""Generate the test prompt matrix straight from the report rows."""
from pathlib import Path
import csv
from statistics import mean

root = Path('results/stage4')
with (root/'by_prompt.csv').open() as f:
    prompts = [r for r in csv.DictReader(f) if r['split']=='test']
groups = [('52','mustard bottle','芥末瓶'),('52','tuna fish can','金枪鱼罐头'),('52','pitcher base','水壶'),
          ('53','tomato soup can','番茄汤罐'),('53','potted meat can','午餐肉罐头'),('53','bowl','碗')]
dark = '#19353a'
parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 945 422" width="945" height="422">',
         '<rect width="945" height="422" fill="#f6f9f8" rx="14"/>',
         '<g font-family="PingFang SC,Microsoft YaHei,sans-serif" font-size="18" fill="#19353a">']


def txt(x,y,s,color=dark,anchor='start',weight=500,size=18):
    parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>')


txt(24,37,'每次单击的编辑投影 IoU 变化',weight=700,size=22)
txt(915,36,'完整方法 − 第三阶段模型　/　百分点','#516969','end',500,16)
txt(24,81,'场景与目标',size=16)
for i in range(6):
    txt(231+99*i,81,'相机 '+str(i),anchor='middle',size=16)
txt(850,81,'六次均值',anchor='middle',size=16)
for i,(scene,q,label) in enumerate(groups):
    rows = sorted([r for r in prompts if r['scene']=='ycbv_'+scene and r['query']==q],key=lambda r:r['source'])
    assert len(rows)==6
    y = 95+46*i+(11 if i>=3 else 0)
    txt(24,y+27,scene,'#637c7a',weight=600,size=16)
    txt(62,y+27,label)
    gains = [100*float(r['gain']) for r in rows]
    for j,v in enumerate(gains):
        strength = min(1,v/9)**.65 if v>0 else 0
        col = '#ffdecc' if v<0 else '#e1e7e8' if v==0 else '#%02x%02x%02x'%tuple(round(a+(b-a)*strength) for a,b in zip((230,245,240),(0,103,97)))
        parts.append(f'<rect x="{184+99*j}" y="{y}" width="94" height="41" fill="{col}" rx="5"/>')
        txt(231+99*j,y+27,f'{v:+.2f}' if v else '0.00','#fff' if strength>.59 else dark,'middle',600,17)
    txt(850,y+27,f'{mean(gains):+.2f}',anchor='middle',weight=700)
txt(24,406,'每格平均 5 张留出图和 3 个实例训练种子。绿色越深，提升越大。橙色表示退步，灰色表示持平。','#496265',size=15)
parts.extend(['</g>','</svg>'])
(root/'prompt-gains.svg').write_text('\n'.join(parts)+'\n')
