#!/usr/bin/env python3
"""Build a local, printable research report from trusted Markdown.

From sparse-ovgs/:
    python3 -m pip install --target .cache/report/packages markdown-it-py==3.0.0 \
        mdit-py-plugins==0.4.2 latex2mathml==3.78.0 mdurl==0.1.2
    python3 scripts/build_report.py [docs/final-report.md] [docs/final-report.html]

MathML, CSS and navigation are included in the HTML. Images and referenced
project files remain relative links, so keep the project directory together.
"""
import argparse
from html import escape
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote, unquote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.cache/report/packages'))
try:
    from latex2mathml.converter import convert
    from markdown_it import MarkdownIt
    from mdit_py_plugins.dollarmath import dollarmath_plugin
except ImportError:
    raise SystemExit(__doc__)


# Markdown tables split cells before processing TeX delimiters. Protect both
# absolute values |x| and LaTeX norms \|x\| through that step.
PIPE = '\ue03f'


def mathml(tex, options):
    tex = tex.replace(PIPE, '|')
    display = 'block' if options['display_mode'] else 'inline'
    try:
        return convert(tex, display=display)
    except Exception as exc:
        raise ValueError(f'Cannot render formula {tex!r}') from exc


def math_boundary(state, line, end, silent):
    """Allow a line of $$ to interrupt prose even without a blank line."""
    return silent and state.src[state.bMarks[line]:state.eMarks[line]].strip() == '$$'


def rebase(url, source, target):
    parts = urlsplit(url)
    if parts.scheme or parts.netloc or not parts.path or parts.path.startswith('/'):
        return url
    path = source.parent / unquote(parts.path)
    relative = quote(Path(os.path.relpath(path, target.parent)).as_posix(), safe='/@:+')
    return urlunsplit(('', '', relative, parts.query, parts.fragment))


def render(source, target):
    text = source.read_text(encoding='utf-8')
    if PIPE in text:
        raise ValueError('Reserved character in Markdown source')
    text = re.sub(r'(?<![\\$])\$(?!\$)[^$\n]+?(?<!\\)\$',
                  lambda m: m[0].replace('|', PIPE), text)
    md = MarkdownIt('commonmark', {'html': False}).enable(['table', 'strikethrough'])
    md.use(dollarmath_plugin, allow_labels=False, renderer=mathml)
    md.block.ruler.before('math_block', 'math_boundary', math_boundary, {'alt': ['paragraph']})
    md.renderer.rules['table_open'] = lambda *_: (
        '<div class="sheet" tabindex="0" role="region" aria-label="数据表格"><table>\n')
    md.renderer.rules['table_close'] = lambda *_: '</table></div>\n'
    tokens = md.parse(text)
    title, toc, used = '', [], set()
    for i, token in enumerate(tokens):
        if token.type == 'heading_open':
            label = ''.join(t.content for t in tokens[i+1].children).strip()
            slug = re.sub(r'[^\w\s-]', '', label.lower()).strip()
            base = re.sub(r'\s+', '-', slug) or 'section'
            name, n = base, 0
            while name in used:
                n += 1
                name = f'{base}-{n}'
            used.add(name)
            token.attrSet('id', name)
            if token.tag == 'h1' and not title:
                title = label
            elif token.tag == 'h2':
                number = re.match(r'^(\d+)(?:[、.．）)]|\s+)\s*', label)
                short = label[number.end():] if number else label
                toc.append((name, number[1] if number else '', short))
        if token.type != 'inline':
            continue
        for t in token.children:
            if t.type in ('link_open', 'image'):
                key = 'src' if t.type == 'image' else 'href'
                t.attrSet(key, rebase(t.attrGet(key), source, target))
        if len(token.children) == 1 and token.children[0].type == 'image' and tokens[i-1].type == 'paragraph_open':
            tokens[i-1].tag = tokens[i+1].tag = 'figure'
            caption = token.children[0].content
            if caption:
                tokens[i+1].type = 'html_block'
                tokens[i+1].content = f'<figcaption>{escape(caption)}</figcaption></figure>\n'
    if not title:
        raise ValueError('A level-one report heading is required')
    body = md.renderer.render(tokens, md.options, {}).replace(PIPE, '|')
    numbered = any(number for _, number, _ in toc)
    links = []
    for index, (name, number, label) in enumerate(toc, 1):
        prefix = (number.zfill(2) if number else '·') if numbered else f'{index:02}'
        links.append(f'<a href="#{name}"><span>{prefix}</span>{escape(label)}</a>')
    navigation = '\n'.join(links)
    link = escape(quote(Path(os.path.relpath(source, target.parent)).as_posix()))
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Sparse OVGS</title>
<style>{CSS}</style>
</head>
<body id="top">
<header><div class="bar">
  <a href="#top" class="brand" aria-label="回到报告开头">
    <svg width="36" height="30" viewBox="0 0 36 30" fill="none" aria-hidden="true">
      <g stroke="currentColor" stroke-width="1.5" transform="rotate(-33 18 15)">
        <ellipse cx="18" cy="9" rx="14" ry="5"/>
        <ellipse cx="18" cy="15" rx="14" ry="5"/>
        <ellipse cx="18" cy="21" rx="14" ry="5" fill="currentColor" fill-opacity=".12"/>
      </g>
    </svg>Sparse OVGS
  </a>
  <div class="tools"><a href="{link}">Markdown 原文</a><button type="button" onclick="window.print()">打印 / PDF</button></div>
</div><div class="progress"></div></header>
<div class="layout">
  <aside><nav aria-label="目录"><div class="eyebrow">报告目录</div>{navigation}</nav></aside>
  <main>
    <details class="compact"><summary>报告目录</summary><nav aria-label="章节导航">{navigation}</nav></details>
    <div class="kicker">三维视觉与多模态学习 <span></span> 实验报告</div>
    <article>{body}</article>
    <footer><a href="#top">返回开头 ↑</a><a href="{link}">查看 Markdown 原文</a></footer>
  </main>
</div>
<script>{JS}</script>
</body></html>
"""


CSS = """
:root{--paper:#fff;--ink:#182c32;--text:#30424a;--accent:#006d65;--line:#d8e2e1;--soft:#f3f8f7;
      font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
      color:var(--text);background:var(--paper);scroll-padding-top:92px}
*{box-sizing:border-box}
body{margin:0}
a{color:var(--accent);text-decoration:underline;text-decoration-color:#98bfbb;text-underline-offset:4px}
a:hover{text-decoration-color:currentColor}
a:focus-visible,summary:focus-visible,button:focus-visible,[tabindex]:focus-visible{outline:2px solid #0d8575;outline-offset:3px}
header{position:sticky;top:0;background:var(--paper);border-bottom:1px solid var(--line);z-index:2}
.bar,.layout{margin:auto;width:min(1180px,91vw)}
.bar,.brand,.tools,footer,.kicker{display:flex;align-items:center}
.bar,footer{justify-content:space-between}
.bar{height:65px}
.brand{font-size:18px;letter-spacing:-.03em;font-weight:700;gap:10px;color:var(--ink);text-decoration:none}
.brand svg{color:var(--accent)}
.tools{font-size:13px;gap:22px}
.tools a{text-decoration:none}
button{appearance:none;font:inherit;font-weight:600;color:var(--accent);background:var(--paper);
       border-radius:5px;border:1px solid #aacac5;padding:7px 13px;cursor:pointer}
button:hover{background:var(--soft)}
.progress{position:absolute;height:2px;width:100%;background:var(--accent);transform-origin:left;transform:scaleX(0)}
.layout{display:grid;grid-template-columns:228px minmax(0,1fr);gap:clamp(34px,5.1vw,80px);padding:58px 0 72px}
aside nav{position:sticky;top:100px;max-height:calc(100vh - 125px);overflow:auto;scrollbar-width:thin}
.eyebrow,.kicker{font-size:13px;font-weight:600;color:var(--accent);letter-spacing:.075em}
.kicker{gap:12px}
.kicker span{height:1px;background:#75ada6;width:34px}
.eyebrow{padding-bottom:16px}
nav a{display:grid;grid-template-columns:22px minmax(0,1fr);gap:5px;font-size:14px;padding:8px 12px;
      color:#57676f;line-height:1.55;text-decoration:none;border-left:2px solid #e4ebea;overflow-wrap:anywhere}
nav span{font-size:12px;line-height:1.85;color:#728387;font-variant-numeric:tabular-nums}
nav a[aria-current],nav a:hover{color:var(--accent);background:var(--soft);border-color:var(--accent)}
nav a[aria-current]{font-weight:600}
nav a[aria-current] span{color:inherit}
.compact{display:none}
main{min-width:0;max-width:880px}
article{font-size:16px;line-height:1.94;text-wrap:pretty;overflow-wrap:anywhere}
h1,h2,h3,h4,strong{color:var(--ink)}
h1,h2,h3,h4{line-height:1.45;text-wrap:balance;break-after:avoid}
h1{font-size:clamp(30px,3.05vw,42px);letter-spacing:-.025em;line-height:1.36;margin:16px 0 22px}
h2{font-size:26px;font-weight:650;margin:58px 0 20px;padding-top:28px;border-top:1px solid var(--line)}
h3{font-size:20px;margin:32px 0 14px}
h4{font-size:17px;margin:24px 0 12px}
p{margin:14px 0}
ul,ol{padding-left:1.55em}
li::marker{color:var(--accent);font-weight:600}
li+li{margin-top:8px}
hr{border:0;border-top:1px solid var(--line);margin:36px 0}
blockquote{margin:24px 0;border-left:3px solid var(--accent);background:var(--soft);padding:4px 22px}
code,pre{font-family:"SFMono-Regular",Consolas,"Liberation Mono",monospace}
:not(pre)>code{font-size:.89em;padding:2px 5px;background:#eff4f4;color:#20515b;border-radius:3px}
pre,.sheet,.math{overflow-x:auto;scrollbar-width:thin;max-width:100%}
pre{white-space:pre;padding:18px 22px;font-size:13.5px;line-height:1.7;color:#e4f8f6;background:#193637;border-radius:6px}
.sheet{margin:24px 0;border-top:2px solid #509388;border-bottom:1px solid #9fb7b4}
table{width:100%;font-size:14px;line-height:1.6;border-spacing:0;text-align:left;
      font-variant-numeric:tabular-nums;overflow-wrap:normal}
td,th{padding:11px 13px;vertical-align:top;min-width:5.5em}
td:first-child,th:first-child{min-width:9em}
th{background:#edf5f3;color:#1b5750;vertical-align:bottom;font-weight:600}
td{border-top:1px solid #e4ebea}
tbody tr:nth-child(even){background:#f8faf9}
tbody tr:hover{background:#edf6f3}
td strong{color:var(--accent)}
figure{margin:28px 0;text-align:center}
img{max-width:100%;height:auto;vertical-align:middle}
figure img{border-radius:4px}
figcaption{margin:8px 0;font-size:13px;color:#62747b;line-height:1.6}
.math{color:var(--ink)}
.math.block{margin:24px 0;padding:18px 16px;background:#f7f9f9;border-left:2px solid #98bfbb;font-size:1.08em}
.math.inline{display:inline-block;vertical-align:middle;padding:3px 1px}
math{white-space:nowrap;font-family:"STIX Two Math","Cambria Math","STIXGeneral",math}
.math.block math{display:block math;width:max-content;margin:auto}
footer{font-size:14px;margin-top:42px;padding-top:24px;border-top:1px solid var(--line)}
@media(max-width:960px){
  .layout{display:block;padding:28px 0 50px}
  main{margin:auto}
  aside{display:none}
  .compact{display:block;margin-bottom:30px;border-block:1px solid var(--line)}
  summary{padding:11px 0;font-size:14px;cursor:pointer;color:var(--accent);font-weight:600}
  .compact nav{padding-bottom:12px}
}
@media(max-width:560px){
  .bar{height:56px}
  .brand{font-size:16px;gap:5px}
  .brand svg{width:28px}
  .tools{gap:10px;font-size:12px}
  button{padding:6px 8px}
  .layout,.bar{width:90vw}
  h1{font-size:28px}
  h2{font-size:22px;margin-top:38px;padding-top:20px}
  h3{font-size:18px}
  article{font-size:15.5px;line-height:1.85}
  td,th{padding:9px 10px}
  pre,.math.block{padding:14px 12px}
  blockquote{padding-inline:15px}
}
@page{
  size:A4;margin:16mm 16mm 18mm;
  @bottom-left{content:"Sparse OVGS";font:9pt sans-serif;color:#52676d}
  @bottom-right{content:counter(page) " / " counter(pages);font:9pt sans-serif;color:#52676d}
}
@media print{
  header,aside,.compact,footer{display:none}
  .layout,main{display:block;width:100%;max-width:none;margin:0;padding:0}
  body{print-color-adjust:exact;-webkit-print-color-adjust:exact}
  article{font-size:10pt;line-height:1.53}
  .sheet,pre,li,p:has(>strong:first-child){break-inside:avoid}
  p:has(+.math.block),p:has(+.sheet){break-after:avoid}
  article:has([id="12-项目验收与结论边界"]) :is(h2:not(:first-of-type),[id="逐物体的绝对精度"],[id="香蕉-高分匹配也会补错区域"],[id="实际耗时与显存"],[id="固定每一条提示实际选中的高斯数"]){break-before:page}
  article:has([id="12-项目验收与结论边界"]) h2:is([id^="4-"],[id^="5-"],[id^="6-"],[id^="12-"]){break-before:auto}
  h1{font-size:23pt}h2{font-size:16pt;margin:18pt 0 8pt;padding-top:12pt}h3{font-size:13pt;margin:13pt 0 6pt}
  p,ul,ol{margin:5pt 0;orphans:2;widows:2}
  .sheet,pre,.math{overflow:visible}
  pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:8pt;color:var(--ink);background:#eff4f4}
  .sheet,.math.block,figure{margin:7pt 0}
  table{font-size:8.3pt;table-layout:auto;overflow-wrap:anywhere}
  td,th,td:first-child,th:first-child{min-width:0;padding:3.75pt}
  thead{display:table-header-group}
  tr,figure,blockquote,.math.block{break-inside:avoid}
  .math.block{font-size:9.5pt;padding:7pt}
  .math.block math{zoom:var(--fit,1)}
  figure img{max-height:195mm}
  figcaption{font-size:8.5pt}
}
"""

JS = """
const sections=[...document.querySelectorAll('article h2')];
const links=[...document.querySelectorAll('aside nav a')];
const progress=document.querySelector('.progress');
let active=-1;
function update(){
  const bottom=document.documentElement.scrollHeight-innerHeight;
  progress.style.transform='scaleX('+Math.min(1,scrollY/Math.max(bottom,1))+')';
  let index=sections.findLastIndex(h=>h.getBoundingClientRect().top<=118);
  if(scrollY>=bottom-1) index=sections.length-1;
  if(index===active) return;
  links[active]?.removeAttribute('aria-current');
  active=index;
  const current=links[active];
  if(!current) return;
  current.setAttribute('aria-current','location');
  const nav=current.parentElement, y=current.offsetTop;
  if(y<nav.scrollTop||y+current.offsetHeight>nav.scrollTop+nav.clientHeight)
    nav.scrollTop=y-nav.clientHeight/3;
}
document.querySelectorAll('.compact a').forEach(a=>a.addEventListener('click',()=>{
  document.querySelector('.compact').open=false;
}));
window.addEventListener('scroll',update,{passive:true});
window.addEventListener('resize',update);
window.addEventListener('load',update);
window.addEventListener('beforeprint',()=>{
  for(const formula of document.querySelectorAll('.math.block math')){
    formula.style.removeProperty('--fit');
    const available=formula.parentElement.clientWidth-30;
    formula.style.setProperty('--fit',Math.min(1,available/formula.scrollWidth));
  }
});
update();
"""


def main():
    parser = argparse.ArgumentParser(description='Render an offline Chinese experiment report.')
    parser.add_argument('source', nargs='?', type=Path, default=ROOT / 'docs/final-report.md')
    parser.add_argument('target', nargs='?', type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    target = (args.target or source.with_suffix('.html')).resolve()
    if target == source or target.suffix.lower() != '.html':
        parser.error('Output must be a separate HTML file.')
    html = render(source, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding='utf-8')
    print(f'Wrote {target} ({html.count("<table>")} tables, {html.count("<math ")} formulas)')


if __name__ == '__main__':
    main()
