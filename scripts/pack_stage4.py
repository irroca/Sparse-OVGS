"""Make a small offline presentation copy, with no server config or weights."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

ROOT = Path('results/stage4')
with ZipFile(ROOT/'sparse-ovgs-demo.zip','w',compression=ZIP_DEFLATED) as z:
    z.write('docs/final-report.pdf','report.pdf')
    for name in ['summary.csv','by_prompt.csv','stability.csv','timing.json']:
        z.write(ROOT/name,'results/'+name)
    for name in ['dataset_info.md','index.html','scene.js','frame_000001.png','frame_002051.png','manifest.json']:
        z.write(ROOT/'editor/clamp'/name,'comparison/'+name)
    for name in ['index.html','scene.js']:
        z.write(Path('results/stage3/editor/toys6')/name,'toys6/'+name)
    z.writestr('README.txt','''稀疏视角下的三维实例选择与交互编辑

请先完整解压，用支持 WebGL 2 的浏览器打开以下两个页面。两者均不需要网络。
1. comparison/index.html 演示夹具和杯子。切换三种方法，比较墙面误选，再改色并换相机。精细单击结果为预计算重放。
2. toys6/index.html 从六张 JPG 建立的三维场景。支持预置英文短语、本地点选、改色、隐藏和撤销。自由文本和实时 SAM 另需完整工程的服务器入口。

report.pdf 为独立阅读版。正文中的项目文件索引对应完整工程，离线包只包含展示所需的文件和 results 下的汇总数字。
YCB-Video 数据来源与许可见 comparison/dataset_info.md。玩偶场景使用 LERF-OVS 的 figurines 六张输入图拟合。
''')
with ZipFile(ROOT/'sparse-ovgs-demo.zip') as z:
    assert z.testzip() is None
    print('Verified',len(z.namelist()),'files')
