// Node + Playwright + local Google Chrome, no HTTP server or model needed.
const {chromium}=require('playwright');
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {createHash}=require('node:crypto');
const {pathToFileURL}=require('node:url');
const root=path.join(__dirname,'../results/stage4');
const dir=path.join(root,'editor/clamp');
const load=file=>fs.readFileSync(path.join(dir,file),'utf8');
const manifest=JSON.parse(load('manifest.json'));
const scene=JSON.parse(load('scene.js').trim().slice('window.OVGS='.length,-1));
const stats=fs.readFileSync(path.join(root,'ycbv_48/pairs.csv'),'utf8').trim().split(/\r?\n/);
const columns=stats.shift().split(',');
// There are no commas or quoted fields in this scene's query names or data.
const lines=stats.map(line=>Object.fromEntries(line.split(',').map((x,i)=>[columns[i],x])));
assert.equal(scene.n,60000);assert.equal(scene.dim,16);
assert.equal(manifest.held_out,'frame_001724.png');
assert.equal(scene.views.length,7);assert.deepEqual(scene.views,manifest.views);
assert.equal(scene.views[0].name,manifest.held_out);
assert.deepEqual(scene.examples.map(e=>[e.source,e.x,e.y]),[[0,270,309],[1,316,102]]);
const methods=['direct','dual','supported'];
const pause=p=>p.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
const pixels=p=>p.evaluate(()=>{
  const s=document.querySelector('#view'),c=document.createElement('canvas');
  c.width=100;c.height=75;
  const ctx=c.getContext('2d');
  ctx.drawImage(s,0,0,c.width,c.height);
  // A checksum on a downsampled frame catches missing redraws and failed undo.
  return ctx.getImageData(0,0,c.width,c.height).data.reduce((a,x)=>Math.imul(a^x,16777619)>>>0,2166136261);
});
(async()=>{
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
  try{
    const p=await browser.newPage({viewport:{width:1360,height:1040}});
    const errors=[];
    p.on('pageerror',e=>errors.push(String(e)));
    p.on('console',e=>{if(e.type()==='error')errors.push(e.text());});
    p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url());});
    await p.goto(pathToFileURL(path.join(dir,'index.html')).href);
    await p.waitForFunction(()=>document.querySelector('#loading').hidden||document.querySelector('[role=alert]'));
    assert.equal(await p.locator('[role=alert]').count(),0,await p.locator('#loading').textContent());
    const click=async id=>{await p.locator('#'+id).click();await pause(p);};
    const count=async()=>Number((await p.locator('#count').textContent()).replace(/\D/g,''));
    await pause(p);
    assert.equal(await p.locator('#camera').inputValue(),'0');
    assert.equal(await count(),1920);
    await p.screenshot({path:path.join(dir,'preview.png'),fullPage:true});
    for(const e of scene.examples){
      await click(e.id);
      assert.equal(await p.locator('#source').getAttribute('src'),e.image);
      assert(await p.locator('#source').evaluate(img=>img.naturalWidth===504&&img.naturalHeight===378));
      const renders=new Set();
      for(const m of methods){
        await click(m);
        const r=lines.filter(row=>row.source===String(e.source)&&row.query===e.query&&row.seed==='0'&&
          row.frame===manifest.held_out&&row.method===m&&row.budget==='free');
        assert.equal(r.length,1);
        const [row]=r;
        const entry=manifest.examples.find(x=>x.id===e.id).methods[m];
        const b=Buffer.from(e.methods[m].scores,'base64');
        assert.equal(b.length,scene.n*4);
        const bits=Buffer.alloc(scene.n);
        for(let i=0;i<scene.n;i++)bits[i]=Number(b.readFloatLE(i*4)>=.5);
        assert.equal(createHash('sha256').update(bits).digest('hex'),entry.mask_sha256);
        assert.equal(bits.reduce((a,b)=>a+b,0),Number(row.selected));
        assert.equal(await count(),Number(row.selected));
        assert.equal(await p.locator('#'+m).getAttribute('aria-pressed'),'true');
        assert.equal(await p.locator('#'+m+' strong').textContent(),(100*Number(row.iou)).toFixed(2)+'%');
        assert.equal(await p.locator('#'+m+' small').textContent(),'标注外误选 '+Number(row.bg).toLocaleString('en-US')+' 像素');
        assert(await p.locator('#threshold').isHidden());
        renders.add(await pixels(p));
        console.log(e.query,m,await count(),'selected, mask digest and held-out CSV matched');
        if(m==='dual'&&e.id==='clamp')await p.screenshot({path:path.join(dir,'dual.png'),fullPage:true});
        if(m==='supported'&&e.id==='mug')await p.screenshot({path:path.join(dir,'mug.png'),fullPage:true});
      }
      assert.equal(renders.size,3);
      await click('sourceImage');
      assert.equal(await p.locator('#camera').inputValue(),String(e.source+1));
      await click('back');
    }
    await click('clamp');
    const chosen=await count();
    await click('highlight');
    const natural=await pixels(p);
    await click('paint');
    const colored=await pixels(p);
    assert.notEqual(natural,colored);
    await click('compare');assert.equal(await pixels(p),natural);
    await click('compare');assert.equal(await pixels(p),colored);
    const cameras=new Set();
    for(let i=1;i<=7;i++){
      await click('next');
      assert.equal(await p.locator('#camera').inputValue(),String(i%7));
      assert.equal(await count(),chosen);
      cameras.add(await pixels(p));
    }
    assert.equal(cameras.size,7);
    assert.equal(await pixels(p),colored);
    await click('hide');assert.notEqual(await pixels(p),colored);
    await click('undo');assert.equal(await pixels(p),colored);
    await click('undo');assert.equal(await pixels(p),natural);
    const rect=await p.locator('#view').boundingBox();
    await p.mouse.move(rect.x+112,rect.y+102);await p.mouse.down();
    await p.mouse.move(rect.x+177,rect.y+150,{steps:3});await p.mouse.up();
    await pause(p);assert.notEqual(await pixels(p),natural);
    await click('resetCamera');assert.equal(await pixels(p),natural);
    await click('clear');assert.equal(await count(),0);
    await click('sourceImage');
    const box=await p.locator('#view').boundingBox();
    await p.mouse.click(box.x+box.width*270.5/504,box.y+box.height*309.5/378);await pause(p);
    assert(await p.locator('#threshold').isVisible());
    assert((await p.locator('#stamp').textContent()).includes('(270, 309)'));
    const local=await count();assert(local>0);
    await p.locator('#threshold').evaluate(el=>{el.value='.97';el.dispatchEvent(new Event('input'));});
    assert((await count())<local);
    await click('replay');assert.equal(await count(),chosen);
    await click('back');
    console.log('Checked seven distinct camera views, rotation, local click, replay, paint, original, hide and undo.');
    for(const width of [320,390,600,768,881,980,1024,1280]){
      await p.setViewportSize({width,height:930});await pause(p);
      const overflow=await p.evaluate(()=>[...document.querySelectorAll('button,.board,.camera,.work,main,body')]
        .filter(e=>e.scrollWidth>e.clientWidth+2).map(e=>[e.id||e.className||e.tagName,e.scrollWidth-e.clientWidth]));
      assert.deepEqual(overflow,[],'overflow at '+width+' '+JSON.stringify(overflow));
      if(width===390)await p.screenshot({path:path.join(dir,'mobile.png'),fullPage:true});
    }
    assert.deepEqual(errors,[]);
    console.log('Offline requests and viewport widths 320–1280 checked. No page errors.');
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
