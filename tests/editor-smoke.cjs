// Run with Playwright available to Node and a local Google Chrome installation.
// node tests/editor-smoke.cjs [path/to/real/instance-editor.html]
const {chromium}=require('playwright');
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const dir=path.join(__dirname,'../.cache/editor-smoke');
fs.mkdirSync(dir,{recursive:true});
const file=path.join(dir,'instance-editor.html');
fs.copyFileSync(path.join(__dirname,'../docs/instance-editor.html'),file);
// Two overlapping Gaussians have distinct features. One has 2D covariance
// [[100.3,50],[50,100.3]], the other one lies directly behind the first.
const b64=values=>Buffer.from(Float32Array.from(values).buffer).toString('base64');
const scene={
  name:'synthetic',width:504,height:372,n:3,dim:2,
  xyz:b64([0,0,2,0,0,3,.45,0,2]),
  cov:b64([.0025,.00125,0,.0025,0,.0025,.01,0,0,.01,0,.01,.003,0,0,.003,0,.003]),
  rgba:b64([1,0,0,.99,0,0,1,.99,0,1,0,.98]),
  features:b64([1,0,0,1,.85,Math.sqrt(1-.85*.85)]),
  views:[0,-.25].map((t,i)=>({name:'frame_0000'+(i+1)+'.png',
    K:[400,0,252,0,400,186,0,0,1],w2c:[1,0,0,t,0,1,0,0,0,0,1,0,0,0,0,1]})),
  queries:[{text:'red cube',scores:b64([.91,.05,.45])},{text:'blue cube',scores:b64([.1,.98,.1])}]
};
fs.writeFileSync(path.join(dir,'mock.js'),'window.OVGS='+JSON.stringify(scene)+';');
const pause=p=>p.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
const pixel=(p,x=252,y=186)=>p.evaluate(([x,y])=>{
  const src=document.querySelector('#view'),tmp=document.createElement('canvas');
  tmp.width=tmp.height=1;
  const ctx=tmp.getContext('2d');
  ctx.drawImage(src,Math.floor(x*src.width/504),Math.floor(y*src.height/372),1,1,0,0,1,1);
  return [...ctx.getImageData(0,0,1,1).data];
},[x,y]);
async function ready(p,url){
  await p.goto(url);
  await p.waitForFunction(()=>document.querySelector('#loading').hidden||document.querySelector('[role=alert]'),null,{timeout:25000});
  assert.equal(await p.locator('[role=alert]').count(),0,await p.locator('#loading').textContent());
  await pause(p);
}
async function layout(p){
  for(const width of [320,390,768,1024,1280]){
    await p.setViewportSize({width,height:900});
    await pause(p);
    assert(await p.evaluate(()=>document.body.scrollWidth<=innerWidth),'overflow at '+width);
  }
}
(async()=>{
  const b=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
  try{
    const p=await b.newPage({viewport:{width:1280,height:900}});
    const errors=[];
    p.on('pageerror',e=>errors.push(String(e)));
    p.on('console',msg=>{if(msg.type()==='error') errors.push(msg.text());});
    await ready(p,pathToFileURL(file).href+'?scene=mock');
    await layout(p);
    const click=async id=>{await p.locator('#'+id).click();await pause(p);};
    const count=()=>p.locator('#count').textContent();
    assert.equal(await count(),'1 个高斯');
    await click('highlight');
    assert((await pixel(p))[0]>240,'near object should be red');
    assert((await pixel(p,262,196))[0]>(await pixel(p,262,176))[0]+35,'correlated ellipse');
    await click('hide');
    assert((await pixel(p))[2]>240,'hiding front object should reveal blue');
    await click('restore');
    assert((await pixel(p))[0]>240,'restore');
    await p.getByRole('button',{name:'薄荷绿'}).click();
    await click('paint');
    assert((await pixel(p))[1]>110,'recolor');
    await click('compare');
    assert((await pixel(p))[0]>240,'original');
    await click('compare');
    await click('undo');
    assert((await pixel(p))[0]>240,'undo');
    await click('clear');
    await click('view');
    assert.equal(await count(),'2 个高斯');
    await p.locator('#threshold').evaluate(el=>{el.value='.9';el.dispatchEvent(new Event('input'));});
    assert.equal(await count(),'1 个高斯');
    await click('next');
    assert((await pixel(p))[0]<5,'preset moved the scene');
    await click('prev');
    await click('in');
    assert.equal(await p.locator('#zoomValue').textContent(),'120%');
    await click('resetCamera');
    await p.selectOption('#query','1');
    assert.equal(await count(),'1 个高斯');
    await click('hide');
    await click('resetAll');
    assert((await pixel(p))[0]>240,'reset all edits');
    const r=await p.locator('#view').boundingBox();
    await p.mouse.move(r.x+50,r.y+50);
    await p.mouse.down();await p.mouse.move(r.x+140,r.y+90,{steps:3});await p.mouse.up();
    await p.mouse.wheel(0,-80);await p.keyboard.press('w');
    await click('resetCamera');
    assert((await pixel(p))[0]>240,'camera reset');
    console.log('Synthetic projection, composition, picking, edits, camera and responsive layouts passed.');
    // Exercise the optional service contract in memory. No real server is used.
    assert(await p.locator('#free').isHidden());
    assert(await p.locator('#fineClick').isHidden());
    const clickRequests=[];
    await p.route('http://editor.invalid/**',route=>{
      const req=route.request(),pathname=new URL(req.url()).pathname;
      if(pathname==='/') return route.fulfill({path:file,contentType:'text/html; charset=utf-8'});
      if(pathname==='/scene.js') return route.fulfill({path:path.join(dir,'mock.js'),contentType:'application/javascript'});
      if(pathname==='/query'&&req.method()==='POST'&&req.postDataJSON().text==='left object'){
        return route.fulfill({json:{text:'left object',scores:b64([.9,.8,.2])}});
      }
      if(pathname==='/click'&&req.method()==='POST'){
        clickRequests.push(req.postDataJSON());
        return route.fulfill({json:{scores:b64([.8,.2,.1])}});
      }
      return route.fulfill({status:204});
    });
    await ready(p,'http://editor.invalid/');
    await p.fill('#phrase','left object');
    await click('submit');
    await p.waitForFunction(()=>document.querySelector('#textInfo').textContent.includes('left object'));
    assert.equal(await count(),'2 个高斯');
    console.log('Optional text query passed with an intercepted response.');
    assert.equal(await p.locator('#fineClick').getAttribute('aria-pressed'),'false');
    await click('view');
    assert.equal(clickRequests.length,0);
    await click('fineClick');
    const pickCenter=async()=>{
      const box=await p.locator('#view').boundingBox();
      await p.mouse.click(box.x+box.width*252.5/504,box.y+box.height*186.5/372);
      await pause(p);
    };
    await pickCenter();
    await p.waitForFunction(()=>document.querySelector('#metric').textContent==='精细点选阈值');
    assert.deepEqual(clickRequests,[{name:'frame_00001.png',x:252,y:186}]);
    assert.equal(await count(),'1 个高斯');
    assert.equal(await p.locator('#threshold').inputValue(),'0.5');
    for(const change of ['in','ArrowLeft','w','d']){
      if(change==='in') await click('in');else await p.keyboard.press(change);
      assert(await p.locator('#fineReset').isVisible());
      await pickCenter();
      assert.equal(clickRequests.length,1);
      await click('fineReset');
      assert(await p.locator('#fineReset').isHidden());
    }
    await p.locator('#threshold').evaluate(el=>{el.value='.9';el.dispatchEvent(new Event('input'));});
    await click('next');
    await pickCenter();
    await p.waitForFunction(()=>document.querySelector('#threshold').value==='0.5');
    assert.deepEqual(clickRequests[1],{name:'frame_00002.png',x:252,y:186});
    await click('fineClick');
    await click('prev');
    await pickCenter();
    assert.equal(clickRequests.length,2);
    assert.equal(await p.locator('#threshold').inputValue(),'0.8');
    await layout(p);
    console.log('Fine click request, coordinates, threshold, camera guards and local fallback passed.');
    if(process.argv[2]){
      await ready(p,pathToFileURL(path.resolve(process.argv[2])).href);
      await layout(p);
      await p.screenshot({path:path.join(dir,'desktop.png'),fullPage:true});
      const name=await p.locator('#sceneName').textContent();
      console.log('Real scene',name,await count(),await pixel(p));
      if(name==='toys6'){
        // Fixed pixel in frame_00001, not a test label. Verify state across
        // all cameras without using the text selection as a ground truth.
        const sample=()=>p.evaluate(()=>{
          const src=document.querySelector('#view'),tmp=document.createElement('canvas');
          tmp.width=tmp.height=1;
          const ctx=tmp.getContext('2d');
          ctx.drawImage(src,Math.floor(325.5*src.width/504),Math.floor(85.5*src.height/378),1,1,0,0,1,1);
          return [...ctx.getImageData(0,0,1,1).data].slice(0,3);
        });
        await click('highlight');
        const red=await sample();
        const rect=await p.locator('#view').boundingBox();
        await p.mouse.click(rect.x+rect.width*325.5/504,rect.y+rect.height*85.5/378);
        await pause(p);
        assert((await p.locator('#stamp').textContent()).includes('(325, 85)'));
        const chosen=await count();
        assert.notEqual(chosen,'0 个高斯');
        assert.equal(await p.locator('#threshold').inputValue(),'0.8');
        await click('paint');
        const blue=await sample();
        assert(blue[2]>red[2]+10&&blue[0]<red[0]-10);
        for(let j=0;j<6;j++){
          await click('next');
          assert.equal(await count(),chosen);
        }
        assert.deepEqual(await sample(),blue);
        await click('hide');
        assert.notDeepEqual(await sample(),blue);
        await click('restore');
        assert.deepEqual(await sample(),red);
        console.log('toys6 (325, 85):',chosen,red,'→',blue,'→ restored');
        await click('highlight');
      }else await click('view');
      console.log('Click',await p.locator('#textInfo').textContent(),await count());
      await p.setViewportSize({width:390,height:900});await pause(p);
      await p.screenshot({path:path.join(dir,'mobile.png'),fullPage:true});
    }
    assert.deepEqual(errors,[]);
  }finally{await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
