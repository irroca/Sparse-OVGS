// Run against an SSH-forwarded editor, with the toys6 demonstration loaded.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
  const b=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
  try {
    const p=await b.newPage({viewport:{width:1280,height:920}});
    const errors=[];
    p.on('pageerror',e=>errors.push(String(e)));
    await p.goto(process.argv[2]||'http://127.0.0.1:18765/');
    await p.waitForFunction(()=>document.querySelector('#loading').hidden);
    await p.locator('#phrase').fill('tiny blue elephant');
    await p.locator('#submit').click();
    await p.waitForFunction(()=>document.querySelector('#stamp').textContent.includes('tiny blue elephant'));
    const count=()=>p.locator('#count').textContent();
    console.log('Novel text',await count());
    await p.locator('#fineClick').click();
    const r=await p.locator('#view').boundingBox();
    const res=p.waitForResponse(r=>r.url().endsWith('/click'));
    await p.mouse.click(r.x+r.width*325.5/504,r.y+r.height*85.5/378);
    const response=await res;
    assert.equal(response.status(),200);
    const payload=await response.json();
    assert.equal(payload.mode,process.argv[3]||'supported');
    const bytes=Buffer.from(payload.scores,'base64');
    const scores=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4);
    assert.equal(scores.length,60000);
    const expected=scores.filter(x=>x>=0.5).length;
    assert.deepEqual(response.request().postDataJSON(),{name:'frame_00001.png',x:325,y:85});
    await p.waitForFunction(()=>document.querySelector('#stamp').textContent.includes('精细点选'));
    const chosen=await count();
    assert.notEqual(chosen,'0 个高斯');
    assert.equal(Number(chosen.replace(/[^0-9]/g,'')),expected);
    console.log('API selection mode',payload.mode,'count',expected);
    assert.equal(await p.locator('#threshold').inputValue(),'0.5');
    await p.locator('#paint').click();
    for(let j=0;j<6;j++) {
      await p.locator('#next').click();
      assert.equal(await count(),chosen);
    }
    await p.locator('#undo').click();
    assert.deepEqual(errors,[]);
    console.log('SAM + weighted readout',chosen,'six views, undo OK');
  } finally { await b.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
