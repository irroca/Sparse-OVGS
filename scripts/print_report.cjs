// Offline A4 version. Strip local file links before printing to avoid private filesystem paths.
const {chromium}=require('playwright');
const path=require('node:path'),fs=require('node:fs');
const {pathToFileURL,fileURLToPath}=require('node:url');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:940}});
  const src=path.resolve(process.argv[2]||'docs/final-report.html');
  const dir=path.resolve('.cache/report');
  fs.mkdirSync(dir,{recursive:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('requestfailed',r=>errors.push(r.url()));
  await page.goto(pathToFileURL(src).href);
  await page.evaluate(()=>document.fonts.ready);
  const links=await page.evaluate(()=>Array.from(document.links,a=>a.href));
  for(const url of links.filter(a=>a.startsWith('file:')))assert(fs.existsSync(fileURLToPath(url)),url);
  for(const width of [1440,390,320]){
   await page.setViewportSize({width,height:940});
   const info=await page.evaluate(()=>({scrollWidth:document.documentElement.scrollWidth,
     broken:[...document.images].filter(i=>!i.naturalWidth).length,
     equations:document.querySelectorAll('math').length,sections:document.querySelectorAll('h2').length,
     tables:document.querySelectorAll('table').length,images:document.images.length}));
   console.log(width,info);
   assert.equal(info.broken,0);
   assert(info.scrollWidth<=width);
   await page.screenshot({path:path.join(dir,'report-'+width+'.png')});
  }
  await page.setViewportSize({width:1440,height:940});
  await page.emulateMedia({media:'print'});
  await page.evaluate(()=>{
    for(const el of [...document.links]) if(el.href.startsWith('file:'))el.removeAttribute('href');
  });
  await page.pdf({path:src.replace(/\.html$/,'.pdf'),printBackground:true,preferCSSPageSize:true});
  console.log('Checked',links.length,'links and printed A4');
  assert.deepEqual(errors,[]);
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
