import os from 'node:os';
const deps=process.env.RX_NODE_DEPS||os.homedir()+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/';
const {chromium}=await import(deps+'/playwright/index.mjs');
const browser=await chromium.launch({executablePath:process.env.RX_BROWSER||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:['--disable-background-networking','--disable-component-update','--disable-sync']});
try{
 const url='http://127.0.0.1:8742';
 const a=await browser.newPage(),b=await browser.newPage({viewport:{width:390,height:850}});
 for(const p of [a,b]){
  await p.route('**/*',route=>route.request().url().startsWith(url+'/')?route.continue():route.abort());
  await p.goto(url);
  if(!/Cognition 1.9/.test(await p.title())||await p.evaluate(()=>document.body.scrollWidth>innerWidth))throw Error('view');
 }
 async function test(p,mode,q,expect){
  await p.selectOption('select',mode);await p.fill('textarea',q);
  await p.click('button[type=submit]');await p.locator('article:last-child small').waitFor({timeout:10000});
  let text=await p.locator('article:last-child').innerText();if(!text.includes(expect))throw Error(mode+' '+text);
  console.log(mode,text.slice(-140));
 }
 await test(a,'Independent','Hello','Cognition 1.9');
 if(await b.locator('article').count())throw Error('isolation');
 await test(b,'Tools','81 + 9','90');
 await test(a,'Research','Define a magnet','intent');
 await a.selectOption('select','Independent');await a.fill('textarea','What is the cost of a tree?');
 await a.evaluate(()=>{document.querySelector('form').requestSubmit();document.querySelector('#stop').click()});
 await a.waitForFunction(()=>document.body.innerText.includes('أوقفت الطلب'));
 await a.waitForTimeout(400);
 b.on('dialog',d=>d.accept());
 await test(b,'Learning','even','stable = True');
 await test(b,'Synergy','81 + 9','90');
 await b.click('#clear');if(await b.locator('article').count())throw Error('clear');
 console.log('Local UI, abort and session isolation passed');
}finally{await browser.close()}
