import assert from 'node:assert/strict';
import {writeFile} from 'node:fs/promises';
const {chromium}=await import(process.env.RX_PLAYWRIGHT);
const browser=await chromium.launch({executablePath:'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:['--disable-background-networking','--disable-sync','--disable-component-update']});
try{
 const p=await browser.newPage();
 const url='http://localhost:8742';
 await p.route('**/*',r=>new URL(r.request().url()).origin===url?r.continue():r.abort());
 await p.goto(url);await p.waitForSelector('#status.ok');
 await p.locator('[data-mode=base]').click();
 const stats=await p.evaluate(async()=>{
  const started=performance.now();
  const events=[];
  const thread=document.getElementById('thread');
  let cancelled=false;
  const watcher=new MutationObserver(()=>{
   const live=thread.querySelector('.live');
   if(live?.textContent){
    events.push([performance.now()-started,live.textContent.length]);
    if(events.length>=5&&!cancelled){cancelled=true;document.getElementById('stop').click()}
   }
  });
  watcher.observe(thread,{childList:true,subtree:true,characterData:true});
  const prompt=document.getElementById('prompt');
  prompt.value='Explain the water cycle to a student in four detailed paragraphs with examples.';prompt.dispatchEvent(new Event('input'));
  document.getElementById('send').click();
  while(!thread.querySelector('.feedback,.tools')&&performance.now()-started<40000)await new Promise(r=>setTimeout(r,25));
  watcher.disconnect();
  return {events,cancelled,notice:thread.querySelector('.feedback')?.innerText};
 });
 console.log(stats);
 assert.ok(stats.cancelled&&stats.events.length>=5&&stats.notice==='أوقفت الطلب.');
 await p.waitForTimeout(900);
 await p.fill('#prompt','Write the single word blue.');await p.locator('#send').click();
 await p.locator('.turn').last().locator('.tools').waitFor({timeout:20000});
 await writeFile('runtime/v15/web-check/stream.json',JSON.stringify({...stats,reusable:true}));
}finally{await browser.close()}
