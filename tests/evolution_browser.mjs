// Browser integration test for a running local service. No external fixtures, isolated candidate only.
import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
const {chromium}=await import(process.env.RX_PLAYWRIGHT || 'playwright');
const url='http://localhost:8742';
const evidence=process.env.RX_TEST_LEARN==='yes'?'runtime/v18/web-check':'runtime/v18/web-final';
await mkdir(evidence,{recursive:true});
const browser=await chromium.launch({
  executablePath:process.env.RX_BROWSER || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  args:['--disable-background-networking','--disable-sync','--disable-component-update'],headless:true
});
const attempts=[],exceptions=[],checks=[];
try{
 const page=await browser.newPage({viewport:{width:1440,height:900},locale:'ar-IQ'});
 page.setDefaultTimeout(15000);
 page.on('pageerror',e=>{exceptions.push(e.message);console.warn(e.message)});
 await page.route('**/*',r=>{
    if(new URL(r.request().url()).origin===url)return r.continue();
    attempts.push(r.request().url());return r.abort();
 });
 await page.goto(url);
 await page.waitForSelector('#status.ok');
 const screen=async name=>page.screenshot({path:evidence+'/'+name+'.png'});
 const click=s=>page.locator(s).click();
 await screen('desktop');
 assert.equal((await (await page.request.get(url+'/api/status')).json()).loaded,false);
 async function check(engine,needle){
   const turn=page.locator('.turn').last();
   await turn.locator('.tools, .feedback').first().waitFor({timeout:65000});
   const actual=await turn.locator('.author bdi').innerText();
   const text=await turn.locator('.reply').innerText();
   assert.equal(actual,engine,await turn.innerText());
   assert.ok(text.length && (!needle || text.includes(needle)),text);
   const data={engine:actual,measurements:await turn.locator('.measures').innerText()};
   if(actual.includes('Qwen'))data.sample=text.slice(0,100);checks.push(data);console.log(actual,text.slice(0,80),data.measurements.replace(/\n/g,' '));
 }
 async function chat(prompt,engine,needle){
   if(prompt)await page.fill('#prompt',prompt);
   await click('#send');await check(engine,needle);
 }
 await click('.suggestion:first-child');
 await chat(null,'RX-GENESIS PRIME','ضوء');
 await click('[data-mode=tools]');await chat('شكد ٣٧ × ١٢؟','RX Calculator','444');
 await chat('اشرح لي القمر.','RX-GENESIS PRIME');
 assert.equal((await (await page.request.get(url+'/api/status')).json()).loaded,false);
 await click('[data-mode=hybrid]');await chat('Explain a clock.','RX-GENESIS PRIME','time');

 await chat('جاوبني باختصار بالعراقي، شنو عاصمة العراق؟','Qwen3-4B-Instruct-2507-4bit','بغداد');
 assert.equal((await page.locator('.reply').last().innerText()).includes('444'),false);await screen('chat');
 await chat('gcd 123 9','RX GCD','3');
 await click('#fresh');await click('#sessions');await page.locator('dialog .pick').last().click();
 assert.equal(await page.locator('.turn').count(),3);
 await click('#sessions');await click('dialog .primary');assert.equal(await page.locator('.turn').count(),0);
 await chat('شكد ٣٧ × ١٢؟','RX Calculator','444');
 await click('#stats');await screen('stats');await click('.cross');
 await click('[data-mode=base]');
 await chat('Respond with one short sentence in English. Name the largest planet in the solar system.','Qwen3-4B-Instruct-2507-4bit','Jupiter');
 await chat('What is its name in Arabic? Give just the name.','Qwen3-4B-Instruct-2507-4bit');
 await page.fill('#prompt','Tell a long story in 400 words.');await click('#send');await click('#stop');
 await page.getByText('أوقفت الطلب.',{exact:true}).waitFor();await page.waitForTimeout(1200);
 await click('[data-mode=independent]');
 await chat('شنو تعرف عن الشمس؟','RX-GENESIS PRIME','حرارة');
 await chat('شوكت الشمس تشرق؟','خارج النطاق','نطاق');
 await click('[data-mode=lab]');await click('.suggestion:first-child');await click('#send');
 await click('dialog .primary');await check('EVOLUTION · Core V2','777777');await screen('lab');
 await click('[data-lab=describe]');await click('dialog .primary');await check('EVOLUTION · Concepts','الحديد');
 await click('[data-lab=locator]');await click('dialog .primary');await check('EVOLUTION · Locator','السوق');
 await click('[data-lab=cache]');await click('dialog .primary');await check('PRIME · KV','ضوء');
 await click('[data-lab=column]');await click('dialog .primary');await check('ASCENSION · Column','99999999');
 await click('#modeLink');await click('.pick:nth-of-type(2)');
 for(const [lab,engine,needle] of [['inventory','RX Binding','145'],['archive','RX Evidence','الأحد'],['paths','RX Truth Engine','352'],['parallel','RX Parallel','100 - 12 = 88'],['read','RX Hyperperception','153'],['ring','RX-GENESIS Anchor','2']]){
    await click('[data-lab='+lab+']');await click('dialog .primary');await check(engine,needle)
 }
 if(process.env.RX_TEST_LEARN==='yes'){
   await click('[data-mode=learning]');await click('.suggestion:nth-child(2)');await click('#send');await click('dialog .primary');await check('RX Skill Lab','متاح');
   await click('[data-lab=trial]');await click('dialog .primary');await check('RX Skill Trial','نعم');
   await click('[data-lab=learn]');assert.ok(!await page.isVisible('dialog .primary'));await click('.cross');
 }
 await click('#fresh');assert.equal(await page.locator('.turn').count(),0);
 await page.setViewportSize({width:1280,height:720});await screen('laptop');
 await page.setViewportSize({width:390,height:844});await page.waitForFunction(()=>window.innerWidth===390);await page.evaluate(()=>document.fonts.ready);await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));await screen('mobile');
 await click('#menu');await click('[data-mode=independent]');
 await click('.suggestion:first-child');await chat(null,'RX-GENESIS PRIME','ضوء');
 await screen('mobile-chat');
 assert.equal(await page.evaluate(()=>document.body.scrollWidth>window.innerWidth),false);
 assert.deepEqual(exceptions,[]);assert.deepEqual(attempts,[]);
 await writeFile(evidence+'/browser.json',JSON.stringify({checks,external:attempts,exceptions},null,2));
 console.log(checks.length,'browser checks passed, no remote page requests');
}finally{await browser.close()}
