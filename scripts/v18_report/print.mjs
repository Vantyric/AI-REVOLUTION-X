import fs from 'node:fs';
import os from 'node:os';
const deps=process.env.RX_NODE_DEPS||os.homedir()+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/';
const {chromium}=await import(deps+'/playwright/index.mjs');
const {marked}=await import(deps+'/marked/lib/marked.esm.js');
const dir='runtime/v18/render/';
const browser=await chromium.launch({executablePath:process.env.RX_BROWSER||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:['--disable-background-networking','--disable-component-update','--disable-sync']});
try{
for(const lang of ['AR','EN']){
const ar=lang=='AR';
const pages=JSON.parse(fs.readFileSync(dir+lang+'.json'));
const doc=await browser.newPage({offline:true});
await doc.route('**/*',route=>route.abort());
const style=`@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;font-family:Arial,sans-serif;color:#193249;-webkit-print-color-adjust:exact;print-color-adjust:exact}section{width:210mm;height:296.7mm;padding:15mm 16mm 15mm;break-after:page;position:relative}section:last-child{break-after:auto}
header,footer{display:flex;justify-content:space-between;direction:ltr;font-size:10.4px;letter-spacing:1.5px;font-weight:bold;color:#126962}header{padding-bottom:12px;border-bottom:3px solid #108d82}footer{position:absolute;bottom:11mm;left:16mm;right:16mm;border-top:1px solid #bdd2d7;padding-top:11px;color:#44617b}main{font-size:${ar?'19.7':'18.2'}px;line-height:${ar?'1.65':'1.5'}}h2{font-size:1.87em;line-height:1.2;letter-spacing:${ar?'0':'-.6px'};margin:29px 0 22px;color:#102a44}h3{font-size:1.13em;line-height:1.45;margin:19px 0 5px;color:#087461}p{margin:11px 0}a{color:#096766;text-decoration:underline}table{direction:ltr;border-collapse:collapse;width:100%;font-size:13.65px;line-height:1.3;margin:16px 0;font-variant-numeric:tabular-nums}
th,td{padding:8px 6px;text-align:left;border-bottom:1px solid #d9e6e9}th{background:#193852;color:white}tr:nth-child(even){background:#f0f6f6}code{direction:ltr;unicode-bidi:isolate;overflow-wrap:anywhere;font-size:12px}figure{background:#edf5f5;border-radius:8px;margin:18px 0;padding:17px 20px}figcaption{color:#185260;font-size:14px;font-weight:700;margin-bottom:9px}.bar{display:grid;grid-template-columns:156px 1fr 90px;align-items:center;height:28px;font-size:14px}.bar span{height:12px;background:#d6e6e6}.bar i{display:block;background:#0e8278;height:100%}.bar:first-of-type i{background:#284864}.bar strong{text-align:right}
table:has(th:nth-child(10)){font-size:11.7px}table:has(th:nth-child(10)) :is(th,td){padding:7px 3.5px}table:has(th:nth-child(13)){font-size:10.9px}td{overflow-wrap:break-word}td:first-child{white-space:nowrap}td a{white-space:nowrap}table :is(td,th){font-feature-settings:"tnum" 1}section:first-of-type{border-top:7px solid #193852}section:first-of-type h2{margin-top:45px;font-size:2.4em}section:first-of-type p:first-of-type{color:#00776b;letter-spacing:1px;direction:ltr}`;
const html='<html lang="'+lang.toLowerCase()+'" dir="'+(ar?'rtl':'ltr')+'"><meta charset="utf-8"><title>REVOLUTION-X | v1.8 • '+lang+'</title><style>'+style+'</style><body>'+pages.map((m,i)=>'<section><header><span>REVOLUTION–X   /   RESEARCH</span><span>V1.8     •     DEC 2026</span></header><main>'+marked.parse(m)+'</main><footer><span>LOCAL RESEARCH HANDOVER     /     '+lang+'</span><span>'+String(i+1).padStart(2,'0')+'   /   '+pages.length+'</span></footer></section>').join('')+'</body></html>';
fs.writeFileSync(dir+lang+'.html',html);
await doc.setContent(html);await doc.emulateMedia({media:'print'});
console.log(lang,await doc.evaluate(async()=>{await document.fonts.ready;return [...document.querySelectorAll('section')].map((s,i)=>{const m=s.querySelector('main'),f=s.querySelector('footer');let size=parseFloat(getComputedStyle(m).fontSize);while(m.getBoundingClientRect().bottom>f.getBoundingClientRect().top-50&&size>13){size-=.25;m.style.fontSize=size+'px'}if(m.getBoundingClientRect().bottom>f.getBoundingClientRect().top-30||m.scrollWidth>m.clientWidth+2)throw Error('overflow '+(i+1));return +size.toFixed(1)})}));
await doc.pdf({path:'runtime/v18/HANDOVER/REVOLUTION-X-V18-MASTER-RESEARCH-REPORT-'+lang+'.pdf',printBackground:true,preferCSSPageSize:true});
await doc.close()
}}finally{await browser.close()}
