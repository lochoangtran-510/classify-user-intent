/* Run from repository root; requires Node 22+ and Playwright with Chromium. */
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {spawn}=require('node:child_process');
const fs=require('node:fs/promises');
const os=require('node:os');
const path=require('node:path');
const {chromium}=require('playwright');
const delay=ms=>new Promise(r=>setTimeout(r,ms));
const port=process.env.LUMA_BROWSER_PORT||'18766', base=`http://127.0.0.1:${port}`;
const report={scope:'Local real browser → HTTP website → SQLite, synthetic queued CPU mock; not cloud/GPU capacity.', concurrent_users:4, rounds:3, checks:[], journeys:[], errors:[]};
async function main(){
  const workspace=await fs.mkdtemp(path.join(os.tmpdir(),'luma-browser-'));
  const server=spawn(process.env.LUMA_TEST_PYTHON||'.venv/bin/python',['-m','tests.browser.server',workspace,port],{stdio:['ignore','ignore','pipe']});
  let serverErrors='';server.stderr.on('data',chunk=>{serverErrors+=chunk;});
  let browser;
  try{
    let ready=false;
    for(let i=0;i<100;i++){try{if((await fetch(base+'/health')).ok){ready=true;break;}}catch{}await delay(100);}
    assert.ok(ready,`test server not ready: ${serverErrors}`);
    browser=await chromium.launch({headless:true,...(process.env.LUMA_BROWSER_EXECUTABLE?{executablePath:process.env.LUMA_BROWSER_EXECUTABLE}:{})});
    report.browser=browser.version();
    const pages=await Promise.all(Array.from({length:4},async(_,i)=>{
      const context=await browser.newContext();const page=await context.newPage();page.setDefaultTimeout(10000);
      page.on('pageerror',error=>report.errors.push(error.message));
      await page.goto(base);await page.locator(`[data-login="customer-browser-${i}"]`).click();
      await page.locator('#message').waitFor();return page;
    }));
    const submit=async(page,text)=>{await page.locator('#message').fill(text);await page.locator('#intake-form button').click();};
    const reset=async page=>{await page.locator('[data-reset]').first().click();await page.locator('#message').waitFor();};
    const metricRows=async()=> (await (await fetch(base+'/__test/metrics')).json()).rows;
    const waitRow=async text=>{for(let i=0;i<100;i++){if((await metricRows()).some(r=>r.text===text))return;await delay(100);}throw Error('missing server metric '+text);};
    for(let round=0;round<report.rounds;round++){
      await Promise.all(pages.map(async(page,i)=>{
        const text=`Calculate total round ${round} user ${i}`;const start=performance.now();
        await submit(page,text);await page.locator('[name="expression"]').waitFor();
        const draftMs=performance.now()-start;
        await page.locator('[name="expression"]').fill(`${i}+${round}`);
        await page.locator('#execute-form button[type="submit"], #execute-form button:not([type])').click();
        await page.locator('.detail-id').waitFor();
        assert.equal(await page.locator('.result-item strong').first().textContent(),String(i+round)+' ');
        report.journeys.push({user:i,round,text,draft_ms:draftMs,completed_ms:performance.now()-start});
        await reset(page);
      }));
    }
    report.checks.push('12 concurrent browser-to-website calculations completed with correct results');
    // Start four slow requests; the explicit selection must escape its own pending inference.
    await Promise.all(pages.map((page,i)=>submit(page,`Calculate slow switch ${i}`)));
    const manualStart=performance.now();
    await pages[0].locator('[data-use="reminder"]').click();
    await pages[0].locator('[name="title"]').waitFor();
    report.manual_while_queued_ms=performance.now()-manualStart;
    await pages[0].locator('[name="title"]').fill('Browser confirmation reminder');
    await pages[0].locator('#execute-form button:not([type])').click();
    await pages[0].locator('[data-confirm]').waitFor();
    const historyBefore=await pages[0].evaluate(async()=> (await (await fetch('/assistant/api/activities')).json()).length);
    assert.equal(historyBefore,3);
    // Lose the committed response once, then retry the exact same operation.
    let drop=true;const operationKeys=[];
    await pages[0].route('**/assistant/api/activities',async route=>{
      if(route.request().method()!=='POST')return route.continue();
      operationKeys.push(route.request().headers()['idempotency-key']);
      if(drop){drop=false;await route.fetch();await route.abort('failed');}else await route.continue();
    });
    await pages[0].locator('[data-confirm]').click();await pages[0].locator('[role="alert"]').waitFor();
    await pages[0].locator('[data-confirm]').click();await pages[0].locator('.detail-id').waitFor();
    assert.equal(operationKeys.length,2);assert.equal(operationKeys[0],operationKeys[1]);
    await pages[0].unroute('**/assistant/api/activities');
    for(let i=0;i<4;i++)await waitRow(`Calculate slow switch ${i}`);
    assert.equal(await pages[0].locator('.result-item strong').first().textContent(),'Browser confirmation reminder');
    await pages[0].reload();await pages[0].locator('[data-nav="activities"]').first().click();
    await pages[0].locator('.activity-row').first().waitFor();assert.equal(await pages[0].locator('.activity-row').count(),4);
    for(const page of pages.slice(1))await reset(page);
    await pages[0].locator('[data-nav="home"]').first().click();
    report.checks.push('manual reminder opens while four model requests are outstanding; confirmation, lost-response retry, reload history and late-response isolation pass');
    // Real server inference failure becomes a recoverable manual draft.
    await submit(pages[1],'Calculate unavailable');await pages[1].locator('#execute-form').waitFor();
    assert.ok((await pages[1].locator('.content').textContent()).includes('Bước phân loại đang không sẵn sàng'));
    await pages[1].locator('[name="change_kind"]').selectOption('calculator');
    await pages[1].locator('#execute-form button:not([type])').click();await pages[1].locator('.detail-id').waitFor();
    report.checks.push('inference failure preserves request and permits manual completion');
    // HTTP 503 intake retry preserves text/key and then succeeds against the real server.
    let fail=true;const retryKeys=[];
    await pages[2].route('**/assistant/api/requests',async route=>{
      retryKeys.push(route.request().headers()['idempotency-key']);
      if(fail){fail=false;await route.fulfill({status:503,contentType:'application/json',body:JSON.stringify({detail:'Injected temporary failure'})});}else await route.continue();
    });
    await submit(pages[2],'Calculate retry');await pages[2].locator('[role="alert"]').waitFor();
    assert.equal(await pages[2].locator('#message').inputValue(),'Calculate retry');
    await pages[2].locator('#intake-form button').click();await pages[2].locator('[name="expression"]').waitFor();
    assert.equal(retryKeys[0],retryKeys[1]);
    report.checks.push('HTTP failure retains input and idempotency key; retry recovers');
    const rows=await metricRows();report.inference=rows;
    for(const journey of report.journeys){const row=rows.find(r=>r.text===journey.text);assert.ok(row);journey.synthetic_queue_ms=row.queue_ms;journey.mock_service_ms=row.service_ms;}
    assert.ok(report.journeys.some(r=>r.synthetic_queue_ms>300),'did not exercise an actual synthetic queue');
    assert.ok(!rows.some(r=>r.text==='Remind me to bring documents for my business trip.'),'manual choice invoked inference');
    assert.deepEqual(report.errors,[]);report.status='passed';
  }catch(error){report.status='failed';report.failure=error.stack;process.exitCode=1;}
  finally{
    if(browser)await browser.close();server.kill('SIGTERM');
    await new Promise(resolve=>{if(server.exitCode!==null)resolve();else server.once('exit',resolve);});
    report.timestamp=new Date().toISOString();
    report.source_sha256={};
    for(const file of ['apps/assistant/main.py','apps/assistant/static/app.js','src/intent_mlops/assistant/catalog.py','src/intent_mlops/support/store.py','tests/browser/server.py','tests/browser/acceptance.cjs','tests/browser/intake.test.cjs'])
      report.source_sha256[file]=createHash('sha256').update(await fs.readFile(file)).digest('hex');
    const output=process.env.LUMA_BROWSER_REPORT||'reports/browser-acceptance.json';await fs.mkdir(path.dirname(output),{recursive:true});
    await fs.writeFile(output,JSON.stringify(report,null,2)+'\n');
    console.log(JSON.stringify({status:report.status,checks:report.checks,journeys:report.journeys.length,manual_while_queued_ms:report.manual_while_queued_ms,failure:report.failure,output},null,2));
    await fs.rm(workspace,{recursive:true,force:true});
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
