/* Real explorer wiring against complete authoritative Python exports. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const read=p=>fs.readFileSync(path.join(__dirname,p),'utf8');
const data=JSON.parse(read('data/real_results.json')),source=read('assets/real_app.js');
const context={};vm.createContext(context);vm.runInContext(source,context);
for(const model of ['Empirical + GPD','Truncated lognormal','Pareto']){
  for(const treaty of data.contracts.map(c=>c.name)){
    const selected=context.RealStudy.select(data,model,treaty);
    assert.equal(selected.annual.length,11);
    assert.equal(selected.row.model,model);
    assert.deepEqual(Array.from(selected.annual),data.annual.filter(r=>r.treaty===treaty));
  }
}
assert.throws(()=>context.RealStudy.select(data,'unknown','No cover'));
const elements={};
for(const m of read('index.html').matchAll(/id="([^"]+)"/g))elements[m[1]]={value:'',textContent:'',innerHTML:'',events:{},addEventListener(k,v){this.events[k]=v;}};
elements['real-model'].value='Empirical + GPD';elements['real-treaty'].value='15 xs 5';
const browser={REAL_DATA:data,document:{getElementById:id=>{assert.ok(elements[id],`missing ${id}`);return elements[id];}}};browser.window=browser;
vm.createContext(browser);vm.runInContext(source,browser);
assert.ok(elements['real-selection'].innerHTML.includes('15 xs 5'));
assert.equal((elements['real-replay'].innerHTML.match(/<tr>/g)||[]).length,12);
const replay=elements['real-replay'].innerHTML;
elements['real-model'].value='Pareto';elements['real-model'].events.change();
assert.ok(elements['real-selection'].innerHTML.includes('Pareto'));
assert.equal(elements['real-replay'].innerHTML,replay);
elements['real-treaty'].value='No cover';elements['real-treaty'].events.change();
assert.notEqual(elements['real-replay'].innerHTML,replay);
elements['real-reset'].events.click();assert.equal(elements['real-replay'].innerHTML,replay);
const fallback={document:browser.document};fallback.window=fallback;vm.createContext(fallback);vm.runInContext(source,fallback);
assert.ok(elements['real-selection'].textContent.includes('static tables'));
console.log(`PASS: ${data.rows.length} real-model selections, 11-year replay, model-invariant history, cover changes, reset and missing-data fallback`);
