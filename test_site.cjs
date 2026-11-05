/* Economic parity and complete dashboard wiring, without external packages. */
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const data=JSON.parse(fs.readFileSync(path.join(__dirname,'data/results.json'),'utf8'));
const source=fs.readFileSync(path.join(__dirname,'assets/app.js'),'utf8');
const context={};vm.createContext(context);vm.runInContext(source,context);
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-8,`${a} != ${b}`);
for(const r of data.rows){const a=context.ReinsMath.adjusted(r,.1,.25,1);near(a.adjusted_premium,r.premium);near(a.adjusted_value,r.runoff_value_10pct);near(a.adjusted_one_year,r.single_year_value_10pct);near(a.headroom,r.quote_headroom_10pct);}
for(const [label,commission,mult] of [['QS commission 0%',0,1],['QS commission 40%',.4,1],['Upfront XL/Agg quote +25%',.25,1.25],['Upfront XL/Agg quote -15%',.25,.85]]){
  for(const s of data.sensitivity.filter(r=>r.case===label)){const base=data.rows.find(r=>r.scenario==='Base'&&r.treaty===s.treaty),a=context.ReinsMath.adjusted(base,.1,commission,mult);near(a.adjusted_value,s.value);near(a.adjusted_premium,s.premium);}
}
const initial=context.ReinsMath.decision(data,.1,.25,1,35,235);
assert.equal(initial.winner.name,data.decision.winner);
assert.equal(context.ReinsMath.decision(data,.1,.25,1,35,220).winner,null);
assert.equal(context.ReinsMath.decision(data,.1,.25,1,0,0).winner,null);
assert.throws(()=>context.ReinsMath.decision(data,.1,.25,1,NaN,220));
const html=fs.readFileSync(path.join(__dirname,'synthetic.html'),'utf8'),elements={};
for(const m of html.matchAll(/id="([^"]+)"/g)) elements[m[1]]={value:'',innerHTML:'',textContent:'',hidden:false,events:{},addEventListener(name,fn){this.events[name]=fn;}};
for(const [id,value] of [['coc',10],['commission',25],['quote',100],['budget',35],['tail-limit',235],['scenario','Base'],['focus','C']])elements[id].value=String(value);
const browser={REINS_DATA:data,document:{getElementById:id=>{assert.ok(elements[id],`missing #${id}`);return elements[id];}}};browser.window=browser;vm.createContext(browser);vm.runInContext(source,browser);
assert.equal((elements.cards.innerHTML.match(/<article/g)||[]).length,5);
assert.ok(elements['ep-chart'].innerHTML.includes('<svg'));
assert.ok(elements['runoff-chart'].innerHTML.includes('<svg'));
assert.equal(elements.winner.textContent,data.decision.winner);
assert.ok(elements.verdict.textContent.includes('provisional'));
elements.budget.value='0';elements['tail-limit'].value='0';elements.budget.events.input();assert.equal(elements.winner.textContent,'No feasible structure');
elements.scenario.value='Recovery stress';elements.scenario.events.input();assert.ok(elements.matrix.innerHTML.includes('Recovery stress'));
elements.reset.events.click();assert.equal(elements.winner.textContent,data.decision.winner);
for(const id of ['paired','calibration','parameter','sensitivity','convergence','design','reconciliation','matrix'])assert.ok(elements[id].innerHTML.length>20,`empty #${id}`);
console.log('PASS: 30 exported rows, 20 Python sensitivity cases, decision/invalid limits, charts, all evidence sections, scenario and reset wiring');

