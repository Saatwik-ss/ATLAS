const $ = id => document.getElementById(id);
const workloads = {tile:'Tile',mixed:'Mixed',scatter:'Scatter',phase:'Phase',barrier:'Barrier',hotcold:'Hot/cold',compute:'Compute',stride1:'Stride 1',stride8:'Stride 8'};
const policies = {
  greedy:['Greedy','Greedy keeps issuing from the same warp while it is ready.'],
  pressure:['Pressure','Under pressure, this policy favors requests expected to use fewer memory sectors.'],
  rescue:['Rescue','Rescue gives priority to blocks with more warps waiting at a barrier.'],
  joint:['Joint','Joint prioritizes blocks with waiting warps, then favors smaller predicted requests.']
};
const setups = {
  base:'Base model with two issue slots and 32 miss entries per multiprocessor.',
  wide:'Miss tracking expands from 32 to 96 entries per multiprocessor.',
  small_cache:'The L1 cache has four sets per multiprocessor.',
  narrow:'Each multiprocessor can issue one instruction per tick.',
  limited:'Each multiprocessor has 8,192 registers.'
};
const palette = ['#942c20','#c1442a','#e97950','#f5ae82','#fbdbc1','#edece4','#c1e3d6','#82c6af','#49a28c','#187860','#095441'];
const variant = $('variant'), capacity = $('capacity');
const signColor = v => v < 0 ? 'var(--loss)' : v > 0 ? 'var(--gain)' : 'var(--ink)';
function percent(v, detailed=false) {
  const digits = detailed && Math.abs(v)<.01 && v!==0 ? 3 : 2;
  const num = Math.abs(v).toFixed(digits);
  if (+num===0 && v!==0) return v<0 ? '−<0.01%' : '+<0.01%';
  return (v>0 ? '+' : v<0 ? '−' : '') + num + '%';
}
function bin(v) {
  const m = Math.abs(v);
  const step = m===0 ? 0 : m<.25 ? 1 : m<1 ? 2 : m<2 ? 3 : m<5 ? 4 : 5;
  return 5 + Math.sign(v)*step;
}
let selected = 'scatter-joint', results, followup;
function inspect(row) {
  selected = row.workload+'-'+row.policy;
  for (const cell of $('heat').querySelectorAll('button')) cell.setAttribute('aria-pressed',cell.id===selected);
  const note = row.n==='1' ? 'One deterministic run' :
    `${row.n} paired runs · 95% bootstrap interval ${percent(+row.low,true)} to ${percent(+row.high,true)}`;
  $('reading').innerHTML = `<div class="result"><output style="color:${signColor(+row.saved_pct)}">${percent(+row.saved_pct,true)}</output>
    <strong>${workloads[row.workload]} / ${policies[row.policy][0]}</strong></div>
    <p>${policies[row.policy][1]}</p><small>${note}</small>`;
}
function matrix() {
  const group = results.filter(r => r.variant===variant.value);
  $('setup').textContent = setups[variant.value]+' Negative values mean more cycles than round robin. Shading changes at 0.25%, 1%, 2% and 5% in either direction.';
  const table = $('heat');
  table.innerHTML = '<thead><tr><th></th>'+Object.values(policies).map(([name])=>'<th scope="col">'+name+'</th>').join('')+'</tr></thead>';
  const body = table.createTBody();
  for (const [key,name] of Object.entries(workloads)) {
    const tr = body.insertRow();
    tr.innerHTML = '<th scope="row">'+name+'</th>';
    for (const policy of Object.keys(policies)) {
      const row = group.find(r=>r.workload===key && r.policy===policy);
      const cell = document.createElement('button'), v=+row.saved_pct, i=bin(v);
      cell.id = key+'-'+policy;
      cell.style.setProperty('--bg',palette[i]);
      cell.style.setProperty('--fg',i<=1 || i>=9 ? '#fff':'#142821');
      cell.textContent = percent(v);
      cell.setAttribute('aria-label',name+', '+policies[policy][0]+', '+percent(v,true)+' cycles saved');
      cell.onclick = () => inspect(row);
      tr.insertCell().append(cell);
    }
  }
  inspect(group.find(r=>r.workload+'-'+r.policy===selected));
}
function graph(id, ticks, labels, rows) {
  const left = n => (n-ticks[0])*100/(ticks.at(-1)-ticks[0])+'%';
  const grid = ticks.map(t => `<i class="${t===0?'zero':''}" style="left:${left(t)}"></i>`).join('');
  const axis = ticks.map((t,i) => `<span style="left:${left(t)}">${labels[i]}</span>`).join('');
  const marks = rows.map(({label,lo,hi,value,text,color,description}) => `
    <span>${label}</span>
    <div class="track" style="color:${color}" role="img" aria-label="${description}">
      ${grid}<em style="left:${left(lo)};right:calc(100% - ${left(hi)})"></em>
      ${id==='pairs' ? '<b class="hollow" style="left:'+left(hi)+'"></b>':''}
      <b style="left:${left(value)}"></b>
    </div><span class="value">${text}</span>`).join('');
  const columns = id==='pairs' ? '<div class="value columns"><span>GPU</span><span>Model</span></div>' : '<div></div>';
  $(id).innerHTML = '<div class="chart"><div class="axis">'+axis+'</div>'+columns+marks+'</div>';
}
function forest() {
  const rows = followup.filter(row => row.mshrs===capacity.value).map(row => ({
    label:workloads[row.workload], lo:+row.lo, hi:+row.hi, value:+row.saved_pct,
    text:percent(+row.saved_pct,true),color:signColor(+row.saved_pct),
    description:`95% interval ${percent(+row.lo,true)} to ${percent(+row.hi,true)}. Adjusted p value ${(+row.holm_p).toFixed(5)}.`
  }));
  graph('forest',[-3,-2,-1,0,1,2,3],['−3%','−2','−1','0','+1','+2','+3%'],rows);
}
async function csv(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error(url);
  const [head,...lines] = (await response.text()).trim().split(/\r?\n/);
  const keys = head.split(',');
  return lines.map(line => Object.fromEntries(line.split(',').map((field,i)=>[keys[i],field])));
}
async function load() {
  const [sweep, holdout, trend] = await Promise.all([csv('paired.csv'),csv('holdout.csv'),fetch('trend.json').then(r=>r.json())]);
  results=sweep;
  followup=holdout;
  $('bins').innerHTML = palette.map(color=>'<i style="background:'+color+'"></i>').join('');
  matrix();
  forest();
  const pairs = trend.normalized_hw_and_sim.map(([hw,sim],i) => ({
    label:'Stride '+(i+1), lo:hw, hi:sim, value:hw,
    text:`<span>${hw.toFixed(2)}×</span> <span>${sim.toFixed(2)}×</span>`, color:'var(--gain)',
    description:`GPU ${trend.median_ms[i].toFixed(4)} milliseconds. Simulation ${trend.cycles[i]} ticks.`
  }));
  graph('pairs',[1,2,3,4,5,6,7,8],[1,2,3,4,5,6,7,8].map(n=>n+'×'),pairs);
  variant.disabled = false;
  variant.onchange = matrix;
  capacity.onchange = forest;
  $('loading').textContent = '';
}
load().catch(() => {
  $('loading').textContent = 'Unable to load the results. Reload this page or open the study data below.';
});
