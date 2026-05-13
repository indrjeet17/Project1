
const chartInstances = {};
function makeChart(canvas, chart){
  if(chartInstances[canvas.id]) chartInstances[canvas.id].destroy();
  let config;
  const common = {responsive:true, maintainAspectRatio:false, animation:false, plugins:{legend:{display: chart.type==='pie'}, tooltip:{enabled:true}}, scales:{x:{ticks:{color:'#cbd5e1', maxRotation:45, minRotation:0}, grid:{color:'rgba(255,255,255,.06)'}}, y:{ticks:{color:'#cbd5e1'}, grid:{color:'rgba(255,255,255,.06)'}}}};
  if(chart.type==='scatter'){
    config={type:'scatter', data:{datasets:[{label:chart.title, data:chart.data, pointRadius:3}]}, options:common};
  } else if(chart.type==='line'){
    config={type:'line', data:{labels:chart.labels, datasets:[{label:chart.y, data:chart.data, tension:.35, fill:true}]}, options:common};
  } else {
    config={type:'bar', data:{labels:chart.labels, datasets:[{label:chart.y || 'Value', data:chart.data, borderWidth:1}]}, options:common};
  }
  chartInstances[canvas.id] = new Chart(canvas, config);
}
async function loadDashboard(api){
  const res = await fetch(api); const data = await res.json();
  const kpiGrid=document.getElementById('kpis'); kpiGrid.innerHTML='';
  Object.entries(data.kpis).forEach(([k,v])=>{kpiGrid.innerHTML += `<div class="kpi-card"><div class="kpi-label">${k}</div><div class="kpi-value">${v}</div></div>`});
  document.getElementById('datasetInfo').innerHTML = `Shape: <b>${data.dataset_shape[0]}</b> rows × <b>${data.dataset_shape[1]}</b> columns<br>Columns used: ${data.columns_used.map(c=>`<span class="pill">${c}</span>`).join('')}`;
  const grid=document.getElementById('charts'); grid.innerHTML='';
  data.charts.slice(0,4).forEach((chart,i)=>{const id=`chart_${i}`; grid.innerHTML += `<div class="chart-card"><h3>${chart.title}</h3><div class="chart-wrap"><canvas id="${id}"></canvas></div></div>`; setTimeout(()=>makeChart(document.getElementById(id), chart),0)});
}
