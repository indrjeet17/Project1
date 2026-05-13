
function setActive(){document.querySelectorAll('.nav a').forEach(a=>{if(a.href===location.href)a.classList.add('active')})} setActive();
async function predict(mode){
  const form=document.getElementById('predictForm'); const data=Object.fromEntries(new FormData(form).entries());
  const api = mode==='imdb' ? '/api/imdb-predict' : '/api/social-predict';
  const res=await fetch(api,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const out=await res.json();
  const box=document.getElementById('result'); box.style.display='block';
  document.getElementById('predValue').textContent=out.predicted_value;
  document.getElementById('predPercent').textContent=out.percentage + '%';
  document.getElementById('predMsg').textContent=out.message;
  document.getElementById('bar').style.width=out.percentage + '%';
  document.getElementById('inputsUsed').textContent=JSON.stringify(out.model_inputs_used, null, 2);
}
async function loadSample(mode){
  const api = mode==='imdb' ? '/api/imdb-predict' : '/api/social-predict';
  const res=await fetch(api); const out=await res.json();
  Object.entries(out.model_inputs_used).forEach(([k,v])=>{const el=document.querySelector(`[name="${CSS.escape(k)}"]`); if(el) el.value = v ?? '';});
  const box=document.getElementById('result'); if(box){box.style.display='block'; document.getElementById('predValue').textContent=out.predicted_value; document.getElementById('predPercent').textContent=out.percentage+'%'; document.getElementById('predMsg').textContent=out.message; document.getElementById('bar').style.width=out.percentage+'%'; document.getElementById('inputsUsed').textContent=JSON.stringify(out.model_inputs_used,null,2);}
}
