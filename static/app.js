const $=s=>document.querySelector(s);
const run=$("#run"), result=$("#result");
let lastSignal=null;
const fmt=v=>Number(v).toFixed(5);
function render(d){
  const signal=d.signal;
  const cls=signal==="CALL"?"up":signal==="PUT"?"down":"sideways";
  const checks=Object.entries(d.checks||{}).map(([k,v])=>'<div class="metric"><small>'+k+'</small><strong class="'+(v?'up':'down')+'">'+(v?'Confirmed':'Not confirmed')+'</strong></div>').join("");
  result.innerHTML='<div class="forecast-top"><div><small style="color:var(--muted)">EUR/USD · 1-minute candles</small><div class="direction '+cls+'">'+signal+'</div></div><div style="text-align:right"><small style="color:var(--muted)">Rule confirmations</small><div class="direction">'+d.score+'/'+d.max_score+'</div></div></div>'+
  '<div class="price-grid"><div class="metric"><small>Latest data price</small><strong>'+fmt(d.price)+'</strong></div><div class="metric"><small>RSI (14)</small><strong>'+d.rsi+'</strong></div><div class="metric"><small>EMA 9 / EMA 21</small><strong>'+(d.ema9>d.ema21?'Bullish':'Bearish')+'</strong></div><div class="metric"><small>Support (30 bars)</small><strong>'+fmt(d.support)+'</strong></div><div class="metric"><small>Resistance (30 bars)</small><strong>'+fmt(d.resistance)+'</strong></div></div>'+
  '<div class="price-grid">'+checks+'</div><p style="color:var(--muted);font-size:11px;margin-top:18px">Last candle: '+new Date(d.candle_time).toLocaleString()+' · '+d.data_source+(d.cached_data?' · cached data':'')+'</p><p style="color:var(--muted)">'+d.reason+'</p>';
  if(signal!=="NO TRADE" && signal!==lastSignal && "Notification" in window && Notification.permission==="granted"){
    new Notification("EUR/USD signal: "+signal,{body:"Rule confirmations: "+d.score+"/5. Verify price and timing manually."});
  }
  lastSignal=signal;
}
run.addEventListener("click",async()=>{
  run.disabled=true;run.textContent="Analysing…";
  result.innerHTML='<div class="placeholder"><div class="pulse">✦</div><h3>Checking EUR/USD</h3><p>Loading one-minute candles and validating technical conditions…</p></div>';
  try{
    const res=await fetch("/api/signal",{cache:"no-store"});
    const body=await res.json();
    if(!res.ok)throw new Error(body.detail||"Signal service unavailable.");
    render(body);
  }catch(e){
    result.innerHTML='<div class="placeholder"><h3>Analysis unavailable</h3><p>'+e.message+'</p><p>Free data may be delayed or rate-limited. Please wait before retrying.</p></div>';
  }finally{run.disabled=false;run.innerHTML='Analyse EUR/USD <span>↗</span>';}
});
$("#notify").addEventListener("click",async()=>{
  if(!("Notification" in window)){alert("Notifications are not supported by this browser.");return;}
  const p=await Notification.requestPermission();
  alert(p==="granted"?"Browser notifications enabled. Keep the app open to receive alerts.":"Notification permission was not granted.");
});
if("serviceWorker" in navigator)window.addEventListener("load",()=>navigator.serviceWorker.register("/static/sw.js").catch(()=>{}));
