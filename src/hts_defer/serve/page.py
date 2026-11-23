"""Single-file demo page: no framework, no CDN. Server data is written with textContent only."""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>HTS classifier</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font-family:system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
textarea{width:100%;height:6rem;font:inherit;padding:.5rem;box-sizing:border-box}
button{font:inherit;padding:.5rem 1rem;margin-top:.5rem;cursor:pointer}
.badge{display:inline-block;padding:.3rem .8rem;border-radius:.3rem;font-weight:700;color:#fff}
.auto{background:#1b7f3b}.defer{background:#b45309}
#code{font:700 2rem monospace;margin:.5rem 0}
#err{color:#b00020}li{margin:.3rem 0}
</style></head><body>
<h1>HTS code classifier</h1>
<label for="desc">Product description</label>
<textarea id="desc" maxlength="2000" placeholder="e.g. wireless bluetooth earbuds with charging case"></textarea>
<button id="go">Classify</button>
<p id="err" role="alert"></p>
<div id="out" hidden>
<div id="code"></div><span id="badge" class="badge"></span>
<p id="meta"></p>
<h3>Top candidates</h3><ul id="cands"></ul>
<h3>Cited rulings</h3><ul id="rulings"></ul>
</div>
<script>
const $=id=>document.getElementById(id);
function fill(ul,items){ul.replaceChildren(...items.map(t=>{const li=document.createElement("li");li.textContent=t;return li;}));}
$("go").onclick=async()=>{
  $("err").textContent="";
  const description=$("desc").value.trim();
  if(!description){$("err").textContent="Enter a description.";return;}
  try{
    const r=await fetch("/classify",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({description})});
    if(!r.ok){throw new Error(r.status===422?"Description must be 1-2000 characters.":"Request failed ("+r.status+").");}
    const d=await r.json();
    $("code").textContent=d.code;
    const auto=d.decision==="auto";
    $("badge").textContent=auto?"AUTO-FILE":"SEND TO BROKER";
    $("badge").className="badge "+(auto?"auto":"defer");
    $("meta").textContent="Latency "+d.latency_ms.toFixed(1)+" ms";
    fill($("cands"),d.candidates.map(c=>c.hts10+"  "+(c.prob*100).toFixed(1)+"%"));
    fill($("rulings"),d.cited_rulings.map(c=>c.id+": "+c.description));
    $("out").hidden=false;
  }catch(e){$("err").textContent=e.message;$("out").hidden=true;}
};
</script></body></html>
"""
