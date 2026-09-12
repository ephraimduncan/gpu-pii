import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";

const [base = "http://127.0.0.1:4173", debugging = "http://127.0.0.1:9222", output = "reports/browser.json"] = process.argv.slice(2);
const version = await fetch(`${debugging}/json/version`).then(r => r.json());
const socket = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
let id = 0;
const pending = new Map();
socket.onmessage = ({ data }) => {
  const message = JSON.parse(String(data));
  const request = pending.get(message.id);
  if (!request) return;
  pending.delete(message.id);
  clearTimeout(request.timer);
  if (message.error) request.reject(new Error(JSON.stringify(message.error)));
  else request.resolve(message.result);
};
function command(method, params = {}, sessionId) {
  return new Promise((resolve, reject) => {
    const current = ++id;
    const timer = setTimeout(() => { pending.delete(current); reject(new Error(`Timeout: ${method}`)); }, 600_000);
    pending.set(current, { resolve, reject, timer });
    socket.send(JSON.stringify({ id: current, method, params, ...(sessionId ? { sessionId } : {}) }));
  });
}
const { targetId } = await command("Target.createTarget", { url: "about:blank" });
const { sessionId } = await command("Target.attachToTarget", { targetId, flatten: true });
async function evaluate(expression) {
  const result = await command("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
  if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
  return result.result.value;
}
try {
  await command("Page.enable", {}, sessionId);
  await command("Network.enable", {}, sessionId);
  await command("Network.setCacheDisabled", { cacheDisabled: true }, sessionId);
  const demoStarts = [];
  for (let run = 0; run < 5; run++) {
    await command("Network.clearBrowserCache", {}, sessionId);
    await command("Page.navigate", { url: `${base}/?startup=${run}` }, sessionId);
    demoStarts.push(await evaluate(`new Promise((resolve,reject)=>{
      const check=()=>{
        const error=document.querySelector('#error')?.textContent;
        if(error){observer.disconnect();reject(new Error(error))}
        else if(document.querySelector('#runtime')?.textContent.includes('FP32')){
          observer.disconnect();resolve(performance.now());
        }
      };
      const observer=new MutationObserver(check);
      observer.observe(document,{childList:true,subtree:true,characterData:true});
      check();
      setTimeout(()=>reject(new Error('Demo startup timed out')),30000);
    })`));
  }
  const sortedStarts = [...demoStarts].sort((a, b) => a - b);
  const demoStartup = {
    samples: demoStarts, median: sortedStarts[2], p95: sortedStarts[4],
    includes: "Navigation, HTML, CSS, JavaScript, worker, model fetch and verification, GPU setup, and ready message. HTTP cache cleared for each run; driver caches may remain warm.",
  };
  const navigationStart = performance.now();
  await command("Page.navigate", { url: `${base}/browser.html` }, sessionId);
  await evaluate(`new Promise((resolve,reject)=>{const until=Date.now()+30000;const timer=setInterval(()=>{if(globalThis.runBrowserChecks){clearInterval(timer);resolve(true)}else if(Date.now()>until){clearInterval(timer);reject(new Error('Harness did not load'))}},25)})`);
  const navigationMilliseconds = performance.now() - navigationStart;
  const checks = await evaluate("runBrowserChecks()");
  const benchmark = await evaluate("runBrowserBenchmark()");
  const resources = await evaluate("performance.getEntriesByType('resource').map(r=>({name:r.name,transferSize:r.transferSize,encodedBodySize:r.encodedBodySize,decodedBodySize:r.decodedBodySize,duration:r.duration}))");
  await evaluate(`(async()=>{const {createDetector}=await import('./lib/gpu-pii.js');globalThis.offlineDetector=await createDetector({modelUrl:'./model.json'});if(!offlineDetector.ok)throw new Error(offlineDetector.error.message)})()`);
  await command("Network.emulateNetworkConditions", { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 }, sessionId);
  const offline = await evaluate(`(async()=>{let fetchBlocked=false;try{await fetch('./model.json?offline='+Date.now(),{cache:'no-store'})}catch{fetchBlocked=true}const text='Offline email: offline@example.com';const prediction=await offlineDetector.value.detect(text);offlineDetector.value.dispose();if(!fetchBlocked||!prediction.ok||!prediction.value.some(s=>s.label==='EMAIL'&&text.slice(s.start,s.end)==='offline@example.com'))throw new Error('Offline inference check failed');return {fetchBlocked,prediction}})()`);
  await command("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 }, sessionId);
  const report = { measuredAt: new Date().toISOString(), browser: version.Browser, demoStartup, navigationMilliseconds, checks, benchmark, offline, resources };
  await mkdir(dirname(output), { recursive: true });
  await writeFile(output, JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify({ output, checks: checks.checks, offline: offline.fetchBlocked, runtime: checks.runtime, maxAbsoluteError: checks.maxAbsoluteError }));
} finally {
  await command("Target.closeTarget", { targetId });
  socket.close();
}
