import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";

const [base = "http://127.0.0.1:4173", debugging = "http://127.0.0.1:9222", output = "reports/browser.json", corpusPath] = process.argv.slice(2);
let corpus = null;
let localOrigin = null;
if (corpusPath) {
  const baseUrl = new URL(base);
  const debuggingUrl = new URL(debugging);
  if (!["http:", "https:"].includes(baseUrl.protocol) || !["http:", "https:"].includes(debuggingUrl.protocol)
    || !isLoopback(baseUrl) || !isLoopback(debuggingUrl)) throw new Error("Corpus mode requires loopback HTTP BASE and CDP URLs");
  localOrigin = baseUrl.origin;
  corpus = JSON.parse(await readFile(corpusPath, "utf8"));
  if (!Array.isArray(corpus.cases)) throw new Error("Invalid browser corpus");
}
const version = await fetch(`${debugging}/json/version`).then(r => r.json());
const socketUrl = new URL(version.webSocketDebuggerUrl);
if (corpus && (!["ws:", "wss:"].includes(socketUrl.protocol) || !isLoopback(socketUrl))) {
  throw new Error("Corpus mode requires a loopback CDP WebSocket URL");
}
const socket = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
let id = 0;
const pending = new Map();
let sessionId;
let blockedOrigin = null;
let requestError = null;
const networkRequests = new Set();
const interceptedSessions = new Set();
const blockedUrls = {
  urlPatterns: [
    { urlPattern: `${localOrigin}/*`, block: false },
    { urlPattern: "data:*", block: false },
    { urlPattern: "blob:*", block: false },
  ],
  urls: ["*"],
};
socket.onmessage = ({ data }) => {
  const message = JSON.parse(String(data));
  if (message.method === "Target.attachedToTarget" && interceptedSessions.has(message.sessionId)) {
    const childSessionId = message.params.sessionId;
    interceptedSessions.add(childSessionId);
    const request = Promise.all([
      command("Network.enable", {}, childSessionId),
      command("Network.setBlockedURLs", blockedUrls, childSessionId),
      command("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, childSessionId),
    ]).then(() => command("Runtime.runIfWaitingForDebugger", {}, childSessionId))
      .catch(error => { requestError ??= error; });
    networkRequests.add(request);
    void request.finally(() => networkRequests.delete(request));
    return;
  }
  if (message.method === "Network.requestWillBeSent" && interceptedSessions.has(message.sessionId)) {
    const url = new URL(message.params.request.url);
    const allowed = url.protocol === "data:" || url.protocol === "blob:" || url.origin === localOrigin;
    if (!allowed) blockedOrigin ??= url.origin;
    return;
  }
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
({ sessionId } = await command("Target.attachToTarget", { targetId, flatten: true }));
async function evaluate(expression) {
  const result = await command("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
  if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
  return result.result.value;
}
try {
  await command("Page.enable", {}, sessionId);
  await command("Network.enable", {}, sessionId);
  await command("Network.setCacheDisabled", { cacheDisabled: true }, sessionId);
  if (corpus) {
    interceptedSessions.add(sessionId);
    await command("Network.setBlockedURLs", blockedUrls, sessionId);
    await command("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, sessionId);
  }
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
  let corpusParity;
  if (corpus) {
    if (corpus.artifact !== checks.artifact) throw new Error("Browser corpus artifact does not match browser checks");
    if (checks.runtime?.adapter?.fallback !== false || benchmark.runtime?.adapter?.fallback !== false) {
      throw new Error("Corpus mode requires hardware WebGPU");
    }
    while (networkRequests.size > 0) await Promise.all([...networkRequests]);
    if (requestError) throw requestError;
    if (blockedOrigin) throw new Error(`External browser request blocked: ${blockedOrigin}`);
    try {
      const fallback = await evaluate(`(async()=>{const {createDetector}=await import('./lib/gpu-pii.js');const loaded=await createDetector({modelUrl:'./model.json'});if(!loaded.ok)throw new Error(loaded.error.message);globalThis.corpusDetector=loaded.value;return loaded.value.info.adapter.fallback})()`);
      if (fallback !== false) throw new Error("Corpus mode requires hardware WebGPU");
      const root = await command("Runtime.evaluate", { expression: "globalThis" }, sessionId);
      for (let start = 0; start < corpus.cases.length; start += 32) {
        const batch = corpus.cases.slice(start, start + 32);
        const result = await command("Runtime.callFunctionOn", {
          objectId: root.result.objectId,
          functionDeclaration: `async function(batch){
            const comparisons=[];
            for(const item of batch){
              const result=await this.corpusDetector.detect(item.text);
              const matched=result.ok&&result.value.length===item.spans.length&&result.value.every((span,index)=>{
                const expected=item.spans[index];
                return span.start===expected.start&&span.end===expected.end&&span.label===expected.label;
              });
              comparisons.push(result.ok?{matched}:{matched:false,error:result.error.code});
            }
            return comparisons;
          }`,
          arguments: [{ value: batch }],
          awaitPromise: true,
          returnByValue: true,
        }, sessionId);
        if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
        const mismatch = result.result.value.findIndex(({ matched }) => !matched);
        if (mismatch !== -1) {
          const error = result.result.value[mismatch].error;
          throw new Error(`Corpus mismatch at index ${start + mismatch}${error ? ` (${error})` : ""}`);
        }
      }
      corpusParity = { documents: corpus.cases.length, artifact: corpus.artifact, matched: true };
    } finally {
      await evaluate("(()=>{globalThis.corpusDetector?.dispose();delete globalThis.corpusDetector})()");
    }
    while (networkRequests.size > 0) await Promise.all([...networkRequests]);
    if (requestError) throw requestError;
    if (blockedOrigin) throw new Error(`External browser request blocked: ${blockedOrigin}`);
  }
  await evaluate(`(async()=>{const {createDetector}=await import('./lib/gpu-pii.js');globalThis.offlineDetector=await createDetector({modelUrl:'./model.json'});if(!offlineDetector.ok)throw new Error(offlineDetector.error.message)})()`);
  await command("Network.emulateNetworkConditions", { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 }, sessionId);
  const offline = await evaluate(`(async()=>{let fetchBlocked=false;try{await fetch('./model.json?offline=1',{cache:'no-store'})}catch{fetchBlocked=true}const text='Offline email: offline@example.com';const prediction=await offlineDetector.value.detect(text);offlineDetector.value.dispose();if(!fetchBlocked||!prediction.ok||!prediction.value.some(s=>s.label==='EMAIL'&&text.slice(s.start,s.end)==='offline@example.com'))throw new Error('Offline inference check failed');return {fetchBlocked,prediction}})()`);
  await command("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 }, sessionId);
  await command("Page.navigate", { url: `${base}/consumer.html` }, sessionId);
  const button = await evaluate(`new Promise((resolve,reject)=>{
    const until=Date.now()+30000;
    const timer=setInterval(()=>{
      const button=document.querySelector('#run');
      if(button&&!button.disabled){
        clearInterval(timer);
        const bounds=button.getBoundingClientRect();
        resolve({x:bounds.x+bounds.width/2,y:bounds.y+bounds.height/2});
      }else if(Date.now()>until){
        clearInterval(timer);reject(new Error('Consumer did not load'));
      }
    },25);
  })`);
  await command("Input.dispatchMouseEvent", { type: "mousePressed", ...button, button: "left", clickCount: 1 }, sessionId);
  await command("Input.dispatchMouseEvent", { type: "mouseReleased", ...button, button: "left", clickCount: 1 }, sessionId);
  const consumer = await evaluate(`new Promise((resolve,reject)=>{
    const until=Date.now()+30000;
    const timer=setInterval(()=>{
      const output=document.querySelector('#output')?.textContent;
      if(!document.querySelector('#run')?.disabled&&output?.startsWith('{')){
        clearInterval(timer);
        const result=JSON.parse(output);
        if(!result.ok||result.value.length!==1||result.value[0].label!=='EMAIL'
          ||result.value[0].start!==7||result.value[0].end!==27){
          reject(new Error('Built consumer returned incorrect spans: '+output));
        }else resolve(result);
      }else if(Date.now()>until){
        clearInterval(timer);reject(new Error('Consumer inference timed out'));
      }
    },25);
  })`);
  if (corpus) {
    while (networkRequests.size > 0) await Promise.all([...networkRequests]);
    if (requestError) throw requestError;
    if (blockedOrigin) throw new Error(`External browser request blocked: ${blockedOrigin}`);
  }
  const report = { measuredAt: new Date().toISOString(), browser: version.Browser, demoStartup, navigationMilliseconds, checks, benchmark, ...(corpusParity ? { corpusParity } : {}), offline, consumer, resources };
  await mkdir(dirname(output), { recursive: true });
  await writeFile(output, JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify({ output, checks: checks.checks, offline: offline.fetchBlocked, runtime: checks.runtime, maxAbsoluteError: checks.maxAbsoluteError }));
} finally {
  await command("Target.closeTarget", { targetId });
  socket.close();
}

function isLoopback(url) {
  const host = url.hostname.toLowerCase();
  return host === "localhost" || host === "localhost." || host === "[::1]" || /^127(?:\.\d+){3}$/.test(host);
}
