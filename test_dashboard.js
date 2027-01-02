// Run with node test_dashboard.js. Exercise the embedded script without a server.
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const vm = require("node:vm");
const script = execFileSync(process.env.PYTHON || "python3", ["-c",
  'import dashboard; print(dashboard.PAGE.split("<script>")[1].split("</script>")[0])'
], {encoding:"utf8",cwd:__dirname}).split("\nrefresh();")[0];
const nodes = new Map();
const urls = [], sent = [];
const context = vm.createContext({
  document: {getElementById(id) {
    if (!nodes.has(id)) nodes.set(id,{scrollIntoView() {}, classList:{remove(){},toggle(){}}});
    return nodes.get(id);
  }},
  confirm: () => true, prompt: () => "1",
  fetch: async (url, opts) => {
    urls.push(url);
    if (url === "/api/label") sent.push(JSON.parse(opts.body));
    return {json:async () => ({error:"offline"})};
  }
});
vm.runInContext(script,context);
(async () => {
  await vm.runInContext("refresh()",context);
  assert.deepEqual(urls,["/api/state","/api/temp_state","/api/equipment_state","/api/flow_state"]);
  await vm.runInContext(`
    (async () => {
      toast = () => {};
      loadRaw = () => {};
      STATE = {anomalies:["L24","L23","L26"].map(name => ({
        id:"LER-VALCCG:D05_"+name+":PRES-Strg-WB", record:"VALCCG:D05_"+name+":PRES",
        ring:"LER", section:"D05", period:"Storage", beam_mode:"WB",
        abort_time:"2026-01-01 11:00:00", row_id:name, severity:"warning", count:3, max_count:8
      }))};
      for (const a of STATE.anomalies) {
        select(a.id);
        if (!document.getElementById("detail-host").innerHTML.includes(a.record)) throw Error(a.record);
        await saveLabel("Abnormal");
      }
    })()`,context);
  assert.deepEqual(sent.map(a=>a.record),["L24","L23","L26"].map(n=>"VALCCG:D05_"+n+":PRES"));
  assert.ok(sent.every(a=>a.cause_no===1));
  console.log("PASS: independent refresh, three card selections and label payloads");
})().catch(err=>{console.error(err); process.exitCode=1;});
