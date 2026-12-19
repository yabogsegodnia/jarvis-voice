#!/usr/bin/env node
// Jarvis ↔ шлюз OpenClaw: один постоянный WebSocket вместо `openclaw agent` на каждый запрос.
// Экономит ~1.2 с запуска CLI и отдаёт ответ потоком (дельты текста), чтобы речь начиналась
// с первого предложения. Тот же путь, что у CLI с --model: локальный loopback, клиент
// gateway-client/backend с общим токеном шлюза (токен читается из конфига OpenClaw, не хранится здесь).
//
// Протокол — JSON-строки.
//   stdin:  {"op":"agent","id":"…","params":{…},"timeoutMs":N} | {"op":"abort","id":"…"}
//   stdout: {"ev":"status","connected":bool,"error"?} | {"ev":"accepted","id","runId"}
//           {"ev":"delta","id","delta","text"?} | {"ev":"tool","id","name","phase"}
//           {"ev":"final","id","res"} | {"ev":"error","id","message"}
import { readFileSync, realpathSync } from "node:fs";
import { dirname, join } from "node:path";
import { randomUUID } from "node:crypto";
import { createInterface } from "node:readline";

const HOME = process.env.HOME;
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\n");

function pkgDir() {
  if (process.env.OPENCLAW_PKG) return process.env.OPENCLAW_PKG;
  try {
    return dirname(realpathSync(join(HOME, ".npm-global/bin/openclaw")));
  } catch {
    return join(HOME, ".npm-global/lib/node_modules/openclaw");
  }
}

function gatewayTarget() {
  const cfgPath = process.env.OPENCLAW_CONFIG_PATH || join(HOME, ".openclaw/openclaw.json");
  const cfg = JSON.parse(readFileSync(cfgPath, "utf8"));
  const gw = cfg.gateway || {};
  const token = process.env.OPENCLAW_GATEWAY_TOKEN || gw.auth?.token;
  if (typeof token !== "string" || !token) throw new Error("gateway token is not a plain string in config");
  const url = process.env.JARVIS_GATEWAY_URL || `ws://127.0.0.1:${gw.port || 18789}`;
  return { url, token };
}

let GatewayClient;
try {
  ({ GatewayClient } = await import(join(pkgDir(), "dist/plugin-sdk/gateway-runtime.js")));
} catch (e) {
  send({ ev: "status", connected: false, fatal: true, error: `import: ${e.message}` });
  process.exit(2);
}

let target;
try {
  target = gatewayTarget();
} catch (e) {
  send({ ev: "status", connected: false, fatal: true, error: e.message });
  process.exit(2);
}

const runs = new Map(); // runId / idempotencyKey -> { id, sessionKey, runId }
let connected = false;
let readyWaiters = [];

const client = new GatewayClient({
  url: target.url,
  token: target.token,
  clientName: "gateway-client",
  mode: "backend",
  role: "operator",
  scopes: ["operator.admin"],
  deviceIdentity: null,
  minProtocol: 4,
  maxProtocol: 4,
  instanceId: randomUUID(),
  clientDisplayName: "jarvis-voice",
  onHelloOk: () => {
    connected = true;
    send({ ev: "status", connected: true });
    readyWaiters.splice(0).forEach((r) => r());
  },
  onConnectError: (e) => send({ ev: "status", connected: false, error: String(e?.message || e) }),
  onClose: (code, reason) => {
    if (connected) send({ ev: "status", connected: false, error: `close ${code} ${reason || ""}`.trim() });
    connected = false;
  },
  onEvent: (evt) => {
    if (evt.event !== "agent") return;
    const p = evt.payload || {};
    const run = runs.get(p.runId);
    if (!run) return;
    const d = p.data || {};
    if (p.stream === "assistant" && (typeof d.delta === "string" || typeof d.text === "string")) {
      send({ ev: "delta", id: run.id, delta: d.delta ?? "", ...(typeof d.text === "string" ? { text: d.text } : {}) });
    } else if (p.stream === "item" && d.kind === "tool") {
      send({ ev: "tool", id: run.id, name: d.name, phase: d.phase });
    }
  },
});
client.start();

function waitReady(ms) {
  if (connected) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error("gateway not connected")), ms);
    readyWaiters.push(() => { clearTimeout(t); resolve(); });
  });
}

async function runAgent(msg) {
  const id = msg.id;
  const params = { deliver: false, ...msg.params, idempotencyKey: id };
  const run = { id, sessionKey: params.sessionKey, runId: id };
  runs.set(id, run);
  try {
    await waitReady(3000);
    const res = await client.request("agent", params, {
      expectFinal: true,
      timeoutMs: msg.timeoutMs || 120000,
      onAccepted: (payload) => {
        if (payload?.runId && payload.runId !== id) {
          run.runId = payload.runId;
          runs.set(payload.runId, run);
        }
        send({ ev: "accepted", id, runId: run.runId });
      },
    });
    send({ ev: "final", id, res });
  } catch (e) {
    send({ ev: "error", id, message: String(e?.message || e), code: e?.code || e?.details?.code });
  } finally {
    runs.delete(id);
    runs.delete(run.runId);
  }
}

async function abortRun(msg) {
  const run = [...runs.values()].find((r) => r.id === msg.id);
  if (!run || !connected) return;
  try {
    await client.request("chat.abort", { sessionKey: run.sessionKey, runId: run.runId }, { timeoutMs: 5000 });
  } catch (e) {
    send({ ev: "abort-error", id: msg.id, message: String(e?.message || e) });
  }
}

createInterface({ input: process.stdin }).on("line", (line) => {
  let msg;
  try {
    msg = JSON.parse(line);
  } catch {
    return;
  }
  if (msg.op === "agent") runAgent(msg);
  else if (msg.op === "abort") abortRun(msg);
}).on("close", () => process.exit(0));
