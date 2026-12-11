// Corre el modelo fuera del hilo de la pantalla: recibe la foto y devuelve las detecciones con su máscara.
importScripts("ort/ort.wasm.min.js");

const TIPOS = 7, COEFICIENTES = 32, CONF_MINIMA = 0.05, NMS = 0.7, MAXIMO = 300;
const ARCHIVOS = { "modelo.onnx": 6553893, "ort/ort-wasm-simd-threaded.wasm": 11246032 };      // peso de cada descarga, para la barra de avance
let sesion = null, descargado = false;

async function descargar(url, avance) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("No se pudo descargar " + url);
  if (!r.body) return new Uint8Array(await r.arrayBuffer());
  const lector = r.body.getReader(), partes = [];
  let n = 0;
  for (;;) {
    const { done, value } = await lector.read();
    if (done) break;
    partes.push(value);
    n += value.length;
    avance(n);
  }
  const todo = new Uint8Array(n);
  let p = 0;
  for (const parte of partes) { todo.set(parte, p); p += parte.length; }
  return todo;
}

async function cargar(hilos) {
  const bajado = {}, total = Object.values(ARCHIVOS).reduce((x, y) => x + y);
  const [modelo, motor] = await Promise.all(Object.keys(ARCHIVOS).map((url) => descargar(url, (n) => {
    bajado[url] = n;
    postMessage({ tipo: "avance", fraccion: Math.min(1, Object.values(bajado).reduce((x, y) => x + y) / total) });
  })));
  descargado = true;
  postMessage({ tipo: "descargado" });
  ort.env.wasm.wasmPaths = new URL("ort/", self.location.href).href;
  ort.env.wasm.wasmBinary = motor.buffer;
  ort.env.wasm.numThreads = hilos;
  sesion = await ort.InferenceSession.create(modelo, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  postMessage({ tipo: "listo", hilos });
}

// Foto RGBA de w x h a tensor 1 x 3 x H x W, con relleno gris hasta un múltiplo de 32.
function aTensor(rgba, w, h) {
  const W = Math.ceil(w / 32) * 32, H = Math.ceil(h / 32) * 32;
  const arriba = Math.round((H - h) / 2 - 0.1), izq = Math.round((W - w) / 2 - 0.1);
  const datos = new Float32Array(3 * H * W).fill(114 / 255), plano = H * W;
  for (let y = 0; y < h; y++) {
    let o = (y + arriba) * W + izq, i = y * w * 4;
    for (let x = 0; x < w; x++, o++, i += 4) {
      datos[o] = rgba[i] / 255;
      datos[o + plano] = rgba[i + 1] / 255;
      datos[o + 2 * plano] = rgba[i + 2] / 255;
    }
  }
  return { tensor: new ort.Tensor("float32", datos, [1, 3, H, W]), W, H, arriba, izq };
}

function iouCajas(a, b) {
  const w = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)), h = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = w * h;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter + 1e-9);
}

// Se queda con la caja de mayor confianza entre las del mismo tipo que se parecen demasiado.
function suprimir(candidatas) {
  candidatas.sort((a, b) => b.conf - a.conf);
  const elegidas = [];
  for (const c of candidatas) {
    if (elegidas.length >= MAXIMO) break;
    if (!elegidas.some((e) => e.tipo === c.tipo && iouCajas(e, c) > NMS)) elegidas.push(c);
  }
  return elegidas;
}

// Tramos del contorno en cada celda, según qué esquinas caen dentro (arriba izq. 8, arriba der. 4, abajo der. 2, abajo izq. 1).
const TRAMOS = { 8: "TL", 4: "RT", 2: "BR", 1: "LB", 12: "RL", 6: "BT", 3: "LR", 9: "TB", 7: "LT", 11: "TR", 13: "RB", 14: "BL", 10: "TLBR", 5: "RTLB" };

// Contorno de la zona donde `valor` es positivo, como líneas cerradas, para dibujarlo nítido a cualquier tamaño.
function contorno(valor, x1, y1, x2, y2) {
  const paso = 2, nx = Math.ceil((x2 - x1) / paso) + 3, ny = Math.ceil((y2 - y1) / paso) + 3;
  const f = new Float32Array(nx * ny).fill(-1), sigue = new Map(), lineas = [];
  let mayor = null, mayorArea = 0;
  for (let j = 1; j < ny - 1; j++) {
    for (let i = 1; i < nx - 1; i++) f[j * nx + i] = valor(Math.min(x2, x1 + (i - 1) * paso), Math.min(y2, y1 + (j - 1) * paso)) || -1e-6;
  }
  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      const k = j * nx + i, tramos = TRAMOS[(f[k] > 0) * 8 + (f[k + 1] > 0) * 4 + (f[k + nx + 1] > 0) * 2 + (f[k + nx] > 0)];
      if (!tramos) continue;
      const lado = { T: 2 * k, R: 2 * (k + 1) + 1, B: 2 * (k + nx), L: 2 * k + 1 };
      for (let q = 0; q < tramos.length; q += 2) sigue.set(lado[tramos[q]], lado[tramos[q + 1]]);
    }
  }
  while (sigue.size) {
    const puntos = [];
    let e = sigue.keys().next().value, area = 0;
    while (sigue.has(e)) {
      const k = e >> 1, vertical = e & 1, u = f[k] / (f[k] - f[vertical ? k + nx : k + 1]);
      puntos.push(Math.min(x2, Math.max(x1, x1 + (k % nx - 1 + (vertical ? 0 : u)) * paso)), Math.min(y2, Math.max(y1, y1 + (Math.floor(k / nx) - 1 + (vertical ? u : 0)) * paso)));
      const siguiente = sigue.get(e);
      sigue.delete(e);
      e = siguiente;
    }
    for (let q = 0, n = puntos.length; q < n; q += 2) area += puntos[q] * puntos[(q + 3) % n] - puntos[(q + 2) % n] * puntos[q + 1];
    area = Math.abs(area);
    if (area > 60) lineas.push(Float32Array.from(puntos));      // descarta motas
    if (area > mayorArea) { mayor = puntos; mayorArea = area; }
  }
  return lineas.length || !mayor ? lineas : [Float32Array.from(mayor)];
}

async function analizar(id, rgba, w, h) {
  const inicio = performance.now();
  const { tensor, W, H, arriba, izq } = aTensor(rgba, w, h);
  const salida = await sesion.run({ [sesion.inputNames[0]]: tensor });
  const red = performance.now() - inicio;
  const det = salida[sesion.outputNames[0]], proto = salida[sesion.outputNames[1]];
  const n = det.dims[2], d = det.data, candidatas = [];
  for (let i = 0; i < n; i++) {
    let tipo = 0, conf = 0;
    for (let c = 0; c < TIPOS; c++) {
      const v = d[(4 + c) * n + i];
      if (v > conf) { conf = v; tipo = c; }
    }
    if (conf <= CONF_MINIMA) continue;
    const cx = d[i], cy = d[n + i], bw = d[2 * n + i], bh = d[3 * n + i];
    candidatas.push({ i, tipo, conf, x1: cx - bw / 2, y1: cy - bh / 2, x2: cx + bw / 2, y2: cy + bh / 2 });
  }
  const mh = proto.dims[2], mw = proto.dims[3], p = proto.data, plano = mh * mw;
  const ex = mw / W, ey = mh / H, resultado = [], transferir = [];
  for (const c of suprimir(candidatas)) {
    const logits = new Float32Array(plano);
    for (let k = 0; k < COEFICIENTES; k++) {
      const coef = d[(4 + TIPOS + k) * n + c.i], base = k * plano;
      for (let q = 0; q < plano; q++) logits[q] += coef * p[base + q];
    }
    const mascara = new Uint8Array(w * h);
    const x1 = Math.max(0, Math.round(c.x1) - izq), x2 = Math.min(w, Math.round(c.x2) - izq);
    const y1 = Math.max(0, Math.round(c.y1) - arriba), y2 = Math.min(h, Math.round(c.y2) - arriba);
    const valor = (x, y) => {       // respuesta del modelo en un punto de la foto, interpolada
      const fx = Math.min(mw - 1, Math.max(0, (x + izq) * ex - 0.5)), x0 = Math.floor(fx), xb = Math.min(mw - 1, x0 + 1), tx = fx - x0;
      const fy = Math.min(mh - 1, Math.max(0, (y + arriba) * ey - 0.5)), y0 = Math.floor(fy), yb = Math.min(mh - 1, y0 + 1), ty = fy - y0;
      return (logits[y0 * mw + x0] * (1 - tx) + logits[y0 * mw + xb] * tx) * (1 - ty) + (logits[yb * mw + x0] * (1 - tx) + logits[yb * mw + xb] * tx) * ty;
    };
    let area = 0;
    for (let y = y1; y < y2; y++) {
      for (let x = x1; x < x2; x++) if (valor(x + 0.5, y + 0.5) > 0) { mascara[y * w + x] = 1; area++; }
    }
    if (!area) continue;
    resultado.push({ tipo: c.tipo, conf: c.conf, caja: [x1, y1, x2, y2], area, mascara, contorno: contorno(valor, x1, y1, x2, y2) });
    transferir.push(mascara.buffer);
  }
  postMessage({ tipo: "resultado", id, w, h, detecciones: resultado, ms: Math.round(performance.now() - inicio), msRed: Math.round(red) }, transferir);
}

onmessage = async ({ data }) => {
  try {
    if (data.tipo === "cargar") await cargar(data.hilos);
    else await analizar(data.id, data.rgba, data.w, data.h);
  } catch (error) {
    postMessage({ tipo: "error", al: data.tipo, id: data.id, descarga: !descargado, mensaje: String(error && error.message || error) });
  }
};
