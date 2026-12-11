// Guarda la app para que abra sin internet y agrega las cabeceras que permiten usar varios núcleos.
const CACHE = "peritaje-3";      // si cambia modelo.onnx hay que subir este número
const PESADOS = /\.(onnx|wasm)$/;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k !== CACHE) await caches.delete(k);
  await self.clients.claim();
})()));

function conCabeceras(r) {
  const h = new Headers(r.headers);
  h.set("Cross-Origin-Opener-Policy", "same-origin");
  h.set("Cross-Origin-Embedder-Policy", "require-corp");
  return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
}

let sinRedHasta = 0;      // si la red no responde, se deja de insistir por un rato

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url), clave = url.origin + url.pathname;
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE), guardada = await cache.match(clave);
    if (guardada && (PESADOS.test(clave) || Date.now() < sinRedHasta)) return conCabeceras(guardada);
    const pedido = fetch(clave, guardada ? { cache: "no-cache" } : {});
    e.waitUntil(pedido.then((r) => { if (r.ok) return cache.put(clave, r.clone()); }).catch(() => {}));
    if (!guardada) return conCabeceras(await pedido);
    // con internet, la última versión; si no hay o tarda más de 2.5 segundos, la guardada
    const r = await Promise.race([pedido.catch(() => null), new Promise((listo) => setTimeout(listo, 2500))]);
    if (r && r.ok) return conCabeceras(r);
    sinRedHasta = Date.now() + 30000;
    return conCabeceras(guardada);
  })());
});
