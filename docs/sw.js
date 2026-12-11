// Guarda la app para que abra al instante y sin internet, y agrega las cabeceras que permiten usar varios núcleos.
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

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url), clave = url.origin + url.pathname;
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE), guardada = await cache.match(clave);
    if (!guardada) {
      const r = await fetch(clave);
      if (r.ok) e.waitUntil(cache.put(clave, r.clone()));
      return conCabeceras(r);
    }
    // responde con lo guardado y, mientras tanto, trae la versión nueva para la próxima vez
    if (!PESADOS.test(clave)) e.waitUntil(fetch(clave, { cache: "no-cache" }).then((r) => r.ok && cache.put(clave, r)).catch(() => {}));
    return conCabeceras(guardada);
  })());
});
