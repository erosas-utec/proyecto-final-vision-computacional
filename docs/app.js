"use strict";
const TIPOS = ["faro roto", "pieza faltante", "abolladura", "desgarro", "perforación", "rayadura", "vidrio roto"];
const COLORES = [[120, 240, 150], [196, 140, 255], [255, 196, 61], [255, 99, 99], [255, 140, 40], [0, 225, 255], [96, 165, 255]];
const LADO = 640, NITIDEZ = 2;      // lado mayor con que se analiza y cuánto más grande se dibuja
const SALE = "cubic-bezier(.16,1,.3,1)", CORTE = "cubic-bezier(.76,0,.18,1)";
const quieto = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (id) => document.getElementById(id), $$ = (s) => [...document.querySelectorAll(s)];
const pausa = (ms) => new Promise((r) => setTimeout(r, ms));

let trabajador = null, listo = false, pendiente = null, actual = null, vista = "dano", foco = -1, cuenta = 0, turno = 0, nucleos = 1, fallido = false, volviendo = false;

// ---------------------------------------------------------------- animación de inicio
function intro() {
  const animaciones = [];
  const anima = (el, cuadros, duration, delay, easing = SALE, fill = "both") => {
    const a = el.animate(cuadros, { duration, delay, easing, fill });
    animaciones.push(a);
    return a;
  };
  let terminar;
  const fin = new Promise((r) => (terminar = r));
  if (quieto) {
    for (const el of [...$$("#nombre span"), ...$$("#intro img")]) anima(el, { opacity: [0, 1] }, 300, 0);
    setTimeout(terminar, 1200);
    return fin;
  }

  // 1. las cuatro caras del logo de UTEC se juntan y después se abren
  $$(".cara").forEach((c, k) => {
    const [x, y] = c.dataset.de.split(" ").map(Number);
    anima(c, { opacity: [0, 1], transform: ["translate(" + 3.4 * x + "px," + 3.4 * y + "px)", "none"], filter: ["blur(10px)", "blur(0)"] }, 950, 120 + 70 * k);
    anima(c, { opacity: [1, 0], transform: ["none", "translate(" + 8 * x + "px," + 6.5 * y + "px) scale(.32)"] }, 700, 1250, CORTE, "forwards");
  });
  // 2. quedan las esquinas del visor
  $$("#visor path").forEach((v) => anima(v, { opacity: [0, 1], transform: ["scale(.35)", "none"] }, 900, 1500));
  // 3. un punto de luz dibuja el auto
  const trazos = $$(".trazo").map((p, k) => {
    const largo = p.getTotalLength();
    p.style.strokeDasharray = largo;
    const a = anima(p, [{ strokeDashoffset: largo, opacity: 0 }, { opacity: 1, offset: .02 }, { strokeDashoffset: 0, opacity: 1 }], k ? 750 : 1150, k ? 1850 + 55 * k : 1500, "cubic-bezier(.55,0,.15,1)");
    return { p, a, largo };
  });
  const punta = $("punta");
  anima(punta, { opacity: [0, 1, 1, 0] }, 1250, 1480, "linear");
  (function seguir() {
    const avance = trazos[0].a.effect.getComputedTiming().progress;
    if (avance !== null) {
      const q = trazos[0].p.getPointAtLength(avance * trazos[0].largo);
      punta.setAttribute("cx", q.x);
      punta.setAttribute("cy", q.y);
    }
    if (document.documentElement.dataset.fase === "intro") requestAnimationFrame(seguir);
  })();
  // 4. un haz lo recorre y encuentra el golpe
  anima($("luz"), { opacity: [1, 1], transform: ["none", "translateX(540px)"] }, 1000, 2350, "cubic-bezier(.45,0,.35,1)");
  anima($("golpe"), { opacity: [0, 1], transform: ["scale(.6)", "none"] }, 700, 2800);
  anima($("aviso"), { opacity: [0, 1], transform: ["translateY(6px)", "none"] }, 700, 2950);
  // 5. el nombre
  $$("#nombre span").forEach((n, k) => anima(n, { opacity: [0, 1], transform: ["translateY(.5em)", "none"], filter: ["blur(6px)", "blur(0)"] }, 900, 2300 + 110 * k));
  anima(document.querySelector("#intro img"), { opacity: [0, 1] }, 900, 1700);

  const reloj = setTimeout(terminar, 3750);
  $("intro").addEventListener("pointerdown", () => { clearTimeout(reloj); terminar(); }, { once: true });
  return fin;
}

async function aCasa() {
  const capa = $("intro");
  if (innerWidth < 900) seda.ir(1, .8, .86); else seda.ir(1, .34, .76);
  document.documentElement.style.setProperty("--espera", quieto ? "0ms" : "420ms");
  document.documentElement.dataset.fase = "casa";
  await capa.animate({ opacity: [1, 0], transform: ["none", "translateY(-34px)"] }, { duration: quieto ? 10 : 480, easing: CORTE, fill: "forwards" }).finished;
  capa.remove();
}

// ---------------------------------------------------------------- arranque
async function aislar() {
  if (!("serviceWorker" in navigator) || !self.isSecureContext) return;
  const registro = navigator.serviceWorker.register("sw.js").catch(() => {});
  if (self.crossOriginIsolated || sessionStorage.getItem("recargada") || navigator.serviceWorker.controller) return;
  // primera visita: recarga una vez para poder usar varios núcleos
  const tomado = new Promise((r) => navigator.serviceWorker.addEventListener("controllerchange", () => r(true), { once: true }));
  await registro;
  if (navigator.serviceWorker.controller || await Promise.race([tomado, pausa(4000)])) {
    sessionStorage.setItem("recargada", "1");
    seda.guardar();
    addEventListener("pageshow", (e) => { if (e.persisted) location.reload(); });      // por si el navegador vuelve a mostrar esta copia
    location.replace(location.href);      // y no reload(): así el botón atrás no regresa a esta copia sin núcleos
    await new Promise(() => {});
  }
}

// Abre el modelo con varios núcleos. Si se corta la descarga, insiste; si el equipo no puede con varios, prueba con uno.
function arrancarModelo(hilos, intento = 0) {
  let reloj = 0;
  fallido = false;
  const propio = trabajador = new Worker("trabajador.js");
  const rendirse = (mensaje, descarga) => {
    if (propio !== trabajador || listo || fallido) return;
    clearTimeout(reloj);
    propio.terminate();
    if (descarga && intento < 4) {
      avisar("Se cortó la conexión. Reintentando");
      setTimeout(() => arrancarModelo(hilos, intento + 1), 1500 * 2 ** intento);
    } else if (!descarga && hilos > 1) arrancarModelo(1);
    else {
      fallido = true;
      avisar(descarga ? "No hay conexión para descargar el modelo" : "No se pudo abrir el modelo (" + mensaje + ")");
    }
  };
  propio.onmessage = ({ data }) => {
    if (data.tipo === "avance") {
      $("carga").style.setProperty("--p", data.fraccion);
      avisar("Preparando el modelo " + Math.round(100 * data.fraccion) + " %");
    } else if (data.tipo === "descargado") {
      avisar("Preparando el modelo");
      reloj = hilos > 1 ? setTimeout(() => rendirse("tardó demasiado"), 15000) : 0;
    } else if (data.tipo === "listo") {
      clearTimeout(reloj);
      listo = true;
      $("carga").hidden = true;
      document.documentElement.dataset.hilos = data.hilos;
      if (pendiente) analizar(pendiente);
    } else if (data.tipo === "resultado") mostrar(data);
    else if (data.al === "cargar") rendirse(data.mensaje, data.descarga);
    else if (actual && actual.id === data.id) $("estado").textContent = "No se pudo analizar esta foto";
  };
  propio.onerror = (e) => rendirse(e.message, true);
  propio.postMessage({ tipo: "cargar", hilos });
}

function avisar(texto) {
  $("carga").hidden = false;
  $("carga").querySelector("span").textContent = texto;
  if (pendiente) $("estado").textContent = texto;
}

// ---------------------------------------------------------------- foto
function cargarImagen(url) {
  return new Promise((ok, mal) => {
    const im = new Image();
    im.onload = () => ok(im);
    im.onerror = () => mal(new Error("No se pudo abrir la foto"));
    im.src = url;
  });
}

// Lleva la foto al tamaño pedido, de mitad en mitad para no perder detalle de golpe.
function reducir(im, w, h, leer) {
  let origen = im, aw = im.naturalWidth, ah = im.naturalHeight;
  const pasar = (pw, ph, opciones) => {
    const c = document.createElement("canvas");
    c.width = pw; c.height = ph;
    const x = c.getContext("2d", opciones);
    x.imageSmoothingQuality = "high";
    x.fillStyle = "#fff";
    x.fillRect(0, 0, pw, ph);
    x.drawImage(origen, 0, 0, pw, ph);
    soltar(origen);
    return c;
  };
  while (aw > 2 * w) {
    aw = Math.max(w, Math.round(aw / 2)); ah = Math.max(h, Math.round(ah / 2));
    origen = pasar(aw, ah);
  }
  return pasar(w, h, { willReadFrequently: !!leer });
}

// Libera la memoria de los lienzos que ya no se usan (en iPhone es poca).
function soltar(...lienzos) { for (const l of lienzos) if (l instanceof HTMLCanvasElement) l.width = l.height = 0; }

// Cambia la pantalla y lleva la foto, con movimiento, desde donde estaba hasta su nuevo lugar.
function mover(desde, hacer) {
  const a = desde && desde.getBoundingClientRect();
  hacer();
  scrollTo(0, 0);
  if (quieto || !a || !a.width) return;
  const marco = document.querySelector(".marco"), b = marco.getBoundingClientRect();
  marco.animate([{ transformOrigin: "0 0", transform: "translate(" + (a.left - b.left) + "px," + (a.top - b.top) + "px) scale(" + a.width / b.width + "," + a.height / b.height + ")" },
    { transformOrigin: "0 0", transform: "none" }], { duration: 700, easing: SALE });
}

function cambiarFase(fase, desde, hacer) {
  mover(desde, () => {
    document.documentElement.dataset.fase = fase;
    $("casa").hidden = fase !== "casa";
    $("foto").hidden = fase !== "foto";
    hacer();
  });
  if (fase === "casa") seda.andar(); else seda.parar();
}

async function abrir(url, ejemplo, miniatura) {
  const mio = ++turno;      // si se eligen dos fotos seguidas, vale la última
  let im;
  try { im = await cargarImagen(url); } catch (e) { if (mio === turno) alert(e.message + ". Usa una foto JPG o PNG."); return; }
  if (mio !== turno) return;
  const iw = im.naturalWidth, ih = im.naturalHeight, escala = LADO / Math.max(iw, ih);
  const w = Math.max(1, Math.round(iw * escala)), h = Math.max(1, Math.round(ih * escala));
  const mayor = miniatura ? NITIDEZ : Math.min(NITIDEZ, Math.max(1, 1 / escala));
  if (!actual) history.pushState({ foto: true }, "");      // así el botón atrás del celular vuelve a la portada
  actual = { id: ++cuenta, w, h, ejemplo, miniatura, foto: reducir(im, Math.round(w * mayor), Math.round(h * mayor)), chica: reducir(im, w, h, true), detecciones: null, inicio: performance.now() };
  if (url.startsWith("blob:")) URL.revokeObjectURL(url);
  cambiarFase("foto", miniatura, () => {
    $("ficha").hidden = true;
    $("foto").classList.add("escaneando");
    $("foto").style.setProperty("--ar", w / h);
    $("estado").textContent = listo ? "Analizando" : $("carga").querySelector("span").textContent;
    $("lienzo").width = actual.foto.width;
    $("lienzo").height = actual.foto.height;
    $("lienzo").getContext("2d").drawImage(actual.foto, 0, 0);
    $("halo").getContext("2d").drawImage(actual.chica, 0, 0, 32, 32);
  });
  if (listo) analizar(actual); else pendiente = actual;
  if (fallido) arrancarModelo(nucleos);
}

function analizar(caso) {
  pendiente = null;
  $("estado").textContent = "Analizando";
  const datos = caso.chica.getContext("2d").getImageData(0, 0, caso.w, caso.h);
  trabajador.postMessage({ tipo: "analizar", id: caso.id, rgba: datos.data, w: caso.w, h: caso.h }, [datos.data.buffer]);
}

// ---------------------------------------------------------------- resultado
function mascaraReal(caso) {
  const c = document.createElement("canvas");
  c.width = caso.w; c.height = caso.h;
  const x = c.getContext("2d", { willReadFrequently: true }), m = new Uint8Array(caso.w * caso.h);
  for (const r of caso.ejemplo.regiones) {
    x.clearRect(0, 0, caso.w, caso.h);
    x.beginPath();
    r.puntos.forEach(([px, py], k) => (k ? x.lineTo(px * caso.w, py * caso.h) : x.moveTo(px * caso.w, py * caso.h)));
    x.closePath();
    x.fill("evenodd");
    const d = x.getImageData(0, 0, caso.w, caso.h).data;
    for (let i = 0; i < m.length; i++) if (d[4 * i + 3] > 127) m[i] = 1;
  }
  return m;
}

async function mostrar(r) {
  const caso = actual;
  if (!caso || caso.id !== r.id) return;      // la persona ya está en otra foto
  const minimo = quieto ? 0 : 1500;      // deja ver al menos una pasada del escáner
  await pausa(Math.max(0, minimo - (performance.now() - caso.inicio)));
  if (caso !== actual) return;
  caso.detecciones = r.detecciones;
  caso.ms = r.ms;
  for (const d of r.detecciones) d.figura = trazar(d.contorno);
  if (caso.ejemplo) {
    caso.real = mascaraReal(caso);
    caso.figuraReal = trazar(caso.ejemplo.regiones.map((g) => g.puntos.flatMap(([x, y]) => [x * caso.w, y * caso.h])));
  }
  vista = "dano";
  foco = -1;
  mover(document.querySelector(".marco"), () => {
    document.querySelector('[data-vista="real"]').hidden = !caso.ejemplo;
    $("vistas").style.setProperty("--de", caso.ejemplo ? 3 : 2);
    $("foto").classList.remove("escaneando");
    $("ficha").hidden = false;
    $("ficha").scrollTop = 0;
    pintar();
    if (!quieto) dibujar(0);
  });
  if (navigator.vibrate) navigator.vibrate(12);
  if (!quieto) revelar(caso);
}

// Barre la foto de izquierda a derecha y va descubriendo los daños mientras sube el porcentaje.
function revelar(caso) {
  const inicio = performance.now(), dura = 1150;
  (function paso(ahora) {
    if (caso !== actual) return;
    const t = Math.min(1, Math.max(0, (ahora - inicio) / dura)), e = 1 - Math.pow(1 - t, 3);
    dibujar(e);
    const n = $("frase").querySelector("b");
    if (n && n.dataset.valor) n.textContent = (n.dataset.valor * e).toFixed(1) + " %";
    if (t < 1) requestAnimationFrame(paso);
  })(inicio);
}

// Pasa líneas cerradas, en píxeles de la foto analizada, a una figura del tamaño del lienzo.
function trazar(lineas) {
  const e = $("lienzo").width / actual.w, p = new Path2D();
  for (const l of lineas) {
    for (let i = 0; i < l.length; i += 2) p[i ? "lineTo" : "moveTo"](e * l[i], e * l[i + 1]);
    p.closePath();
  }
  return p;
}

// Calcula el área y el IoU de los daños elegidos, arma las figuras y actualiza los textos.
function pintar() {
  const { w, h, detecciones, real } = actual, tau = Number($("tau").value);
  const elegidas = detecciones.filter((d) => d.conf >= tau - 1e-9), union = new Uint8Array(w * h);
  for (const d of elegidas) for (let i = 0; i < union.length; i++) if (d.mascara[i]) union[i] = 1;
  const porcentaje = (m) => (100 * m.reduce((a, b) => a + b, 0) / (w * h)).toFixed(1);
  if (foco >= elegidas.length) foco = -1;
  actual.elegidas = elegidas;

  if (vista === "real") actual.figuras = [{ p: actual.figuraReal, color: "rgb(52,225,104)" }];
  else if (vista === "dano") actual.figuras = elegidas.map((d, k) => ({ p: d.figura, color: "rgb(" + COLORES[d.tipo] + ")", tenue: foco >= 0 && k !== foco })).reverse();
  else actual.figuras = [];
  actual.sombra = null;
  if (vista === "dano" && foco >= 0) {
    actual.sombra = new Path2D(elegidas[foco].figura);
    actual.sombra.rect(0, 0, $("lienzo").width, $("lienzo").height);
  }
  const capa = actual.capa || (actual.capa = document.createElement("canvas"));
  capa.width = $("lienzo").width; capa.height = $("lienzo").height;
  const x = capa.getContext("2d");
  for (const f of actual.figuras) if (!f.tenue) { x.fillStyle = f.color; x.fill(f.p, "evenodd"); }
  dibujar(1);

  const area = porcentaje(union);
  let frase = "<b data-valor=" + area + ">" + area + " %</b> de la foto está dañada";
  if (vista === "real") frase = "<b>" + porcentaje(real) + " %</b> de la foto es daño anotado";
  else if (!elegidas.length) frase = "No marca ningún daño<small>Eso no asegura que el auto esté sano.</small>";
  if (real) {
    let comun = 0, total = 0;
    for (let i = 0; i < union.length; i++) { comun += union[i] & real[i]; total += union[i] | real[i]; }
    actual.iou = total ? comun / total : 1;
    frase += "<small>Coincidencia con lo anotado a mano (IoU): <b>" + actual.iou.toFixed(2) + "</b></small>";
  }
  $("frase").innerHTML = frase;
  $("tauValor").textContent = tau.toFixed(2);
  $("tau").style.setProperty("--v", (tau - .05) / .6);
  $("danos").hidden = !elegidas.length;
  $("lista").classList.toggle("enfocada", foco >= 0);
  $("lista").replaceChildren(...elegidas.map((d, k) => {
    const li = document.createElement("li"), b = document.createElement("button");
    b.style.setProperty("--c", "rgb(" + COLORES[d.tipo] + ")");
    b.style.setProperty("--v", d.conf);
    b.setAttribute("aria-pressed", k === foco);
    b.innerHTML = "<i></i><strong>" + TIPOS[d.tipo][0].toUpperCase() + TIPOS[d.tipo].slice(1) + "</strong><small>" + (100 * d.area / (w * h)).toFixed(1) + " % de la foto</small><span>" + d.conf.toFixed(2) + "</span>";
    b.addEventListener("click", () => enfocar(k));
    li.append(b);
    return li;
  }));
  $("tiempo").textContent = "Analizada en " + (actual.ms / 1000).toFixed(1) + " s en este equipo";
  const visibles = $$("#vistas button").filter((b) => !b.hidden);
  visibles.forEach((b) => { b.classList.toggle("activa", b.dataset.vista === vista); b.setAttribute("aria-pressed", b.dataset.vista === vista); });
  $("vistas").style.setProperty("--va", visibles.findIndex((b) => b.dataset.vista === vista));
}

function enfocar(k) {
  foco = foco === k ? -1 : k;
  vista = "dano";
  pintar();
}

function dibujar(avance) {
  const l = $("lienzo"), x = l.getContext("2d");
  x.drawImage(actual.foto, 0, 0, l.width, l.height);
  x.save();
  x.beginPath();
  x.rect(0, 0, l.width * avance, l.height);
  x.clip();
  if (actual.sombra) { x.fillStyle = "rgba(20,17,18,.62)"; x.fill(actual.sombra, "evenodd"); }
  x.globalAlpha = actual.sombra ? .22 : .42;
  x.drawImage(actual.capa, 0, 0);
  x.lineWidth = (innerWidth < 900 ? 2 : 3) * l.width / (l.clientWidth || l.width);
  x.lineJoin = "round";
  for (const f of actual.figuras) { x.globalAlpha = f.tenue ? .3 : 1; x.strokeStyle = f.color; x.stroke(f.p); }
  x.restore();
  if (avance > 0 && avance < 1) {
    const b = l.width * avance, g = x.createLinearGradient(b - l.width * .22, 0, b, 0);
    g.addColorStop(0, "rgba(0,225,255,0)");
    g.addColorStop(.9, "rgba(0,225,255,.28)");
    g.addColorStop(1, "rgba(235,253,255,.95)");
    x.globalAlpha = Math.min(1, 3.2 * (1 - avance));
    x.fillStyle = g;
    x.fillRect(b - l.width * .22, 0, l.width * .22, l.height);
    x.globalAlpha = 1;
  }
}

function volver() {
  if (!actual || volviendo) return;
  volviendo = true;
  history.back();
}

function cerrarFoto() {
  volviendo = false;
  if (!actual) return;
  const mini = actual.miniatura;
  soltar(actual.foto, actual.chica, actual.capa);
  actual = pendiente = null;
  $("tau").value = .1;
  document.documentElement.style.setProperty("--espera", "0ms");
  cambiarFase("casa", null, () => { if (mini) $("ejemplos").scrollLeft = mini.parentElement.offsetLeft - 24; });
}

// ---------------------------------------------------------------- eventos
for (const id of ["camara", "galeria"]) {
  $(id).addEventListener("change", (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (f) abrir(URL.createObjectURL(f), null);
  });
}
$("tau").addEventListener("input", () => { if (actual && actual.detecciones) pintar(); });
$("lienzo").addEventListener("click", (e) => {
  if (!actual || !actual.elegidas) return;
  const c = $("lienzo").getBoundingClientRect();
  const i = Math.floor((e.clientY - c.top) / c.height * actual.h) * actual.w + Math.floor((e.clientX - c.left) / c.width * actual.w);
  const k = actual.elegidas.findIndex((d) => d.mascara[i]);
  if (k >= 0 || foco >= 0) enfocar(k);
});
addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("qrGrande").open) volver(); });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  const f = [...e.dataTransfer.files].find((a) => /^image\//.test(a.type));
  if (f && document.documentElement.dataset.fase !== "intro") abrir(URL.createObjectURL(f), null);
});
$("qr").addEventListener("click", () => $("qrGrande").showModal());
$("qrGrande").addEventListener("click", () => $("qrGrande").close());
addEventListener("popstate", cerrarFoto);
addEventListener("online", () => { if (fallido) arrancarModelo(nucleos); });
$("otra").addEventListener("click", volver);
$("atras").addEventListener("click", volver);
$$("#vistas button").forEach((b) => b.addEventListener("click", () => { vista = b.dataset.vista; foco = -1; pintar(); }));
document.addEventListener("visibilitychange", () => { if (document.hidden) seda.parar(); else if (document.documentElement.dataset.fase !== "foto") seda.andar(); });

async function ponerEjemplos() {
  const lista = await (await fetch("ejemplos/ejemplos.json")).json();
  $("ejemplos").replaceChildren(...lista.map((ej, k) => {
    const b = document.createElement("button"), im = document.createElement("img");
    im.src = "ejemplos/" + ej.archivo;
    im.alt = "Foto de prueba " + (k + 1);
    b.append(im);
    b.addEventListener("click", () => abrir(im.src, ej, im));
    return b;
  }));
  $("pruebas").hidden = !lista.length;
}

(async () => {
  seda.ir(1, .5, .80);
  seda.andar();
  try { await aislar(); } catch (e) {}      // sin esto funciona igual, con un solo núcleo
  [".portada img", "h1", ".portada p", ".principal", ".acciones .boton:nth-child(2)", ".acciones p", "#carga", "#pruebas", "#qr", "footer"].forEach((s, n) => {
    const el = document.querySelector(s);
    el.classList.add("entra");
    el.style.setProperty("--n", n);
  });
  nucleos = self.crossOriginIsolated ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 2) - 1)) : 1;
  arrancarModelo(nucleos);
  ponerEjemplos().catch(() => {});
  await intro();
  await aCasa();
})();
