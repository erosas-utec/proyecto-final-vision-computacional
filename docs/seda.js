// Fondo de seda: una cinta de luz celeste sobre el gris de UTEC, dibujada en la tarjeta gráfica.
"use strict";
const seda = (() => {
  const VERTICES = "attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}";
  const COLORES = `
precision highp float;
uniform vec2 r; uniform float t, k, x, y;
vec3 perm(vec3 x){return mod((x*34.+1.)*x,289.);}
float ruido(vec2 v){
  const vec4 C=vec4(.211324865,.366025404,-.577350269,.024390244);
  vec2 i=floor(v+dot(v,C.yy)),a=v-i+dot(i,C.xx),o=a.x>a.y?vec2(1.,0.):vec2(0.,1.);
  vec4 b=a.xyxy+C.xxzz; b.xy-=o; i=mod(i,289.);
  vec3 q=perm(perm(i.y+vec3(0.,o.y,1.))+i.x+vec3(0.,o.x,1.));
  vec3 m=max(.5-vec3(dot(a,a),dot(b.xy,b.xy),dot(b.zw,b.zw)),0.); m*=m; m*=m;
  vec3 x=2.*fract(q*C.www)-1.,h=abs(x)-.5,e=x-floor(x+.5);
  m*=1.792842914-.853734721*(e*e+h*h);
  return 130.*dot(m,vec3(e.x*a.x+h.x*a.y,e.yz*b.xz+h.yz*b.yw));
}
void main(){
  vec2 uv=gl_FragCoord.xy/r; float asp=r.x/r.y;
  vec2 c=vec2(uv.x*asp,uv.y)-vec2(x*asp,y);
  vec2 eje=vec2(.927,-.375), perp=vec2(.375,.927);
  float s=dot(c,eje), d=dot(c,perp);
  float n=ruido(vec2(s*.62-t*.04,t*.03)), m=ruido(vec2(s*1.25+t*.03,d*.7-t*.025));
  d+=.13*n+.04*m;
  float ancho=.25+.05*sin(s*2.1+t*.21)+.05*n;
  float f=d/ancho, cinta=smoothstep(1.,.25,abs(f));
  float brillo=.5+.5*sin(f*2.4+s*2.3+m*1.3-t*.26);
  float q=f*7.+m*1.1+s*.5, hilo=abs(fract(q)-.5)*2.;
  float fino=smoothstep(.80,1.,hilo);
  float filo=exp(-pow((f-.93+.05*m)/.022,2.)), velo=exp(-pow((f-.93+.05*m)/.16,2.));
  vec3 base=mix(vec3(.106,.099,.103),vec3(.196,.188,.192),smoothstep(-.1,1.1,uv.y*.75+uv.x*.3));
  vec3 col=mix(base,vec3(.012,.235,.33),cinta*.78);
  col=mix(col,vec3(0.,.52,.80),cinta*brillo*brillo*.72);
  col+=vec3(.10,.80,.95)*fino*cinta*(.06+.42*brillo*brillo);
  float cola=smoothstep(-1.1,.25,s)*smoothstep(1.5,.3,s);
  col+=vec3(0.,.70,.86)*velo*cola*.34+vec3(.72,.97,1.)*filo*cola*.95;
  col=mix(base,col,k);
  col+=(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)-.5)*.018;
  gl_FragColor=vec4(col,1.);
}`;
  const lienzo = document.getElementById("seda");
  const gl = lienzo.getContext("webgl", { antialias: false, alpha: false, depth: false, powerPreference: "low-power" });
  let corriendo = false, cuadro = 0, inicio = performance.now(), uni = null, previo = null;
  const valor = { k: 0, x: .5, y: .62 }, meta = { k: 1, x: .5, y: .80 };   // brillo y posición de la cinta

  try { previo = JSON.parse(sessionStorage.getItem("seda")); sessionStorage.removeItem("seda"); } catch (e) {}
  if (previo) { inicio -= previo.t; Object.assign(valor, previo.valor); }      // continúa donde quedó antes de recargar

  function preparar() {
    const programa = gl.createProgram();
    for (const [tipo, texto] of [[gl.VERTEX_SHADER, VERTICES], [gl.FRAGMENT_SHADER, COLORES]]) {
      const s = gl.createShader(tipo);
      gl.shaderSource(s, texto);
      gl.compileShader(s);
      gl.attachShader(programa, s);
    }
    gl.linkProgram(programa);
    if (!gl.getProgramParameter(programa, gl.LINK_STATUS)) return false;
    gl.useProgram(programa);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const p = gl.getAttribLocation(programa, "p");
    gl.enableVertexAttribArray(p);
    gl.vertexAttribPointer(p, 2, gl.FLOAT, false, 0, 0);
    uni = Object.fromEntries(["r", "t", "k", "x", "y"].map((n) => [n, gl.getUniformLocation(programa, n)]));
    return true;
  }

  function medir() {
    const e = Math.min(devicePixelRatio || 1, 1150 / Math.max(innerWidth, innerHeight));
    lienzo.width = Math.round(innerWidth * e);
    lienzo.height = Math.round(innerHeight * e);
    gl.viewport(0, 0, lienzo.width, lienzo.height);
  }

  function dibujar(ahora) {
    if (!corriendo) return;
    for (const n of ["k", "x", "y"]) { valor[n] += (meta[n] - valor[n]) * .03; gl.uniform1f(uni[n], valor[n]); }
    gl.uniform2f(uni.r, lienzo.width, lienzo.height);
    gl.uniform1f(uni.t, (ahora - inicio) / 1000);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    cuadro = requestAnimationFrame(dibujar);
  }

  const sirve = gl && preparar();
  if (sirve) { medir(); addEventListener("resize", () => { medir(); if (quieto.matches) api.andar(); }); } else lienzo.classList.add("fija");
  const quieto = matchMedia("(prefers-reduced-motion: reduce)");
  const api = {
    ir(k, x, y) { Object.assign(meta, { k, x, y }); },
    andar() {
      if (!sirve || corriendo || document.hidden) return;
      corriendo = true;
      if (quieto.matches) { Object.assign(valor, meta); dibujar(inicio + 9000); corriendo = false; cancelAnimationFrame(cuadro); return; }
      cuadro = requestAnimationFrame(dibujar);
    },
    parar() { corriendo = false; cancelAnimationFrame(cuadro); },
    guardar() { sessionStorage.setItem("seda", JSON.stringify({ t: performance.now() - inicio, valor })); },
  };
  return api;
})();
