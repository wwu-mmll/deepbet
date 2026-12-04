// static hosts (GitHub Pages) can't send COOP/COEP: this service worker adds them and reloads once (needs HTTPS)
const CACHE_VERSION = '1794569180';
if (typeof window === 'undefined') {
  const CACHE = 'assets-' + CACHE_VERSION;
  self.addEventListener('install', () => self.skipWaiting());
  const stale = ks => ks.filter(k => k.startsWith('assets-') && k !== CACHE);
  self.addEventListener('activate', e => e.waitUntil(Promise.all([self.clients.claim(),
    caches.keys().then(ks => Promise.all(stale(ks).map(k => caches.delete(k))))])));
  const isAsset = r => r.method === 'GET' && new URL(r.url).origin === location.origin &&
    /\/(models|vendor\/niio)\//.test(new URL(r.url).pathname);
  const fetchAsset = async r => {
    const cache = await caches.open(CACHE), hit = await cache.match(r);
    if (hit) return hit;
    const res = await fetch(r);
    if (res.status === 200) cache.put(r, res.clone()).catch(() => {});
    return res;
  };
  self.addEventListener('fetch', e => {
    const r = e.request;
    if (new URL(r.url).origin !== location.origin) return;
    e.respondWith((isAsset(r) ? fetchAsset(r) : fetch(r)).then(res => {
      if (!res.status) return res;
      const h = new Headers(res.headers);
      h.set('Cross-Origin-Opener-Policy', 'same-origin');
      h.set('Cross-Origin-Embedder-Policy', 'require-corp');
      h.set('Cross-Origin-Resource-Policy', 'same-origin');
      return new Response(res.body, {status: res.status, statusText: res.statusText, headers: h});
    }).catch(err => { console.error(err); return Response.error(); }));
  });
} else {
  let go;
  window.coiReady = new Promise(r => go = r);
  const KEY = 'coi-reloaded';
  let tried = false;
  try { tried = sessionStorage.getItem(KEY) === '1'; } catch (e) {}
  if (tried || !window.isSecureContext || !('serviceWorker' in navigator) || window.crossOriginIsolated) go();
  else navigator.serviceWorker.register(document.currentScript.src).then(reg => {
    const reload = () => { try { sessionStorage.setItem(KEY, '1'); } catch (e) {} location.reload(); };
    if (reg.active && !navigator.serviceWorker.controller) reload();
    else if (navigator.serviceWorker.controller) go();
    else reg.addEventListener('updatefound', () => reg.installing.addEventListener('statechange', e => {
      if (e.target.state === 'activated') reload();
    }));
  }, e => { console.warn('service worker registration failed:', e); go(); });
}
