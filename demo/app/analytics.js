// Demo analytics events. index.html defines gtag only on the production host, so these
// calls do nothing elsewhere; dev builds log them to the console instead.
// Never send file names: they can contain people's names.

export function track(name, params = {}) {
  if (window.gtag) window.gtag('event', name, params);
  else if (import.meta.env.DEV) console.debug('[analytics]', name, params);
}

export function lengthBucket(seconds) {
  if (!Number.isFinite(seconds)) return 'unknown';
  if (seconds < 60) return '<1m';
  if (seconds < 300) return '1-5m';
  if (seconds < 900) return '5-15m';
  if (seconds < 1800) return '15-30m';
  return '30m+';
}

export function sizeBucket(bytes) {
  const mb = bytes / 1e6;
  if (mb < 10) return '<10MB';
  if (mb < 100) return '10-100MB';
  if (mb < 500) return '100-500MB';
  if (mb < 2000) return '500MB-2GB';
  return '2GB+';
}

export const webgpuAvailable = navigator.gpu
  ? navigator.gpu.requestAdapter().then(adapter => !!adapter, () => false)
  : Promise.resolve(false);
