// These same-origin runtime files are staged by prepare-browser.mjs.
export async function loadRuntime(base) {
  importScripts(base + 'opencv.js', base + 'ort.webgpu.min.js');
  const cv = self.cv,
    ort = self.ort;
  if (!cv.Mat) await new Promise((resolve) => cv.then(() => resolve()));
  ort.env.wasm.wasmPaths = base;
  ort.env.wasm.numThreads = 1;
  const gpu = !!(await navigator.gpu?.requestAdapter().catch(() => null));
  const sessions = {};
  for (const name of ['classifier', 'pose', 'pose-strip', 'grid', 'racket']) {
    const url = base + name + '.onnx';
    const options = {executionProviders: gpu && name !== 'classifier' ? ['webgpu', 'wasm'] : ['wasm']};
    try {
      sessions[name] = await ort.InferenceSession.create(url, options);
    } catch (error) {
      if (options.executionProviders.length === 1) throw error;
      sessions[name] = await ort.InferenceSession.create(url, {executionProviders: ['wasm']});
    }
  }
  return {cv, sessions, ort};
}

export async function infer(runtime, name, values, shape) {
  const session = runtime.sessions[name];
  const tensor = new runtime.ort.Tensor('float32', values, shape);
  try {
    return await session.run({[session.inputNames[0]]: tensor});
  } finally {
    tensor.dispose();
  }
}

export function disposeOutputs(outputs) {
  for (const tensor of Object.values(outputs)) tensor.dispose();
}

// The frame reader worker needs only OpenCV. The module is a thenable, so it is wrapped:
// a promise resolved with it would wait on it again.
export async function loadOpenCV(base) {
  importScripts(base + 'opencv.js');
  const cv = self.cv;
  if (!cv.Mat) await new Promise((resolve) => cv.then(() => resolve()));
  return {cv};
}
