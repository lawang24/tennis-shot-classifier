import {fileURLToPath} from 'node:url';
import {defineConfig} from 'vite';

const localPath = path => fileURLToPath(new URL(path, import.meta.url));

export default defineConfig({
  root: localPath('./demo'),
  base: './',
  build: {
    outDir: localPath('./dist'),
    emptyOutDir: true,
  },
  server: {
    fs: {
      deny: [
        '.env', '.env.*', '*.{crt,pem}', '**/.git/**',
        '**/inputs/**', '**/outputs/**', '**/datasets/**', '**/benchmarks/**', '**/models/**',
        '**/*.{mov,MOV,mp4,mkv,webm}',
      ],
    },
  },
});
