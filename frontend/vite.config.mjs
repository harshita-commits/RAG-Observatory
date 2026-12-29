import { defineConfig } from 'vite';

export default defineConfig({
  define: { 'process.env.NODE_ENV': JSON.stringify('production') },
  build: {
    outDir: '../observatory/static',
    emptyOutDir: false,
    lib: {
      entry: 'src/main.tsx',
      name: 'ObservatoryViewsBundle',
      formats: ['iife'],
      fileName: () => 'views.js',
    },
  },
});
