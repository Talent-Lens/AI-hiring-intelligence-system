import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const API_TARGET = process.env.VITE_API_TARGET || 'http://127.0.0.1:7860';

export default defineConfig({
  plugins: [react()],
  base: '/static/app/',
  build: {
    outDir: '../static/app',
    emptyOutDir: true,
    sourcemap: false,
  },
  server: {
    port: 5173,
    proxy: {
      '/auth': API_TARGET,
      '/resume-scoring': API_TARGET,
      '/process': API_TARGET,
      '/analyze-video-interview': API_TARGET,
      '/analyze-camera': API_TARGET,
      '/final-score': API_TARGET,
      '/screen-jobs': API_TARGET,
      '/interviews': API_TARGET,
      '/uploads': API_TARGET,
      '/health': API_TARGET,
      '/api': API_TARGET,
    },
  },
});
