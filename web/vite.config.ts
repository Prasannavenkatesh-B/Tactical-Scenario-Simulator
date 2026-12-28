import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const backendTarget = 'http://127.0.0.1:8000'

export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/health': backendTarget,
      '/policies': backendTarget,
      '/act': backendTarget,
      '/reset': backendTarget,
      '/load_checkpoint': backendTarget,
      '/sim': backendTarget,
      '/scenarios': backendTarget,
      '/agents': backendTarget,
      '/metrics': backendTarget,
      '/audits': backendTarget,
      '/replays': backendTarget,
      '/ws': {
        target: 'ws://127.0.0.1:8000',
        ws: true,
      },
    },
  },
})
