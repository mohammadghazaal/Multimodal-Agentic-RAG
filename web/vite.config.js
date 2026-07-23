import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // Dev-mode proxy: when running `npm run dev` outside Docker, API calls
    // from the browser to /api go to the FastAPI backend on :8000.
    // In production (docker-compose), nginx does the same proxying.
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
