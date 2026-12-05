import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// `npm run dev` serves the UI with live reload and sends API calls to a server started with `npm start`
export default defineConfig({
    plugins: [react()],
    server: {
        proxy: Object.fromEntries(['/api', '/v1', '/health'].map(p => [p, 'http://127.0.0.1:8080'])),
    },
    build: { outDir: 'dist', chunkSizeWarningLimit: 2000 },
});
