import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: `npm run dev` on :5173, API calls go to the Python server on :8501.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://localhost:8501" } },
});
