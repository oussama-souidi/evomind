import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
// Fonts ship with the build (no network needed at the demo).
import "@fontsource-variable/source-serif-4/opsz";
import "@fontsource-variable/source-serif-4/opsz-italic";
import "@fontsource-variable/source-sans-3/wght";
import App from "./App.jsx";
import "./styles.css";

createRoot(document.getElementById("root")).render(<StrictMode><App /></StrictMode>);
