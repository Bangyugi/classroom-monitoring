/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Be Vietnam Pro"', "system-ui", "-apple-system", "BlinkMacSystemFont", "sans-serif"],
      },
      colors: {
        canvas: "var(--color-canvas)",
        surface: {
          DEFAULT: "var(--color-surface)",
          subtle: "var(--color-surface-subtle)",
        },
        viewport: {
          DEFAULT: "var(--color-viewport)",
          bar: "var(--color-viewport-bar)",
        },
        line: {
          DEFAULT: "var(--color-line)",
          strong: "var(--color-line-strong)",
        },
        ink: {
          DEFAULT: "var(--color-ink)",
          secondary: "var(--color-ink-secondary)",
          muted: "var(--color-ink-muted)",
        },
        brand: {
          DEFAULT: "var(--color-brand)",
          hover: "var(--color-brand-hover)",
          soft: "var(--color-brand-soft)",
          border: "var(--color-brand-border)",
        },
        status: {
          ok: "var(--color-status-ok)",
          "ok-soft": "var(--color-status-ok-soft)",
          "ok-border": "var(--color-status-ok-border)",
          warn: "var(--color-status-warn)",
          "warn-soft": "var(--color-status-warn-soft)",
          "warn-border": "var(--color-status-warn-border)",
          alert: "var(--color-status-alert)",
          "alert-soft": "var(--color-status-alert-soft)",
          "alert-border": "var(--color-status-alert-border)",
        },
      },
    },
  },
  plugins: [],
};
