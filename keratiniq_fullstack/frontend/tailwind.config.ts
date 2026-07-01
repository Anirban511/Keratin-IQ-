import type { Config } from "tailwindcss";
const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        brand: { DEFAULT: "#1A4D7A", light: "#2E7D7D", dark: "#15324f" },
      },
    },
  },
  plugins: [],
};
export default config;
