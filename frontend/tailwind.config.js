/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        studio: {
          bg: '#0E1013',
          surface: '#16191F',
          elevated: '#1D2129',
          border: '#272C37',
          muted: '#8D95A5',
          text: '#ECEEF2',
        },
        amber: {
          accent: '#E8A33D',
          soft: '#F5C26B',
        },
        paper: {
          DEFAULT: '#FCFBF7',
          edge: '#E6E1D6',
        },
      },
      fontFamily: {
        display: ['"Instrument Serif"', 'Georgia', 'serif'],
        sans: ['"Inter"', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
    },
  },
  plugins: [],
};
