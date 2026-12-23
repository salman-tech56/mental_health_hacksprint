/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        calm: {
          50: '#F4F8FD',
          100: '#E6F0FA',
          200: '#C9DDF4',
          300: '#9DC0EA',
          400: '#6C9EDD',
          500: '#467FC9',
          600: '#3163AA',
          700: '#274F89',
          800: '#224270',
          900: '#1D3557',
        },
        lavender: {
          50: '#F8F6FE',
          100: '#EFEAFB',
          200: '#DFD6F7',
          300: '#C6B5EF',
          400: '#A58AE3',
          500: '#8562D4',
          600: '#6D48BD',
          700: '#58389C',
        },
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'Inter', 'system-ui', 'sans-serif'],
      },
      boxShadow: {
        soft: '0 10px 30px -12px rgba(49, 99, 170, 0.14)',
        card: '0 4px 20px -6px rgba(109, 72, 189, 0.08)',
      },
      keyframes: {
        fadeUp: {
          '0%': { opacity: '0', transform: 'translateY(10px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        pulseSoft: {
          '0%, 100%': { opacity: '0.65' },
          '50%': { opacity: '1' },
        },
      },
      animation: {
        'fade-up': 'fadeUp 0.4s ease-out both',
        'pulse-soft': 'pulseSoft 2.4s ease-in-out infinite',
      },
    },
  },
  plugins: [],
}
