/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: { 950: '#090A0F', 900: '#11131B', 850: '#151824', 800: '#191C27', 700: '#272A36', 600: '#3A3E4E' },
        violet: { DEFAULT: '#8B5CF6', soft: '#A78BFA', deep: '#6D3FE0' },
        sky: { DEFAULT: '#38BDF8', soft: '#7DD3FC' },
        lilac: '#D6B8FF',
        fg: { DEFAULT: '#F8FAFC', muted: '#A1A1AA', faint: '#71717A' },
        ok: '#4ADE80', warn: '#FBBF24', bad: '#F87171',
      },
      fontFamily: {
        display: ['"Space Grotesk Variable"', 'system-ui', 'sans-serif'],
        sans: ['"Inter Variable"', 'system-ui', 'sans-serif'],
      },
      fontSize: {
        'display-xl': ['clamp(2.75rem, 6vw, 5.5rem)', { lineHeight: '0.95', letterSpacing: '-0.035em' }],
        'display-lg': ['clamp(2rem, 4vw, 3.25rem)', { lineHeight: '1.02', letterSpacing: '-0.03em' }],
        'display-md': ['1.75rem', { lineHeight: '1.1', letterSpacing: '-0.02em' }],
      },
      borderRadius: { card: '14px', pill: '999px' },
      boxShadow: { lift: '0 18px 40px -18px rgba(0,0,0,0.8)', glow: '0 0 0 1px rgba(139,92,246,.35), 0 12px 40px -12px rgba(139,92,246,.45)' },
      keyframes: {
        shimmer: { '100%': { transform: 'translateX(100%)' } },
        rise: { from: { opacity: 0, transform: 'translateY(8px)' }, to: { opacity: 1, transform: 'none' } },
      },
      animation: { shimmer: 'shimmer 1.6s infinite', rise: 'rise .35s ease-out both' },
    },
  },
  plugins: [],
}
