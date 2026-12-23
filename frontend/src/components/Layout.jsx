import React, { useState } from 'react'
import { Link, NavLink } from 'react-router-dom'
import {
  Activity,
  BookOpen,
  HeartHandshake,
  Info,
  Menu,
  MessageSquareHeart,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react'

const NAV_ITEMS = [
  { to: '/', label: 'Home', icon: Sparkles },
  { to: '/chat', label: 'AI Support', icon: MessageSquareHeart },
  { to: '/analysis', label: 'Emotion Lab', icon: Activity },
  { to: '/support', label: 'Support Library', icon: BookOpen },
  { to: '/about', label: 'About', icon: Info },
  { to: '/privacy', label: 'Privacy & Safety', icon: ShieldCheck },
]

export default function Layout({ children }) {
  const [menuOpen, setMenuOpen] = useState(false)

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-40 border-b border-calm-100/90 bg-white/80 backdrop-blur-lg">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <Link to="/" className="flex items-center gap-2.5 group">
            <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-calm-500 to-lavender-500 flex items-center justify-center text-white shadow-sm group-hover:scale-105 transition-transform">
              <HeartHandshake className="h-5 w-5" />
            </div>
            <div className="leading-tight">
              <div className="font-bold text-slate-900 text-base tracking-tight">CalmPath</div>
              <div className="text-[11px] font-medium text-slate-500 hidden sm:block">
                Emotion-Aware Support AI
              </div>
            </div>
          </Link>

          <nav className="hidden md:flex items-center gap-1" aria-label="Main navigation">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                className={({ isActive }) =>
                  `inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                    isActive
                      ? 'bg-calm-100/90 text-calm-800'
                      : 'text-slate-600 hover:text-calm-700 hover:bg-calm-50'
                  }`
                }
              >
                <Icon className="h-4 w-4" />
                {label}
              </NavLink>
            ))}
          </nav>

          <button
            type="button"
            onClick={() => setMenuOpen((o) => !o)}
            className="md:hidden inline-flex items-center justify-center rounded-lg p-2 text-slate-600 hover:bg-calm-50"
            aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={menuOpen}
          >
            {menuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>

        {menuOpen && (
          <div className="md:hidden border-t border-calm-100 bg-white px-4 py-3 space-y-1">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                onClick={() => setMenuOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-2.5 rounded-lg px-3 py-2.5 text-sm font-medium ${
                    isActive
                      ? 'bg-calm-100 text-calm-800'
                      : 'text-slate-600 hover:bg-calm-50'
                  }`
                }
              >
                <Icon className="h-4 w-4" />
                {label}
              </NavLink>
            ))}
          </div>
        )}
      </header>

      <main className="flex-1 mx-auto w-full max-w-7xl px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
        {children}
      </main>

      <footer className="border-t border-calm-100 bg-white/75 backdrop-blur-sm mt-12">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-6 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
          <div className="text-center sm:text-left">
            <span className="font-semibold text-slate-700">CalmPath</span> — General emotional support AI/ML prototype.
            Not a medical diagnosis tool or substitute for a licensed professional.
          </div>
          <div className="flex flex-wrap items-center justify-center gap-4">
            <Link to="/privacy" className="hover:text-calm-700 font-medium">Privacy & Safety</Link>
            <Link to="/about" className="hover:text-calm-700 font-medium">Model Transparency</Link>
          </div>
        </div>
      </footer>
    </div>
  )
}
