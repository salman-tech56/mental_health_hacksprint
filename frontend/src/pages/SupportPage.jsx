import React, { useEffect, useState } from 'react'
import { BookOpen, Clock, Search, Sparkles, ThumbsUp, Loader2 } from 'lucide-react'
import { api } from '../api/client.js'
import { formatLabel } from '../utils/helpers.js'

const REQUIREMENT_FILTERS = [
  { value: '', label: 'All Needs' },
  { value: 'action_plan', label: 'Action Plan' },
  { value: 'practical_suggestions', label: 'Practical Tips' },
  { value: 'emotional_support', label: 'Emotional Support' },
  { value: 'encouragement', label: 'Encouragement' },
  { value: 'explanation', label: 'Explanation' },
  { value: 'clarification', label: 'Clarification' },
  { value: 'professional_resources', label: 'Professional Resources' },
]

const CONTEXT_FILTERS = [
  { value: '', label: 'All Situations' },
  { value: 'academic_pressure', label: 'Academic Pressure' },
  { value: 'work_stress', label: 'Work Stress' },
  { value: 'relationship_difficulties', label: 'Relationships' },
  { value: 'loneliness_isolation', label: 'Loneliness' },
  { value: 'personal_confusion', label: 'Confusion' },
  { value: 'health_sleep_wellbeing', label: 'Health & Sleep' },
  { value: 'financial_life_transition', label: 'Finance & Transitions' },
  { value: 'general_emotional_difficulty', label: 'General Support' },
]

export default function SupportPage() {
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState('')
  const [domain, setDomain] = useState('')
  const [resources, setResources] = useState([])
  const [loading, setLoading] = useState(true)
  const [feedbackStats, setFeedbackStats] = useState(null)
  const [isSearchMode, setIsSearchMode] = useState(false)

  useEffect(() => {
    loadResources()
    api.feedbackStats().then(setFeedbackStats).catch(() => {})
  }, [])

  async function loadResources(cat = category, dom = domain) {
    setLoading(true)
    setIsSearchMode(false)
    try {
      const data = await api.knowledgeResources({
        category: cat || undefined,
        context_domain: dom || undefined,
      })
      setResources(data.resources || [])
    } catch {
      setResources([])
    } finally {
      setLoading(false)
    }
  }

  async function handleSearch(e) {
    e.preventDefault()
    if (!query.trim() && !category && !domain) {
      loadResources('', '')
      return
    }
    setLoading(true)
    setIsSearchMode(true)
    try {
      const data = await api.searchKnowledge({
        query: query.trim(),
        requirement: category || undefined,
        context_domain: domain || undefined,
        top_k: 9,
      })
      setResources(data.resources || [])
    } catch {
      setResources([])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-8 animate-fade-up">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">Personalised Support Library</h1>
          <p className="text-sm text-slate-600 mt-1">
            Search the curated SQLite knowledge base using real TF-IDF similarity, requirement matching, and context filters.
          </p>
        </div>

        {feedbackStats && feedbackStats.total_feedback > 0 && (
          <div className="glass-card px-4 py-2.5 flex items-center gap-2 text-xs">
            <ThumbsUp className="h-4 w-4 text-emerald-600" />
            <span>
              <strong>{feedbackStats.helpful_count}/{feedbackStats.total_feedback}</strong> anonymized ratings marked helpful
            </span>
          </div>
        )}
      </div>

      {/* Search & Filter Bar */}
      <form onSubmit={handleSearch} className="glass-card p-5 space-y-4">
        <div className="grid sm:grid-cols-12 gap-3">
          <div className="sm:col-span-6 relative">
            <Search className="h-4 w-4 text-slate-400 absolute left-3.5 top-3" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search e.g. 'study schedule', 'lonely', 'sleep at 2am', 'argument'…"
              className="w-full rounded-xl border border-calm-200 bg-calm-50/40 pl-10 pr-4 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-calm-400"
            />
          </div>
          <select
            value={category}
            onChange={(e) => {
              setCategory(e.target.value)
              if (!query.trim()) loadResources(e.target.value, domain)
            }}
            aria-label="Filter by support requirement"
            className="sm:col-span-3 rounded-xl border border-calm-200 bg-white px-3 py-2.5 text-sm text-slate-700 focus:outline-none focus:ring-2 focus:ring-calm-400"
          >
            {REQUIREMENT_FILTERS.map((f) => (
              <option key={f.value} value={f.value}>{f.label}</option>
            ))}
          </select>
          <select
            value={domain}
            onChange={(e) => {
              setDomain(e.target.value)
              if (!query.trim()) loadResources(category, e.target.value)
            }}
            aria-label="Filter by life context"
            className="sm:col-span-3 rounded-xl border border-calm-200 bg-white px-3 py-2.5 text-sm text-slate-700 focus:outline-none focus:ring-2 focus:ring-calm-400"
          >
            {CONTEXT_FILTERS.map((f) => (
              <option key={f.value} value={f.value}>{f.label}</option>
            ))}
          </select>
        </div>

        <div className="flex items-center justify-between gap-2">
          <div className="text-xs text-slate-500">
            {isSearchMode ? 'Ranked by TF-IDF + requirement + context hybrid relevance.' : `Showing ${resources.length} SQLite knowledge base resources.`}
          </div>
          <div className="flex gap-2">
            {(query || category || domain) && (
              <button
                type="button"
                onClick={() => {
                  setQuery('')
                  setCategory('')
                  setDomain('')
                  loadResources('', '')
                }}
                className="btn-secondary text-xs py-1.5 px-3"
              >
                Reset
              </button>
            )}
            <button type="submit" className="btn-primary text-xs py-1.5 px-4">
              <Sparkles className="h-3.5 w-3.5" />
              Retrieve Matches
            </button>
          </div>
        </div>
      </form>

      {/* Results Grid */}
      {loading ? (
        <div className="flex items-center justify-center py-12 text-calm-700 gap-2 text-sm">
          <Loader2 className="h-5 w-5 animate-spin" />
          Searching SQLite Knowledge Base…
        </div>
      ) : resources.length === 0 ? (
        <div className="glass-card p-10 text-center text-sm text-slate-600">
          No matching resources found for that filter. Try clearing a filter or searching with broader keywords.
        </div>
      ) : (
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5">
          {resources.map((r) => (
            <div key={r.id} className="glass-card p-5 flex flex-col justify-between gap-4 hover:border-calm-300 transition-colors">
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="badge-calm">{formatLabel(r.category)}</span>
                  {r.relevance_score != null && (
                    <span className="text-[11px] font-bold text-lavender-700">
                      {Math.round(r.relevance_score * 100)}% match
                    </span>
                  )}
                </div>

                <div>
                  <h2 className="font-bold text-slate-900 text-base leading-snug">{r.title}</h2>
                  <p className="text-xs text-slate-600 mt-1 leading-relaxed">{r.summary}</p>
                </div>

                <ul className="space-y-1.5 text-xs text-slate-700 bg-calm-50/60 border border-calm-100 rounded-xl p-3">
                  {r.steps?.map((s, idx) => (
                    <li key={idx} className="flex gap-1.5 leading-relaxed">
                      <span className="font-bold text-calm-600 shrink-0">{idx + 1}.</span>
                      <span>{s}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="border-t border-slate-100 pt-3 flex items-center justify-between text-[11px] text-slate-500">
                <span className="inline-flex items-center gap-1">
                  <BookOpen className="h-3 w-3" /> {formatLabel(r.context_domain)}
                </span>
                <span className="inline-flex items-center gap-1">
                  <Clock className="h-3 w-3" /> {r.duration}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
