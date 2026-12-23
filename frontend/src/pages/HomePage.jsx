import React, { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  Database,
  HelpCircle,
  MessageSquareHeart,
  Search,
  ShieldCheck,
  Sparkles,
  Target,
} from 'lucide-react'
import { api } from '../api/client.js'

const PIPELINE_STEPS = [
  { code: 'DETECT', title: 'Emotion Detection', desc: 'Trained multi-label GoEmotions NLP model predicts expressed emotions.', icon: Activity, color: 'from-calm-500 to-calm-600' },
  { code: 'ASK', title: 'Smart Clarification', desc: 'Asks a gentle follow-up when feelings or needs are uncertain.', icon: HelpCircle, color: 'from-lavender-500 to-lavender-600' },
  { code: 'UNDERSTAND', title: 'Context Engine', desc: 'Separately identifies life situation, stressors, and timeframe.', icon: BrainCircuit, color: 'from-calm-500 to-indigo-500' },
  { code: 'CHECK', title: 'Safety & Uncertainty', desc: 'Independent risk screening and missing-detail verification.', icon: ShieldCheck, color: 'from-emerald-500 to-teal-500' },
  { code: 'RETRIEVE', title: 'Knowledge Retrieval', desc: 'TF-IDF similarity search over curated SQLite support resources.', icon: Search, color: 'from-indigo-500 to-lavender-500' },
  { code: 'RECOMMEND', title: 'Personalised Support', desc: 'Tailors guidance to your context, need, and ongoing feedback.', icon: Target, color: 'from-calm-600 to-lavender-600' },
]

const SAMPLE_PROMPTS = [
  {
    label: 'Academic Overwhelm',
    text: "I'm stressed because I have too many assignments and exams next week.",
    tag: 'Action Plan',
  },
  {
    label: 'Feeling Lonely',
    text: 'I moved to a new city for college and feel really lonely and disconnected tonight.',
    tag: 'Emotional Support',
  },
  {
    label: 'Mixed Emotions',
    text: "I'm excited about my internship interview tomorrow, but also terrified of messing it up.",
    tag: 'Multi-Label',
  },
  {
    label: 'Unclear / Ambiguous',
    text: "I feel kind of off today and don't know what I need.",
    tag: 'Clarification',
  },
]

export default function HomePage() {
  const navigate = useNavigate()
  const [health, setHealth] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)
  const [statusError, setStatusError] = useState('')

  useEffect(() => {
    Promise.all([api.health(), api.modelInfo()])
      .then(([h, m]) => {
        setHealth(h)
        setModelInfo(m)
      })
      .catch(() => {
        setStatusError('Backend API is currently unreachable. Start the FastAPI server on port 8000.')
      })
  }, [])

  const goMetrics = modelInfo?.evaluation_metrics?.goemotions?.test_metrics
  const dairMetrics = modelInfo?.evaluation_metrics?.dair_emotion?.test_metrics
  const reqMetrics = modelInfo?.evaluation_metrics?.support_requirement?.cv_metrics

  return (
    <div className="space-y-10 animate-fade-up">
      {/* Hero Section */}
      <section className="glass-card p-7 sm:p-12 relative overflow-hidden">
        <div className="absolute -top-24 -right-24 h-72 w-72 rounded-full bg-lavender-200/45 blur-3xl pointer-events-none" />
        <div className="absolute -bottom-24 -left-24 h-72 w-72 rounded-full bg-calm-200/45 blur-3xl pointer-events-none" />

        <div className="relative grid lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-7 space-y-5">
            <div className="inline-flex items-center gap-2 rounded-full border border-calm-200 bg-white/90 px-3.5 py-1 text-xs font-semibold text-calm-700 shadow-sm">
              <Sparkles className="h-3.5 w-3.5 text-lavender-600" />
              Real Trained AI/ML · Privacy-First · Non-Diagnostic
            </div>

            <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight text-slate-900 leading-[1.12]">
              Emotion-Aware Personalised{' '}
              <span className="bg-gradient-to-r from-calm-600 to-lavender-600 bg-clip-text text-transparent">
                Mental Health Support
              </span>
            </h1>

            <p className="text-base sm:text-lg text-slate-600 leading-relaxed max-w-2xl">
              Not a generic rule-based chatbot. CalmPath runs real trained NLP models alongside separate
              context understanding, support requirement identification, SQLite knowledge retrieval, and
              feedback-adaptive recommendations.
            </p>

            <div className="flex flex-wrap gap-3 pt-1">
              <Link to="/chat" className="btn-primary py-3 px-6 text-sm">
                <MessageSquareHeart className="h-4 w-4" />
                Start AI Support Session
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link to="/analysis" className="btn-secondary py-3 px-5 text-sm">
                <Activity className="h-4 w-4" />
                Explore Emotion Lab
              </Link>
            </div>
          </div>

          <div className="lg:col-span-5">
            <div className="rounded-2xl border border-calm-100 bg-white/90 p-5 shadow-card space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="font-bold text-slate-900 text-sm">Live Backend & Model Status</h2>
                {health ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
                    <CheckCircle2 className="h-3 w-3" />
                    Connected
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 border border-amber-200 px-2.5 py-0.5 text-[11px] font-semibold text-amber-700">
                    {statusError ? 'Offline' : 'Checking…'}
                  </span>
                )}
              </div>

              {statusError ? (
                <p className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-xl p-3">
                  {statusError}
                </p>
              ) : (
                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div className="rounded-xl bg-calm-50/80 border border-calm-100 p-3">
                    <div className="text-slate-500 font-medium">GoEmotions (28 labels)</div>
                    <div className="text-lg font-extrabold text-calm-800 mt-0.5">
                      {goMetrics ? `${(goMetrics.micro_f1 * 100).toFixed(1)}%` : '—'}
                    </div>
                    <div className="text-[11px] text-slate-500">Test Micro-F1</div>
                  </div>
                  <div className="rounded-xl bg-lavender-50/80 border border-lavender-100 p-3">
                    <div className="text-slate-500 font-medium">DAIR.AI (6 classes)</div>
                    <div className="text-lg font-extrabold text-lavender-800 mt-0.5">
                      {dairMetrics ? `${(dairMetrics.accuracy * 100).toFixed(1)}%` : '—'}
                    </div>
                    <div className="text-[11px] text-slate-500">Test Accuracy</div>
                  </div>
                  <div className="rounded-xl bg-indigo-50/70 border border-indigo-100 p-3">
                    <div className="text-slate-500 font-medium">Requirement Model</div>
                    <div className="text-lg font-extrabold text-indigo-800 mt-0.5">
                      {reqMetrics ? `${(reqMetrics.macro_f1 * 100).toFixed(1)}%` : '—'}
                    </div>
                    <div className="text-[11px] text-slate-500">5-Fold CV Macro-F1</div>
                  </div>
                  <div className="rounded-xl bg-emerald-50/70 border border-emerald-100 p-3">
                    <div className="text-slate-500 font-medium flex items-center gap-1">
                      <Database className="h-3 w-3" /> SQLite KB
                    </div>
                    <div className="text-lg font-extrabold text-emerald-800 mt-0.5">
                      {health?.knowledge_resources_count ?? '—'}
                    </div>
                    <div className="text-[11px] text-slate-500">Curated Resources</div>
                  </div>
                </div>
              )}

              <div className="text-[11px] text-slate-500 flex items-center gap-1.5 border-t border-slate-100 pt-3">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-600 shrink-0" />
                Conversations are processed in memory and not stored by default.
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 6-Stage Architecture */}
      <section className="space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
          <div>
            <h2 className="text-2xl font-bold text-slate-900 tracking-tight">How CalmPath Works</h2>
            <p className="text-sm text-slate-600 mt-1">
              Every message runs through our transparent 6-stage AI/ML pipeline in real time.
            </p>
          </div>
          <Link to="/about" className="text-sm font-semibold text-calm-700 hover:underline inline-flex items-center gap-1">
            Architecture & Datasets <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {PIPELINE_STEPS.map(({ code, title, desc, icon: Icon, color }, idx) => (
            <div key={code} className="glass-card p-5 hover:border-calm-300 transition-colors">
              <div className="flex items-center gap-3 mb-3">
                <div className={`h-10 w-10 rounded-xl bg-gradient-to-br ${color} text-white flex items-center justify-center shadow-sm`}>
                  <Icon className="h-5 w-5" />
                </div>
                <div>
                  <div className="text-[10px] font-bold tracking-widest text-slate-400">
                    STAGE {idx + 1} · {code}
                  </div>
                  <h3 className="font-bold text-slate-900 text-sm">{title}</h3>
                </div>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Quick Start Prompts */}
      <section className="space-y-4">
        <div>
          <h2 className="text-2xl font-bold text-slate-900 tracking-tight">Try a Real Scenario</h2>
          <p className="text-sm text-slate-600 mt-1">
            Click any prompt below to send it directly to the Python ML backend and inspect the live analysis.
          </p>
        </div>

        <div className="grid sm:grid-cols-2 gap-4">
          {SAMPLE_PROMPTS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => navigate('/chat', { state: { initialPrompt: p.text } })}
              className="glass-card p-5 text-left hover:border-lavender-300 hover:shadow-md transition-all group"
            >
              <div className="flex items-center justify-between gap-2 mb-2">
                <span className="font-bold text-slate-900 text-sm group-hover:text-calm-700">{p.label}</span>
                <span className="badge-lavender">{p.tag}</span>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed italic">“{p.text}”</p>
              <div className="mt-3 text-xs font-semibold text-calm-600 inline-flex items-center gap-1">
                Analyze live <ArrowRight className="h-3.5 w-3.5 group-hover:translate-x-0.5 transition-transform" />
              </div>
            </button>
          ))}
        </div>
      </section>
    </div>
  )
}
