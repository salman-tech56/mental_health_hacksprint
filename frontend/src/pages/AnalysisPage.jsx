import React, { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Activity, BarChart3, BrainCircuit, Loader2, Sparkles, AlertCircle } from 'lucide-react'
import { api } from '../api/client.js'
import { formatLabel } from '../utils/helpers.js'

const COLORS = ['#467FC9', '#8562D4', '#3163AA', '#6D48BD', '#6C9EDD', '#A58AE3']

export default function AnalysisPage() {
  const [tab, setTab] = useState('playground')
  const [text, setText] = useState(
    "I'm nervous about my final exams tomorrow, yet also proud of how much I finished today.",
  )
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)

  useEffect(() => {
    api.modelInfo().then(setModelInfo).catch(() => {})
  }, [])

  async function runAnalysis(e) {
    if (e) e.preventDefault()
    if (!text.trim()) {
      setError('Please enter text to analyze.')
      return
    }
    setLoading(true)
    setError('')
    try {
      const data = await api.analyze({ text })
      setResult(data)
    } catch (err) {
      setError(err.message || 'Analysis failed.')
    } finally {
      setLoading(false)
    }
  }

  const goEval = modelInfo?.evaluation_metrics?.goemotions
  const dairEval = modelInfo?.evaluation_metrics?.dair_emotion
  const edEval = modelInfo?.evaluation_metrics?.empathetic_dialogues
  const reqEval = modelInfo?.evaluation_metrics?.support_requirement

  const goBarData = result?.emotion_analysis?.top_probabilities?.map((e) => ({
    name: formatLabel(e.label),
    pct: Number((e.probability * 100).toFixed(1)),
    threshold: Number((e.threshold * 100).toFixed(1)),
  }))

  const dairBarData = result?.emotion_analysis?.dair_benchmark?.distribution?.map((e) => ({
    name: formatLabel(e.label),
    pct: Number((e.probability * 100).toFixed(1)),
  }))

  const reqBarData = result?.requirement_analysis?.distribution?.map((r) => ({
    name: r.display_name,
    pct: Number((r.probability * 100).toFixed(1)),
  }))

  return (
    <div className="space-y-6 animate-fade-up">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">Emotion Analysis Lab</h1>
          <p className="text-sm text-slate-600 mt-1">
            Inspect real multi-label NLP predictions, cross-dataset benchmarks, and honest model evaluation metrics.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-calm-200 bg-white p-1 shadow-sm self-start">
          <button
            type="button"
            onClick={() => setTab('playground')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              tab === 'playground' ? 'bg-calm-600 text-white' : 'text-slate-600 hover:bg-calm-50'
            }`}
          >
            <Activity className="h-3.5 w-3.5" />
            Live Analyzer
          </button>
          <button
            type="button"
            onClick={() => setTab('metrics')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              tab === 'metrics' ? 'bg-lavender-600 text-white' : 'text-slate-600 hover:bg-lavender-50'
            }`}
          >
            <BarChart3 className="h-3.5 w-3.5" />
            Model Metrics
          </button>
        </div>
      </div>

      {tab === 'playground' ? (
        <div className="space-y-6">
          <form onSubmit={runAnalysis} className="glass-card p-6 space-y-4">
            <label className="block text-sm font-semibold text-slate-800">
              Enter any message to run all ML models live:
            </label>
            <textarea
              rows={3}
              value={text}
              onChange={(e) => setText(e.target.value)}
              className="w-full rounded-xl border border-calm-200 bg-calm-50/40 p-3.5 text-sm focus:outline-none focus:ring-2 focus:ring-calm-400"
              placeholder="Describe a situation, emotion, or question…"
            />
            {error && (
              <div className="rounded-xl bg-rose-50 border border-rose-200 px-3 py-2 text-xs text-rose-700 flex items-center gap-2">
                <AlertCircle className="h-4 w-4 shrink-0" />
                {error}
              </div>
            )}
            <div className="flex flex-wrap items-center gap-2">
              <button type="submit" disabled={loading} className="btn-primary">
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                Analyze Text
              </button>
              {[
                'I feel furious that my teammate took credit for my work.',
                'Can you explain why I feel exhausted after sitting at my desk stressed all day?',
                'I am so lonely since moving away from my family.',
              ].map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setText(s)}
                  className="text-xs rounded-full border border-slate-200 bg-white px-3 py-1.5 text-slate-600 hover:border-calm-300 hover:text-calm-700"
                >
                  {s.slice(0, 38)}…
                </button>
              ))}
            </div>
          </form>

          {result && (
            <div className="grid lg:grid-cols-2 gap-5">
              {/* GoEmotions Chart */}
              <div className="glass-card p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <h2 className="font-bold text-slate-900 text-sm">GoEmotions Multi-Label (28 Labels)</h2>
                    <p className="text-xs text-slate-500">
                      Primary: <strong>{formatLabel(result.emotion_analysis.primary_emotion)}</strong> · Valence: {formatLabel(result.emotion_analysis.valence)}
                    </p>
                  </div>
                  <span className="badge-calm">
                    Entropy {result.emotion_analysis.uncertainty.entropy_bits} bits
                  </span>
                </div>
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={goBarData} layout="vertical" margin={{ left: 20, right: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E6F0FA" />
                      <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="name" width={105} tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(v) => `${v}%`} />
                      <Bar dataKey="pct" radius={[0, 6, 6, 0]}>
                        {goBarData.map((_, i) => (
                          <Cell key={i} fill={COLORS[i % COLORS.length]} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* DAIR.AI 6-Class Chart */}
              <div className="glass-card p-5 space-y-3">
                <div>
                  <h2 className="font-bold text-slate-900 text-sm">DAIR.AI Emotion Benchmark (6 Classes)</h2>
                  <p className="text-xs text-slate-500">
                    Model: {result.emotion_analysis.dair_benchmark?.model} · Top:{' '}
                    <strong>{formatLabel(result.emotion_analysis.dair_benchmark?.primary_emotion)}</strong>
                  </p>
                </div>
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={dairBarData} layout="vertical" margin={{ left: 10, right: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#EFEAFB" />
                      <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="name" width={80} tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(v) => `${v}%`} />
                      <Bar dataKey="pct" fill="#8562D4" radius={[0, 6, 6, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Support Requirement Distribution */}
              <div className="glass-card p-5 space-y-3">
                <div>
                  <h2 className="font-bold text-slate-900 text-sm">Support Requirement Identification (7 Classes)</h2>
                  <p className="text-xs text-slate-500">
                    Predicted: <strong>{result.requirement_analysis.display_name}</strong> ({(result.requirement_analysis.confidence * 100).toFixed(1)}%)
                  </p>
                </div>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={reqBarData} layout="vertical" margin={{ left: 10, right: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E6F0FA" />
                      <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="name" width={150} tick={{ fontSize: 10 }} />
                      <Tooltip formatter={(v) => `${v}%`} />
                      <Bar dataKey="pct" fill="#3163AA" radius={[0, 6, 6, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Context + EmpatheticDialogues Card */}
              <div className="glass-card p-5 space-y-4">
                <div className="flex items-center gap-2">
                  <BrainCircuit className="h-4 w-4 text-lavender-600" />
                  <h2 className="font-bold text-slate-900 text-sm">Context Understanding &amp; Nuance</h2>
                </div>
                <div className="space-y-2 text-xs text-slate-700">
                  <div><span className="text-slate-500">Situation Domain:</span> <strong>{result.context_analysis.display_name}</strong></div>
                  <div><span className="text-slate-500">Main Problem:</span> {result.context_analysis.main_problem}</div>
                  <div><span className="text-slate-500">Timeframe:</span> {result.context_analysis.relevant_circumstances.timeframe.join(', ')}</div>
                  <div><span className="text-slate-500">Social Setting:</span> {result.context_analysis.relevant_circumstances.social_setting}</div>
                  <div className="rounded-xl bg-calm-50 border border-calm-100 p-3 leading-relaxed">
                    {result.context_analysis.situation_emotion_relationship}
                  </div>
                </div>

                {result.emotion_analysis.empathetic_nuance && (
                  <div className="border-t border-slate-100 pt-3">
                    <div className="text-xs font-semibold text-slate-800 mb-2">
                      EmpatheticDialogues (32-Class Nuanced State)
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {result.emotion_analysis.empathetic_nuance.top_states.map((st) => (
                        <span key={st.label} className="badge-lavender">
                          {formatLabel(st.label)} · {(st.probability * 100).toFixed(1)}%
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="space-y-6">
          {/* Summary Metric Cards */}
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <MetricCard
              title="GoEmotions (28 labels)"
              value={goEval ? `${(goEval.test_metrics.micro_f1 * 100).toFixed(2)}%` : '—'}
              subtitle={`Macro-F1: ${goEval ? (goEval.test_metrics.macro_f1 * 100).toFixed(1) + '%' : '—'} · Hamming: ${goEval?.test_metrics.hamming_loss ?? '—'}`}
              meta={goEval ? `${goEval.train_rows.toLocaleString()} train / ${goEval.test_rows.toLocaleString()} test` : ''}
            />
            <MetricCard
              title="DAIR.AI Emotion (6 classes)"
              value={dairEval ? `${(dairEval.test_metrics.accuracy * 100).toFixed(2)}%` : '—'}
              subtitle={`Macro-F1: ${dairEval ? (dairEval.test_metrics.macro_f1 * 100).toFixed(1) + '%' : '—'}`}
              meta={dairEval ? `Selected: ${dairEval.selected_model}` : ''}
            />
            <MetricCard
              title="EmpatheticDialogues (32)"
              value={edEval ? `${(edEval.test_metrics.top3_accuracy * 100).toFixed(2)}%` : '—'}
              subtitle={`Top-1 Acc: ${edEval ? (edEval.test_metrics.accuracy * 100).toFixed(1) + '%' : '—'}`}
              meta={edEval ? `${edEval.train_rows.toLocaleString()} convs trained` : ''}
            />
            <MetricCard
              title="Support Requirement (7)"
              value={reqEval ? `${(reqEval.cv_metrics.macro_f1 * 100).toFixed(2)}%` : '—'}
              subtitle={`5-Fold CV Accuracy: ${reqEval ? (reqEval.cv_metrics.accuracy * 100).toFixed(1) + '%' : '—'}`}
              meta={reqEval ? `${reqEval.total_rows} manually labelled rows` : ''}
            />
          </div>

          {/* Model Comparison Tables */}
          {goEval && (
            <div className="glass-card p-6 space-y-3 overflow-x-auto">
              <h2 className="font-bold text-slate-900">GoEmotions Multi-Label Model Comparison (Untouched Test Set)</h2>
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-calm-100 text-slate-500">
                    <th className="py-2 pr-4">Model</th>
                    <th className="py-2 px-3">Micro-F1</th>
                    <th className="py-2 px-3">Macro-F1</th>
                    <th className="py-2 px-3">Samples-F1</th>
                    <th className="py-2 pl-3">Hamming Loss</th>
                  </tr>
                </thead>
                <tbody>
                  {goEval.comparison.map((row) => (
                    <tr key={row.model} className="border-b border-slate-100 last:border-0">
                      <td className="py-2.5 pr-4 font-semibold text-slate-800">{row.model}</td>
                      <td className="py-2.5 px-3 font-mono">{(row.micro_f1 * 100).toFixed(2)}%</td>
                      <td className="py-2.5 px-3 font-mono">{(row.macro_f1 * 100).toFixed(2)}%</td>
                      <td className="py-2.5 px-3 font-mono">{(row.samples_f1 * 100).toFixed(2)}%</td>
                      <td className="py-2.5 pl-3 font-mono">{row.hamming_loss}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="text-[11px] text-slate-500">
                All numbers are real evaluations generated by <code className="bg-slate-100 px-1 rounded">backend/ml/train_models.py</code>. Multi-label 28-class F1 scores are naturally lower than 6-class single-label scores due to subtle overlap and class imbalance.
              </p>
            </div>
          )}

          {dairEval && (
            <div className="glass-card p-6 space-y-3 overflow-x-auto">
              <h2 className="font-bold text-slate-900">DAIR.AI 6-Class Model Comparison</h2>
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-calm-100 text-slate-500">
                    <th className="py-2 pr-4">Model</th>
                    <th className="py-2 px-3">Val Macro-F1</th>
                    <th className="py-2 px-3">Test Accuracy</th>
                    <th className="py-2 px-3">Test Macro-F1</th>
                    <th className="py-2 pl-3">Weighted-F1</th>
                  </tr>
                </thead>
                <tbody>
                  {dairEval.comparison.map((row) => (
                    <tr key={row.model} className="border-b border-slate-100 last:border-0">
                      <td className="py-2.5 pr-4 font-semibold text-slate-800">{row.model}</td>
                      <td className="py-2.5 px-3 font-mono">{(row.val_macro_f1 * 100).toFixed(2)}%</td>
                      <td className="py-2.5 px-3 font-mono">{(row.test_accuracy * 100).toFixed(2)}%</td>
                      <td className="py-2.5 px-3 font-mono">{(row.test_macro_f1 * 100).toFixed(2)}%</td>
                      <td className="py-2.5 pl-3 font-mono">{(row.test_weighted_f1 * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function MetricCard({ title, value, subtitle, meta }) {
  return (
    <div className="glass-card p-5 space-y-1">
      <div className="text-xs font-semibold text-slate-500">{title}</div>
      <div className="text-2xl font-extrabold text-calm-800">{value}</div>
      <div className="text-xs text-slate-600">{subtitle}</div>
      {meta && <div className="text-[11px] text-slate-400 pt-1">{meta}</div>}
    </div>
  )
}
