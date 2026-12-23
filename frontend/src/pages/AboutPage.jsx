import React, { useEffect, useState } from 'react'
import { Cpu, Database, GitBranch, Layers, AlertCircle } from 'lucide-react'
import { api } from '../api/client.js'

export default function AboutPage() {
  const [info, setInfo] = useState(null)

  useEffect(() => {
    api.modelInfo().then(setInfo).catch(() => {})
  }, [])

  const stats = info?.dataset_stats

  return (
    <div className="space-y-8 animate-fade-up max-w-5xl mx-auto">
      <div className="space-y-2">
        <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">About CalmPath</h1>
        <p className="text-sm sm:text-base text-slate-600 leading-relaxed">
          An academic AI/ML engineering project demonstrating how genuine multi-label emotion classification,
          context understanding, support requirement identification, and hybrid knowledge retrieval work together
          to offer responsible, personalised emotional support.
        </p>
      </div>

      {/* Modular Architecture */}
      <section className="glass-card p-6 space-y-4">
        <div className="flex items-center gap-2">
          <Layers className="h-5 w-5 text-calm-600" />
          <h2 className="font-bold text-slate-900 text-lg">System Architecture</h2>
        </div>
        <div className="rounded-xl bg-gradient-to-r from-calm-50 to-lavender-50 border border-calm-100 p-4 text-center text-xs sm:text-sm font-bold text-calm-900 tracking-wide">
          DETECT → ASK → UNDERSTAND → CHECK → RETRIEVE → RECOMMEND
        </div>
        <div className="grid sm:grid-cols-2 gap-4 text-xs text-slate-600 leading-relaxed">
          <div className="rounded-xl border border-slate-100 bg-white p-4 space-y-1">
            <div className="font-bold text-slate-900 flex items-center gap-1.5">
              <Cpu className="h-4 w-4 text-calm-600" /> Separate ML &amp; Reasoning Modules
            </div>
            <p>
              Emotion classification, context understanding, support requirement identification, safety screening,
              knowledge retrieval, recommendation synthesis, and optional camera analysis live in dedicated Python
              modules under <code className="bg-slate-100 px-1 rounded">backend/app/</code>.
            </p>
          </div>
          <div className="rounded-xl border border-slate-100 bg-white p-4 space-y-1">
            <div className="font-bold text-slate-900 flex items-center gap-1.5">
              <GitBranch className="h-4 w-4 text-lavender-600" /> Feedback-Adaptive Loop
            </div>
            <p>
              When a user clicks <em>&ldquo;Not quite&rdquo;</em> and selects why (e.g., too overwhelming or too generic),
              CalmPath reassesses the support requirement, excludes the previous resource ID, retrieves a fresh
              SQLite match, and generates a genuinely different response.
            </p>
          </div>
        </div>
      </section>

      {/* Genuine Datasets */}
      <section className="glass-card p-6 space-y-4">
        <div className="flex items-center gap-2">
          <Database className="h-5 w-5 text-lavender-600" />
          <h2 className="font-bold text-slate-900 text-lg">Genuine Training Datasets</h2>
        </div>

        <div className="grid md:grid-cols-2 gap-4 text-xs">
          <div className="rounded-xl border border-calm-100 bg-calm-50/50 p-4 space-y-1.5">
            <div className="font-bold text-slate-900 text-sm">GoEmotions (Google Research)</div>
            <p className="text-slate-600">
              Primary multi-label emotion dataset with 27 fine-grained emotions + neutral.
              Trained with OneVsRest TF-IDF + LogisticRegression and dev-set threshold tuning.
            </p>
            {stats?.goemotions && (
              <div className="font-mono text-[11px] text-calm-800 pt-1">
                Train: {stats.goemotions.splits.train.final_rows.toLocaleString()} · Dev: {stats.goemotions.splits.dev.final_rows.toLocaleString()} · Test: {stats.goemotions.splits.test.final_rows.toLocaleString()}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-lavender-100 bg-lavender-50/50 p-4 space-y-1.5">
            <div className="font-bold text-slate-900 text-sm">DAIR.AI Emotion (HuggingFace)</div>
            <p className="text-slate-600">
              6-class single-label benchmark (sadness, joy, love, anger, fear, surprise).
              Compares ComplementNB, LogisticRegression, and Calibrated LinearSVC.
            </p>
            {stats?.dair_emotion && (
              <div className="font-mono text-[11px] text-lavender-800 pt-1">
                Train: {stats.dair_emotion.splits.train.final_rows.toLocaleString()} · Val: {stats.dair_emotion.splits.validation.final_rows.toLocaleString()} · Test: {stats.dair_emotion.splits.test.final_rows.toLocaleString()}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-indigo-100 bg-indigo-50/40 p-4 space-y-1.5">
            <div className="font-bold text-slate-900 text-sm">EmpatheticDialogues (Meta Research)</div>
            <p className="text-slate-600">
              32-class nuanced emotional situation corpus capturing states such as lonely, anxious,
              guilty, ashamed, devastated, and hopeful.
            </p>
            {stats?.empathetic_dialogues?.splits?.train && (
              <div className="font-mono text-[11px] text-indigo-800 pt-1">
                Train: {stats.empathetic_dialogues.splits.train.final_rows.toLocaleString()} · Test: {stats.empathetic_dialogues.splits.test.final_rows.toLocaleString()} conversations
              </div>
            )}
          </div>

          <div className="rounded-xl border border-emerald-100 bg-emerald-50/40 p-4 space-y-1.5">
            <div className="font-bold text-slate-900 text-sm">Support Requirement Dataset (Project-Authored)</div>
            <p className="text-slate-600">
              Manually labelled 140-row balanced dataset (20 per class) covering Encouragement, Practical Suggestions,
              Action Plan, Explanation, Clarification, Emotional Support, and Professional Resources. Evaluated with
              5-fold stratified cross-validation.
            </p>
            <div className="font-mono text-[11px] text-emerald-800 pt-1">
              Documented in backend/data/SUPPORT_REQUIREMENTS_README.md
            </div>
          </div>
        </div>
      </section>

      {/* Honest Limitations */}
      <section className="glass-card p-6 space-y-3 border-amber-200/80 bg-amber-50/40">
        <div className="flex items-center gap-2 text-amber-900 font-bold text-base">
          <AlertCircle className="h-5 w-5" />
          Honest Scope &amp; Limitations
        </div>
        <ul className="space-y-1.5 text-xs text-amber-950/85 list-disc pl-5 leading-relaxed">
          <li>Classical TF-IDF + linear models are fast, transparent, and reproducible, but can miss subtle sarcasm or complex metaphors compared to large transformer models.</li>
          <li>The Support Requirement dataset is a compact 140-example academic prototype; out-of-domain phrasing may trigger lower confidence and a clarifying follow-up question.</li>
          <li>Optional server-side facial expression classification requires <code className="bg-amber-100 px-1 rounded">opencv-python</code> and <code className="bg-amber-100 px-1 rounded">deepface</code> or <code className="bg-amber-100 px-1 rounded">fer</code> (best supported on Python 3.10–3.12).</li>
          <li>CalmPath is strictly a non-clinical emotional support tool and never replaces licensed mental health care.</li>
        </ul>
      </section>
    </div>
  )
}
