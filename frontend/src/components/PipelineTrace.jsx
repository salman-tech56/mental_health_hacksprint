import React from 'react'
import { CheckCircle2, AlertTriangle, HelpCircle, Sparkles } from 'lucide-react'

const STAGE_STYLES = {
  complete: 'bg-emerald-50 border-emerald-200 text-emerald-800',
  clear: 'bg-emerald-50 border-emerald-200 text-emerald-800',
  skipped_clear: 'bg-calm-50 border-calm-200 text-calm-800',
  prompting: 'bg-lavender-100 border-lavender-300 text-lavender-800',
  caution: 'bg-amber-50 border-amber-200 text-amber-800',
  flagged: 'bg-rose-50 border-rose-200 text-rose-800',
  reassessed: 'bg-indigo-50 border-indigo-200 text-indigo-800',
}

export default function PipelineTrace({ stages = [] }) {
  if (!stages.length) return null
  return (
    <div className="flex flex-wrap gap-2" aria-label="AI workflow pipeline trace">
      {stages.map((s) => {
        const style = STAGE_STYLES[s.status] || 'bg-slate-50 border-slate-200 text-slate-700'
        const Icon =
          s.status === 'flagged' || s.status === 'caution'
            ? AlertTriangle
            : s.status === 'prompting'
              ? HelpCircle
              : s.status === 'reassessed'
                ? Sparkles
                : CheckCircle2
        return (
          <div
            key={s.stage}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-medium ${style}`}
            title={s.summary}
          >
            <Icon className="h-3 w-3 shrink-0" />
            <span className="font-bold tracking-wide">{s.stage}</span>
            <span className="opacity-80 hidden sm:inline">· {s.summary}</span>
          </div>
        )
      })}
    </div>
  )
}
