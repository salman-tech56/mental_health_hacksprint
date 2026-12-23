import React, { useEffect, useRef, useState } from 'react'
import { useLocation } from 'react-router-dom'
import {
  AlertTriangle,
  BookOpen,
  Bot,
  ChevronDown,
  ChevronUp,
  HelpCircle,
  Loader2,
  Mic,
  MessageSquareText,
  RefreshCw,
  ScanFace,
  Send,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  User,
} from 'lucide-react'
import { api } from '../api/client.js'
import PipelineTrace from '../components/PipelineTrace.jsx'
import CameraPanel from '../components/CameraPanel.jsx'
import VoicePanel from '../components/VoicePanel.jsx'
import { formatLabel } from '../utils/helpers.js'

const FEEDBACK_REASONS = [
  { id: 'too_overwhelming', label: 'Too overwhelming right now' },
  { id: 'too_generic', label: 'Feels too generic' },
  { id: 'wanted_action', label: 'I want concrete action steps' },
  { id: 'not_what_i_needed', label: 'Not the kind of help I need' },
]

export default function ChatPage() {
  const location = useLocation()
  const bottomRef = useRef(null)
  const initializedPrompt = useRef(false)

  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [activeMode, setActiveMode] = useState('text')
  const [cameraExpression, setCameraExpression] = useState(null)
  const [voiceResult, setVoiceResult] = useState(null)
  const [latestTextEmotionResult, setLatestTextEmotionResult] = useState(null)
  const [liveFusion, setLiveFusion] = useState(null)
  const [feedbackConsent, setFeedbackConsent] = useState(true)
  const [expandedTraceId, setExpandedTraceId] = useState(null)
  const [feedbackOpenId, setFeedbackOpenId] = useState(null)
  const [feedbackReason, setFeedbackReason] = useState('too_overwhelming')
  const [feedbackBusyId, setFeedbackBusyId] = useState(null)
  const [clarifyInputs, setClarifyInputs] = useState({})

  useEffect(() => {
    const initPrompt = location.state?.initialPrompt
    if (initPrompt && !initializedPrompt.current) {
      initializedPrompt.current = true
      sendMessage(initPrompt)
    }
  }, [location.state])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  // Recompute live multimodal fusion whenever any modality updates
  useEffect(() => {
    if (!latestTextEmotionResult && !cameraExpression && !voiceResult) {
      setLiveFusion(null)
      return
    }
    api
      .fuseModalities({
        text_emotion: latestTextEmotionResult || undefined,
        camera_expression: cameraExpression || undefined,
        voice_emotion: voiceResult || undefined,
      })
      .then(setLiveFusion)
      .catch(() => {})
  }, [latestTextEmotionResult, cameraExpression, voiceResult])

  async function sendMessage(textOverride, options = {}) {
    const raw = (textOverride ?? input).trim()
    if (!raw) {
      setError('Please enter a message describing how you feel or what happened.')
      return
    }
    setError('')
    setLoading(true)
    if (!textOverride) setInput('')

    const userMsgId = `u_${Date.now()}`
    setMessages((prev) => [
      ...prev,
      {
        id: userMsgId,
        role: 'user',
        text: options.displayText || raw,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
    ])

    try {
      const result = await api.analyze({
        text: raw,
        clarification_answer: options.clarificationAnswer || undefined,
        override_requirement: options.overrideRequirement || undefined,
        camera_expression: cameraExpression || undefined,
        voice_emotion: voiceResult || undefined,
      })

      const botMsgId = `b_${Date.now() + 1}`
      setLatestTextEmotionResult(result.emotion_analysis || null)
      setExpandedTraceId(botMsgId)
      setMessages((prev) => [
        ...prev,
        {
          id: botMsgId,
          role: 'assistant',
          sourceText: raw,
          result,
          triedRequirements: [result.requirement_analysis?.primary_requirement].filter(Boolean),
          excludedResourceIds: [result.recommendation?.primary_resource_id].filter((x) => x != null),
          feedbackState: null,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        },
      ])
    } catch (err) {
      setError(err.message || 'Could not reach the AI backend.')
    } finally {
      setLoading(false)
    }
  }

  async function handleHelpful(msg) {
    setFeedbackBusyId(msg.id)
    try {
      await api.submitFeedback({
        text: msg.sourceText,
        helpful: true,
        reason: 'helpful',
        predicted_emotion: msg.result.emotion_analysis?.primary_emotion,
        context_domain: msg.result.context_analysis?.primary_domain,
        previous_requirement: msg.result.requirement_analysis?.primary_requirement,
        resource_id: msg.result.recommendation?.primary_resource_id,
        consent_given: feedbackConsent,
      })
      setMessages((prev) =>
        prev.map((m) => (m.id === msg.id ? { ...m, feedbackState: 'helpful' } : m)),
      )
      setFeedbackOpenId(null)
    } catch (err) {
      setError(err.message || 'Feedback submission failed.')
    } finally {
      setFeedbackBusyId(null)
    }
  }

  async function handleReassess(msg) {
    setFeedbackBusyId(msg.id)
    setError('')
    try {
      const resp = await api.submitFeedback({
        text: msg.sourceText,
        helpful: false,
        reason: feedbackReason,
        predicted_emotion: msg.result.emotion_analysis?.primary_emotion,
        context_domain: msg.result.context_analysis?.primary_domain,
        previous_requirement: msg.result.requirement_analysis?.primary_requirement,
        tried_requirements: msg.triedRequirements || [],
        excluded_resource_ids: msg.excludedResourceIds || [],
        resource_id: msg.result.recommendation?.primary_resource_id,
        consent_given: feedbackConsent,
        camera_expression: cameraExpression || undefined,
      })

      setMessages((prev) =>
        prev.map((m) => (m.id === msg.id ? { ...m, feedbackState: 'reassessed' } : m)),
      )
      setFeedbackOpenId(null)

      if (resp.alternative_recommendation) {
        const alt = resp.alternative_recommendation
        const altId = `b_${Date.now() + 2}`
        setExpandedTraceId(altId)
        setMessages((prev) => [
          ...prev,
          {
            id: altId,
            role: 'assistant',
            sourceText: msg.sourceText,
            result: alt,
            triedRequirements: Array.from(
              new Set([
                ...(msg.triedRequirements || []),
                alt.requirement_analysis?.primary_requirement,
              ].filter(Boolean)),
            ),
            excludedResourceIds: Array.from(
              new Set([
                ...(msg.excludedResourceIds || []),
                alt.recommendation?.primary_resource_id,
              ].filter((x) => x != null)),
            ),
            feedbackState: null,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          },
        ])
      }
    } catch (err) {
      setError(err.message || 'Reassessment failed.')
    } finally {
      setFeedbackBusyId(null)
    }
  }

  function handleClarifyReply(msg) {
    const reply = (clarifyInputs[msg.id] || '').trim()
    if (!reply) return
    setClarifyInputs((prev) => ({ ...prev, [msg.id]: '' }))
    sendMessage(msg.sourceText, {
      clarificationAnswer: reply,
      displayText: reply,
    })
  }

  return (
    <div className="grid lg:grid-cols-12 gap-6 items-start">
      {/* Main Chat Workspace */}
      <div className="lg:col-span-8 flex flex-col glass-card overflow-hidden min-h-[74vh]">
        {/* Header */}
        <div className="px-5 py-4 border-b border-calm-100 bg-white/90 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="font-bold text-slate-900 text-lg">AI Emotional Support Workspace</h1>
            <p className="text-xs text-slate-500 flex items-center gap-1.5 mt-0.5">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
              Session lives in browser memory only — nothing is saved unless you opt in to anonymized feedback.
            </p>
          </div>
          {messages.length > 0 && (
            <button
              type="button"
              onClick={() => {
                setMessages([])
                setError('')
                setLatestTextEmotionResult(null)
              }}
              className="btn-secondary text-xs py-1.5 px-3"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear Session
            </button>
          )}
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5 bg-gradient-to-b from-calm-50/40 to-lavender-50/30">
          {messages.length === 0 && (
            <div className="py-12 text-center max-w-lg mx-auto space-y-4">
              <div className="h-14 w-14 mx-auto rounded-2xl bg-gradient-to-br from-calm-500 to-lavender-500 text-white flex items-center justify-center shadow-soft">
                <Bot className="h-7 w-7" />
              </div>
              <h2 className="font-bold text-slate-900 text-lg">How are you doing today?</h2>
              <p className="text-sm text-slate-600 leading-relaxed">
                Share what is on your mind in your own words. CalmPath will detect expressed emotions with its trained ML model, understand the context, identify what support you need, retrieve curated resources, and adapt if a suggestion isn&apos;t helpful.
              </p>
              <div className="flex flex-wrap justify-center gap-2 pt-2">
                {[
                  "I'm stressed because I have too many assignments and exams.",
                  'Why do I procrastinate even when I care about my grades?',
                  'I just want someone to listen — I feel really lonely tonight.',
                  'I feel off today and am not sure why.',
                ].map((sample) => (
                  <button
                    key={sample}
                    type="button"
                    onClick={() => sendMessage(sample)}
                    className="rounded-full border border-calm-200 bg-white px-3.5 py-1.5 text-xs font-medium text-calm-700 hover:bg-calm-50 hover:border-calm-300 transition-colors"
                  >
                    {sample}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m) =>
            m.role === 'user' ? (
              <div key={m.id} className="flex justify-end gap-2.5 animate-fade-up">
                <div className="max-w-[82%] rounded-2xl rounded-tr-sm bg-gradient-to-r from-calm-600 to-lavender-600 px-4 py-3 text-sm text-white shadow-sm">
                  <p className="leading-relaxed whitespace-pre-wrap">{m.text}</p>
                  <div className="text-[10px] text-white/75 mt-1 text-right">{m.timestamp}</div>
                </div>
                <div className="h-8 w-8 rounded-full bg-calm-100 text-calm-700 flex items-center justify-center shrink-0">
                  <User className="h-4 w-4" />
                </div>
              </div>
            ) : (
              <AssistantCard
                key={m.id}
                msg={m}
                traceExpanded={expandedTraceId === m.id}
                onToggleTrace={() => setExpandedTraceId((id) => (id === m.id ? null : m.id))}
                feedbackOpen={feedbackOpenId === m.id}
                onToggleFeedback={() => setFeedbackOpenId((id) => (id === m.id ? null : m.id))}
                feedbackReason={feedbackReason}
                setFeedbackReason={setFeedbackReason}
                feedbackBusy={feedbackBusyId === m.id}
                onHelpful={() => handleHelpful(m)}
                onReassess={() => handleReassess(m)}
                clarifyValue={clarifyInputs[m.id] || ''}
                onClarifyChange={(v) => setClarifyInputs((prev) => ({ ...prev, [m.id]: v }))}
                onClarifySubmit={() => handleClarifyReply(m)}
              />
            ),
          )}

          {loading && (
            <div className="flex items-center gap-3 text-sm text-calm-700 bg-white/90 border border-calm-100 rounded-2xl px-4 py-3 w-fit shadow-sm">
              <Loader2 className="h-4 w-4 animate-spin text-lavender-600" />
              Running ML emotion detection, context analysis &amp; SQLite retrieval…
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        {/* Input Form */}
        <div className="border-t border-calm-100 bg-white p-4 space-y-2">
          {error && (
            <div className="rounded-xl bg-rose-50 border border-rose-200 px-3 py-2 text-xs text-rose-700 flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault()
              sendMessage()
            }}
            className="flex gap-2 items-end"
          >
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  sendMessage()
                }
              }}
              rows={2}
              placeholder="Write how you're feeling or describe what's on your mind… (Enter to send)"
              aria-label="Message input"
              className="flex-1 resize-none rounded-xl border border-calm-200 bg-calm-50/40 px-3.5 py-2.5 text-sm text-slate-800 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-calm-400 focus:border-calm-400"
            />
            <button type="submit" disabled={loading || !input.trim()} className="btn-primary h-11 px-5 shrink-0">
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              Send
            </button>
          </form>
        </div>
      </div>

      {/* Right Sidebar: 3 Distinct Input Modes + Combined Multimodal Fusion */}
      <aside className="lg:col-span-4 space-y-4">
        <div className="glass-card p-2 grid grid-cols-3 gap-1" role="tablist" aria-label="Emotion input modes">
          {[
            { id: 'text', label: 'Text', icon: MessageSquareText, active: Boolean(latestTextEmotionResult) },
            { id: 'face', label: 'Face', icon: ScanFace, active: Boolean(cameraExpression) },
            { id: 'voice', label: 'Voice', icon: Mic, active: Boolean(voiceResult?.ok) },
          ].map(({ id, label, icon: Icon, active }) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={activeMode === id}
              onClick={() => setActiveMode(id)}
              className={`relative inline-flex flex-col items-center justify-center gap-1 rounded-xl py-2 px-2 text-xs font-semibold transition-all ${
                activeMode === id
                  ? 'bg-gradient-to-br from-calm-600 to-lavender-600 text-white shadow-sm'
                  : 'text-slate-600 hover:bg-calm-50'
              }`}
            >
              <Icon className="h-4 w-4" />
              <span>{label}</span>
              {active && (
                <span
                  className={`absolute top-1.5 right-1.5 h-2 w-2 rounded-full ${
                    activeMode === id ? 'bg-emerald-300' : 'bg-emerald-500'
                  }`}
                  title={`${label} modality active`}
                />
              )}
            </button>
          ))}
        </div>

        {/* Mode Panel: Text Analysis */}
        <div className={activeMode === 'text' ? 'block' : 'hidden'}>
          <div className="glass-card p-5 space-y-3">
            <div className="flex items-center gap-2">
              <MessageSquareText className="h-4 w-4 text-calm-600" />
              <h3 className="font-semibold text-slate-900 text-sm">Text Analysis</h3>
              <span className="badge-calm text-[10px]">Primary Priority</span>
            </div>
            <p className="text-xs text-slate-500 leading-relaxed">
              Type any message on the left to run GoEmotions multi-label NLP (28 emotions), context understanding, support requirement identification, and SQLite retrieval.
            </p>
            {latestTextEmotionResult ? (
              <div className="rounded-xl bg-calm-50/70 border border-calm-100 p-3 text-xs space-y-1">
                <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">Latest Text Prediction</div>
                <div className="font-bold text-calm-800 text-sm">
                  {formatLabel(latestTextEmotionResult.primary_emotion)} (
                  {Math.round((latestTextEmotionResult.primary_probability || 0) * 100)}%)
                </div>
                <div className="text-[11px] text-slate-600">
                  Valence: {formatLabel(latestTextEmotionResult.valence)} ·{' '}
                  {latestTextEmotionResult.is_multi_label ? 'Multi-label detected' : 'Single dominant label'}
                </div>
              </div>
            ) : (
              <div className="text-[11px] text-slate-400 italic">No text analyzed yet in this session.</div>
            )}
            <p className="text-[11px] text-slate-500">
              Tip: Optionally switch to <strong>Face</strong> or <strong>Voice</strong> above to include additional cues before sending a message.
            </p>
          </div>
        </div>

        {/* Mode Panel: Facial Expression Analysis */}
        <div className={activeMode === 'face' ? 'block' : 'hidden'}>
          <CameraPanel
            textEmotion={latestTextEmotionResult?.primary_emotion || ''}
            onExpressionDetected={setCameraExpression}
          />
        </div>

        {/* Mode Panel: Voice Emotion Analysis */}
        <div className={activeMode === 'voice' ? 'block' : 'hidden'}>
          <VoicePanel
            onVoiceDetected={setVoiceResult}
            currentResult={voiceResult}
          />
        </div>

        {/* Combined Multimodal Assessment Card */}
        {liveFusion && liveFusion.modality_count > 0 && (
          <div className="glass-card p-5 space-y-3 border-lavender-200/80 bg-gradient-to-br from-calm-50/80 to-lavender-50/80">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-bold text-slate-900 text-sm">
                <Sparkles className="h-4 w-4 text-lavender-600" />
                Combined Assessment
              </div>
              <span className="badge-lavender text-[10px]">
                {liveFusion.modality_count}/3 active
              </span>
            </div>

            <div className="space-y-1.5">
              {liveFusion.modalities.map((mod) => (
                <div
                  key={mod.modality}
                  className="flex items-center justify-between rounded-lg bg-white/90 border border-slate-100 px-3 py-1.5 text-xs"
                >
                  <div>
                    <span className="font-bold text-slate-800 capitalize">{mod.modality}</span>
                    <span className="text-slate-500 ml-1.5">{formatLabel(mod.label)}</span>
                  </div>
                  <span className="font-mono text-[11px] text-calm-700 font-semibold">
                    {Math.round(mod.confidence * 100)}% · w:{Math.round(mod.normalized_weight * 100)}%
                  </span>
                </div>
              ))}
            </div>

            <div className="rounded-xl bg-white/90 border border-lavender-100 p-3 text-xs space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                  Integrated Emotion Estimate
                </span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                    liveFusion.agreement_status === 'consistent'
                      ? 'bg-emerald-50 text-emerald-700'
                      : liveFusion.agreement_status === 'divergent'
                        ? 'bg-amber-50 text-amber-800'
                        : 'bg-calm-50 text-calm-700'
                  }`}
                >
                  {formatLabel(liveFusion.agreement_status)}
                </span>
              </div>
              <div className="font-bold text-lavender-900 text-sm">
                {liveFusion.integrated_group_label} ({Math.round(liveFusion.integrated_confidence * 100)}%)
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed">{liveFusion.explanation}</p>
            </div>

            {liveFusion.differences?.length > 0 && (
              <div className="text-[11px] text-amber-900 bg-amber-50 border border-amber-200 rounded-lg p-2.5 space-y-1">
                <div className="font-semibold">Cross-Modality Differences</div>
                {liveFusion.differences.map((d, i) => (
                  <div key={i}>{d}</div>
                ))}
              </div>
            )}
          </div>
        )}

        <div className="glass-card p-5 space-y-3">
          <h3 className="font-semibold text-slate-900 text-sm">Feedback Privacy Setting</h3>
          <label className="flex items-start gap-2.5 text-xs text-slate-600 cursor-pointer">
            <input
              type="checkbox"
              checked={feedbackConsent}
              onChange={(e) => setFeedbackConsent(e.target.checked)}
              className="mt-0.5 rounded border-calm-300 text-calm-600 focus:ring-calm-500"
            />
            <span>
              Allow saving <strong>anonymized</strong> helpful/not-helpful ratings (emotion, context, requirement — <em>never</em> your message text) to SQLite to track system quality.
            </span>
          </label>
        </div>
      </aside>
    </div>
  )
}

function AssistantCard({
  msg,
  traceExpanded,
  onToggleTrace,
  feedbackOpen,
  onToggleFeedback,
  feedbackReason,
  setFeedbackReason,
  feedbackBusy,
  onHelpful,
  onReassess,
  clarifyValue,
  onClarifyChange,
  onClarifySubmit,
}) {
  const { result } = msg
  const emo = result.emotion_analysis
  const ctx = result.context_analysis
  const req = result.requirement_analysis
  const rec = result.recommendation
  const safety = result.safety
  const check = result.check_stage
  const isCrisis = safety?.risk_level === 'crisis'

  return (
    <div className="flex gap-2.5 animate-fade-up">
      <div className="h-8 w-8 rounded-full bg-gradient-to-br from-calm-500 to-lavender-500 text-white flex items-center justify-center shrink-0 mt-0.5">
        <Bot className="h-4 w-4" />
      </div>

      <div className="flex-1 min-w-0 space-y-3">
        {/* Crisis Banner */}
        {isCrisis && (
          <div className="rounded-2xl border-2 border-rose-300 bg-rose-50 p-4 space-y-3">
            <div className="flex items-center gap-2 text-rose-800 font-bold text-sm">
              <AlertTriangle className="h-5 w-5 shrink-0" />
              Immediate Safety &amp; Crisis Support
            </div>
            <p className="text-xs text-rose-900 leading-relaxed">{safety.message}</p>
            <div className="grid sm:grid-cols-2 gap-2">
              {safety.emergency_resources?.slice(0, 4).map((r) => (
                <div key={r.name} className="rounded-xl bg-white border border-rose-200 p-2.5 text-xs">
                  <div className="font-bold text-slate-900">{r.region}: {r.contact}</div>
                  <div className="text-slate-600">{r.name}</div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Main Recommendation Bubble */}
        <div className="rounded-2xl rounded-tl-sm bg-white border border-calm-100 shadow-card p-5 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-1.5 mb-1.5">
                <span className="badge-calm">{formatLabel(emo?.primary_emotion)}</span>
                <span className="badge-lavender">{ctx?.display_name}</span>
                <span className="inline-flex items-center rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
                  {req?.display_name}
                </span>
                {rec?.is_reassessment && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-indigo-100 px-2 py-0.5 text-[10px] font-bold text-indigo-800">
                    <RefreshCw className="h-2.5 w-2.5" /> Reassessed
                  </span>
                )}
              </div>
              <h3 className="font-bold text-slate-900 text-base">{rec?.headline}</h3>
            </div>
            <span className="text-[10px] text-slate-400">{msg.timestamp}</span>
          </div>

          <p className="text-sm text-slate-700 leading-relaxed">{rec?.reflection}</p>

          {/* Optional Multimodal Fusion Summary */}
          {result.multimodal_fusion?.modality_count > 1 && (
            <div className="rounded-xl bg-lavender-50/80 border border-lavender-200 p-3 text-xs text-lavender-900 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold">
                  Multimodal Fusion ({result.multimodal_fusion.fusion_mode})
                </span>
                <span className="badge-lavender text-[10px]">
                  {formatLabel(result.multimodal_fusion.agreement_status)}
                </span>
              </div>
              <p className="leading-relaxed">{result.multimodal_fusion.explanation}</p>
              {result.multimodal_fusion.differences?.length > 0 && (
                <ul className="list-disc pl-4 text-[11px] text-amber-900 space-y-0.5">
                  {result.multimodal_fusion.differences.map((d, i) => (
                    <li key={i}>{d}</li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {/* Action Steps */}
          {rec?.action_steps?.length > 0 && (
            <div className="rounded-xl bg-calm-50/70 border border-calm-100 p-4 space-y-2">
              <div className="text-xs font-bold uppercase tracking-wide text-calm-800">
                Personalised Support Steps
              </div>
              <ul className="space-y-1.5 text-xs sm:text-sm text-slate-700">
                {rec.action_steps.map((step, i) => (
                  <li key={i} className="leading-relaxed flex gap-2">
                    <span className="text-calm-600 font-bold shrink-0">•</span>
                    <span>{step}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Follow-up Clarifying Question */}
          {check?.needs_followup_question && check?.followup_question && (
            <div className="rounded-xl bg-lavender-50 border border-lavender-200 p-4 space-y-2.5">
              <div className="flex items-center gap-1.5 text-xs font-bold text-lavender-800">
                <HelpCircle className="h-4 w-4" />
                Quick Clarification Question
              </div>
              <p className="text-xs sm:text-sm text-slate-700 leading-relaxed">{check.followup_question}</p>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={clarifyValue}
                  onChange={(e) => onClarifyChange(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && onClarifySubmit()}
                  placeholder="Answer briefly so I can tailor support better…"
                  className="flex-1 rounded-lg border border-lavender-300 bg-white px-3 py-1.5 text-xs focus:outline-none focus:ring-2 focus:ring-lavender-400"
                />
                <button
                  type="button"
                  onClick={onClarifySubmit}
                  disabled={!clarifyValue.trim()}
                  className="btn-primary text-xs py-1.5 px-3"
                >
                  Reply
                </button>
              </div>
            </div>
          )}

          <p className="text-xs italic text-slate-600 border-l-2 border-lavender-300 pl-3">
            {rec?.encouragement}
          </p>

          {/* Elevated Non-Crisis Professional Guidance */}
          {!isCrisis && rec?.professional_resources?.length > 0 && (
            <div className="rounded-xl bg-amber-50 border border-amber-200 p-3 text-xs space-y-1.5">
              <div className="font-semibold text-amber-900">Helpful Professional Support Options</div>
              {rec.professional_resources.slice(0, 3).map((r) => (
                <div key={r.name} className="text-amber-800">
                  <strong>{r.region}</strong> — {r.name}: <span className="font-semibold">{r.contact}</span>
                </div>
              ))}
            </div>
          )}

          {/* Pipeline Trace Accordion */}
          <div className="border-t border-slate-100 pt-3">
            <button
              type="button"
              onClick={onToggleTrace}
              className="flex items-center justify-between w-full text-xs font-semibold text-slate-600 hover:text-calm-700"
            >
              <span>Inspect AI/ML Pipeline &amp; Retrieved SQLite Resources</span>
              {traceExpanded ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            </button>

            {traceExpanded && (
              <div className="mt-3 space-y-3 text-xs">
                <PipelineTrace stages={result.workflow_stages} />

                <div className="grid sm:grid-cols-2 gap-3">
                  <div className="rounded-xl border border-slate-100 bg-slate-50/70 p-3 space-y-1.5">
                    <div className="font-bold text-slate-800">ML Emotion Probabilities</div>
                    {emo?.top_probabilities?.slice(0, 4).map((e) => (
                      <div key={e.label} className="space-y-0.5">
                        <div className="flex justify-between text-[11px]">
                          <span className={e.above_threshold ? 'font-bold text-calm-800' : 'text-slate-600'}>
                            {formatLabel(e.label)} {e.above_threshold ? '✓' : ''}
                          </span>
                          <span className="font-mono">{(e.probability * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-slate-200 overflow-hidden">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-calm-500 to-lavender-500"
                            style={{ width: `${Math.min(100, e.probability * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                    {emo?.empathetic_nuance?.top_states?.[0] && (
                      <div className="text-[10px] text-slate-500 pt-1">
                        EmpatheticDialogues nuance: <strong>{formatLabel(emo.empathetic_nuance.top_states[0].label)}</strong>
                      </div>
                    )}
                  </div>

                  <div className="rounded-xl border border-slate-100 bg-slate-50/70 p-3 space-y-1">
                    <div className="font-bold text-slate-800">Context Understanding</div>
                    <div><span className="text-slate-500">Domain:</span> <strong>{ctx?.display_name}</strong></div>
                    <div><span className="text-slate-500">Problem:</span> {ctx?.main_problem}</div>
                    <div><span className="text-slate-500">Timeframe:</span> {ctx?.relevant_circumstances?.timeframe?.join(', ')}</div>
                    <div><span className="text-slate-500">Intensity:</span> {ctx?.relevant_circumstances?.perceived_intensity}</div>
                    {ctx?.key_details?.length > 0 && (
                      <div className="flex flex-wrap gap-1 pt-1">
                        {ctx.key_details.slice(0, 6).map((d) => (
                          <span key={d} className="rounded bg-white border border-slate-200 px-1.5 py-0.5 text-[10px] text-slate-600">
                            {d}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

                {result.retrieved_resources?.length > 0 && (
                  <div className="rounded-xl border border-slate-100 bg-slate-50/70 p-3 space-y-1.5">
                    <div className="font-bold text-slate-800 flex items-center gap-1.5">
                      <BookOpen className="h-3.5 w-3.5 text-calm-600" />
                      Retrieved from SQLite Knowledge Base
                    </div>
                    {result.retrieved_resources.map((res) => (
                      <div key={res.id} className="flex items-start justify-between gap-2 text-[11px] bg-white rounded-lg border border-slate-100 p-2">
                        <div>
                          <div className="font-semibold text-slate-800">{res.title}</div>
                          <div className="text-slate-500">{res.summary}</div>
                        </div>
                        <span className="badge-calm shrink-0 text-[10px]">
                          {Math.round((res.relevance_score || 0) * 100)}%
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Feedback & Reassessment Controls */}
          <div className="border-t border-slate-100 pt-3 flex flex-wrap items-center justify-between gap-2">
            {msg.feedbackState === 'helpful' ? (
              <span className="text-xs font-semibold text-emerald-700">
                ✓ Thank you! Glad this felt helpful.
              </span>
            ) : msg.feedbackState === 'reassessed' ? (
              <span className="text-xs font-semibold text-indigo-700">
                ↻ Feedback applied — see the reassessed recommendation below.
              </span>
            ) : (
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs text-slate-500">Was this helpful?</span>
                <button
                  type="button"
                  disabled={feedbackBusy}
                  onClick={onHelpful}
                  className="inline-flex items-center gap-1 rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-xs font-semibold text-emerald-700 hover:bg-emerald-100"
                >
                  <ThumbsUp className="h-3 w-3" /> Yes
                </button>
                <button
                  type="button"
                  disabled={feedbackBusy}
                  onClick={onToggleFeedback}
                  className="inline-flex items-center gap-1 rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1 text-xs font-semibold text-amber-800 hover:bg-amber-100"
                >
                  <ThumbsDown className="h-3 w-3" /> Not quite
                </button>
              </div>
            )}
          </div>

          {feedbackOpen && (
            <div className="rounded-xl bg-amber-50/80 border border-amber-200 p-3.5 space-y-2.5 text-xs">
              <div className="font-semibold text-amber-900">
                Help CalmPath reassess — what felt off?
              </div>
              <div className="flex flex-wrap gap-1.5">
                {FEEDBACK_REASONS.map((r) => (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => setFeedbackReason(r.id)}
                    className={`rounded-full px-3 py-1 border font-medium transition-colors ${
                      feedbackReason === r.id
                        ? 'bg-amber-600 border-amber-600 text-white'
                        : 'bg-white border-amber-200 text-amber-900 hover:bg-amber-100'
                    }`}
                  >
                    {r.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                disabled={feedbackBusy}
                onClick={onReassess}
                className="btn-primary text-xs py-1.5 px-3.5"
              >
                {feedbackBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
                Generate Alternative Support
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
