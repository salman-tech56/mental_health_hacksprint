import React, { useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  AudioLines,
  Loader2,
  Mic,
  MicOff,
  ShieldAlert,
  Square,
  Waves,
} from 'lucide-react'
import { api } from '../api/client.js'
import { formatLabel } from '../utils/helpers.js'

const MAX_RECORD_SECONDS = 30

function pickSupportedMimeType() {
  if (typeof MediaRecorder === 'undefined') return ''
  const candidates = [
    'audio/webm;codecs=opus',
    'audio/webm',
    'audio/ogg;codecs=opus',
    'audio/mp4',
  ]
  for (const type of candidates) {
    if (MediaRecorder.isTypeSupported(type)) return type
  }
  return ''
}

export default function VoicePanel({ onVoiceDetected, currentResult }) {
  const recorderRef = useRef(null)
  const streamRef = useRef(null)
  const chunksRef = useRef([])
  const timerRef = useRef(null)

  const [voiceStatus, setVoiceStatus] = useState(null)
  const [showConsent, setShowConsent] = useState(false)
  const [consentGiven, setConsentGiven] = useState(false)
  const [recording, setRecording] = useState(false)
  const [durationSec, setDurationSec] = useState(0)
  const [audioBlob, setAudioBlob] = useState(null)
  const [audioUrl, setAudioUrl] = useState('')
  const [analyzing, setAnalyzing] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(currentResult || null)

  useEffect(() => {
    api.voiceStatus().then(setVoiceStatus).catch(() => {})
    return () => {
      cleanupStream()
      if (timerRef.current) clearInterval(timerRef.current)
    }
  }, [])

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    }
  }, [audioUrl])

  function cleanupStream() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
  }

  async function requestMicAndStart() {
    setShowConsent(false)
    setConsentGiven(true)
    setError('')
    setResult(null)
    if (audioUrl) {
      URL.revokeObjectURL(audioUrl)
      setAudioUrl('')
    }
    setAudioBlob(null)

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setError('Microphone API (getUserMedia) is unavailable in this browser.')
      return
    }
    if (typeof MediaRecorder === 'undefined') {
      setError('Browser MediaRecorder API is not supported on this device.')
      return
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false })
      streamRef.current = stream
      const mimeType = pickSupportedMimeType()
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream)

      chunksRef.current = []
      recorder.ondataavailable = (evt) => {
        if (evt.data && evt.data.size > 0) {
          chunksRef.current.push(evt.data)
        }
      }
      recorder.onstop = () => {
        const blob = new Blob(chunksRef.current, {
          type: recorder.mimeType || mimeType || 'audio/webm',
        })
        setAudioBlob(blob)
        const url = URL.createObjectURL(blob)
        setAudioUrl(url)
        cleanupStream()
      }

      recorderRef.current = recorder
      recorder.start()
      setRecording(true)
      setDurationSec(0)
      timerRef.current = setInterval(() => {
        setDurationSec((prev) => {
          const next = prev + 1
          if (next >= MAX_RECORD_SECONDS) {
            stopRecording()
          }
          return next
        })
      }, 1000)
    } catch (err) {
      if (err && (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError')) {
        setError('Microphone permission was denied. Text and camera modes continue working normally.')
      } else if (err && (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError')) {
        setError('No microphone device was found on this system.')
      } else {
        setError(`Could not access microphone: ${err?.message || 'Unknown error'}`)
      }
      cleanupStream()
    }
  }

  function handleStartClick() {
    if (!consentGiven) {
      setShowConsent(true)
    } else {
      requestMicAndStart()
    }
  }

  function stopRecording() {
    if (timerRef.current) {
      clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.stop()
    }
    setRecording(false)
  }

  async function handleAnalyzeVoice() {
    if (!audioBlob) {
      setError('Record a short voice clip first (at least 1 second).')
      return
    }
    setAnalyzing(true)
    setError('')
    try {
      const res = await api.analyzeVoice(audioBlob, true)
      if (!res.ok) {
        setError(res.error || 'Could not analyze voice recording.')
        setResult(null)
        if (onVoiceDetected) onVoiceDetected(null)
      } else {
        setResult(res)
        if (onVoiceDetected) onVoiceDetected(res)
      }
    } catch (err) {
      setError(err.message || 'Voice analysis request failed.')
    } finally {
      setAnalyzing(false)
    }
  }

  function handleClear() {
    stopRecording()
    if (audioUrl) URL.revokeObjectURL(audioUrl)
    setAudioUrl('')
    setAudioBlob(null)
    setDurationSec(0)
    setResult(null)
    setError('')
    if (onVoiceDetected) onVoiceDetected(null)
  }

  const mm = String(Math.floor(durationSec / 60)).padStart(2, '0')
  const ss = String(durationSec % 60).padStart(2, '0')

  return (
    <div className="glass-card p-5 space-y-4">
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <AudioLines className="h-4 w-4 text-calm-600" />
            <h3 className="font-semibold text-slate-900 text-sm">Voice Emotion Recognition</h3>
            <span className="badge-calm text-[10px]">Audio Only · No Transcription</span>
          </div>
          <p className="text-xs text-slate-500 mt-1 leading-relaxed">
            Analyses vocal tone, pitch, energy, and acoustic patterns with pretrained Wav2Vec2 SER ONNX. Audio is processed in memory only and never saved.
          </p>
        </div>
      </div>

      {voiceStatus && !voiceStatus.available && (
        <div className="rounded-xl bg-amber-50 border border-amber-200 p-3 text-xs text-amber-800 flex items-start gap-2">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold">Voice SER Engine Unavailable</div>
            <div className="mt-0.5 opacity-90">{voiceStatus.error || voiceStatus.engine}</div>
          </div>
        </div>
      )}

      {showConsent && (
        <div className="rounded-xl border border-calm-200 bg-calm-50 p-4 space-y-3">
          <div className="flex items-start gap-2 text-xs text-calm-900">
            <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5 text-calm-600" />
            <div className="space-y-1">
              <div className="font-semibold">Explicit Microphone Consent</div>
              <p className="leading-relaxed">
                Audio is recorded locally only while you hold recording active. Only when you click <strong>Analyse Voice</strong> is the clip sent temporarily in memory for acoustic emotion scoring. Nothing is transcribed or permanently stored.
              </p>
            </div>
          </div>
          <div className="flex gap-2">
            <button type="button" onClick={requestMicAndStart} className="btn-primary text-xs py-1.5 px-3">
              Allow Microphone &amp; Record
            </button>
            <button type="button" onClick={() => setShowConsent(false)} className="btn-secondary text-xs py-1.5 px-3">
              Cancel
            </button>
          </div>
        </div>
      )}

      {/* Recording Controls */}
      <div className="rounded-xl border border-calm-100 bg-calm-50/50 p-3.5 space-y-3">
        <div className="flex items-center justify-between text-xs">
          <div className="flex items-center gap-2 font-medium text-slate-700">
            {recording ? (
              <>
                <span className="h-2.5 w-2.5 rounded-full bg-rose-500 animate-pulse" />
                <span className="text-rose-700 font-semibold">Recording…</span>
              </>
            ) : audioBlob ? (
              <>
                <Waves className="h-4 w-4 text-calm-600" />
                <span>Ready to analyze ({Math.round(audioBlob.size / 1024)} KB)</span>
              </>
            ) : (
              <>
                <MicOff className="h-4 w-4 text-slate-400" />
                <span>Microphone idle</span>
              </>
            )}
          </div>
          <span className="font-mono text-slate-600 font-semibold">
            {mm}:{ss} / 00:{MAX_RECORD_SECONDS}
          </span>
        </div>

        <div className="flex flex-wrap gap-2">
          {!recording ? (
            <button type="button" onClick={handleStartClick} className="btn-primary text-xs py-2 flex-1">
              <Mic className="h-3.5 w-3.5" />
              {audioBlob ? 'Record Again' : 'Start Recording'}
            </button>
          ) : (
            <button
              type="button"
              onClick={stopRecording}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-rose-600 hover:bg-rose-700 px-4 py-2 text-xs font-semibold text-white flex-1 transition-colors"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop Recording
            </button>
          )}

          {audioBlob && !recording && (
            <button
              type="button"
              onClick={handleAnalyzeVoice}
              disabled={analyzing}
              className="btn-secondary text-xs py-2 flex-1 border-calm-300 text-calm-800"
            >
              {analyzing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <AudioLines className="h-3.5 w-3.5" />}
              {analyzing ? 'Analysing…' : 'Analyse Voice'}
            </button>
          )}
        </div>

        {audioUrl && !recording && (
          <div className="space-y-1.5 pt-1">
            <audio src={audioUrl} controls className="w-full h-8" />
            <button
              type="button"
              onClick={handleClear}
              className="text-[11px] font-medium text-slate-500 hover:text-rose-600"
            >
              Discard recording
            </button>
          </div>
        )}
      </div>

      {error && (
        <div className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-xs text-rose-800 flex items-start gap-2">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {result && result.ok && (
        <div className="rounded-xl border border-calm-200 bg-white p-3.5 space-y-3 text-xs">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                Detected Voice Emotion
              </div>
              <div className="text-base font-bold text-calm-800 mt-0.5">
                {formatLabel(result.dominant_emotion)} ({Math.round((result.confidence || 0) * 100)}%)
              </div>
            </div>
            {result.uncertain && (
              <span className="rounded-full bg-amber-100 border border-amber-200 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                Uncertain
              </span>
            )}
          </div>

          {result.uncertainty_reason && (
            <p className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-2">
              {result.uncertainty_reason}
            </p>
          )}

          {result.quality_warnings?.length > 0 && (
            <ul className="text-[11px] text-amber-700 list-disc pl-4 space-y-0.5">
              {result.quality_warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          )}

          <div className="space-y-1">
            {result.top_emotions?.slice(0, 4).map((e) => (
              <div key={e.label} className="space-y-0.5">
                <div className="flex justify-between text-[11px]">
                  <span className="text-slate-700 font-medium">{formatLabel(e.label)}</span>
                  <span className="font-mono text-slate-500">{(e.probability * 100).toFixed(1)}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-calm-100 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-calm-500 to-indigo-500"
                    style={{ width: `${Math.min(100, e.probability * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          {result.acoustic_features && (
            <div className="grid grid-cols-2 gap-1.5 border-t border-slate-100 pt-2.5 text-[11px] text-slate-600">
              <div>Duration: <strong>{result.acoustic_features.duration_sec}s</strong></div>
              <div>Energy (RMS): <strong>{result.acoustic_features.rms_energy}</strong></div>
              <div>Pitch (F0): <strong>{result.acoustic_features.pitch_mean_hz ? `${result.acoustic_features.pitch_mean_hz} Hz` : 'N/A'}</strong></div>
              <div>Pitch Var: <strong>{result.acoustic_features.pitch_std_hz ? `±${result.acoustic_features.pitch_std_hz} Hz` : 'N/A'}</strong></div>
              <div>Voiced Ratio: <strong>{Math.round((result.acoustic_features.voiced_activity_ratio || 0) * 100)}%</strong></div>
              <div>Pace Proxy: <strong>{result.acoustic_features.speaking_rate_proxy_sps} /s</strong></div>
            </div>
          )}

          {result.tone_notes?.length > 0 && (
            <div className="flex flex-wrap gap-1 pt-1">
              {result.tone_notes.map((n, i) => (
                <span key={i} className="rounded-full bg-calm-50 border border-calm-100 px-2 py-0.5 text-[10px] text-calm-800">
                  {n}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
