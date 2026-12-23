import React, { useEffect, useRef, useState } from 'react'
import { Camera, CameraOff, AlertCircle, ShieldAlert, ScanFace, Loader2 } from 'lucide-react'
import { api } from '../api/client.js'
import { formatLabel } from '../utils/helpers.js'

export default function CameraPanel({ textEmotion, onExpressionDetected }) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)

  const [camStatus, setCamStatus] = useState(null)
  const [showConsent, setShowConsent] = useState(false)
  const [cameraActive, setCameraActive] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)

  useEffect(() => {
    api.cameraStatus().then(setCamStatus).catch(() => {})
    return () => {
      stopTracks()
    }
  }, [])

  function stopTracks() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    setCameraActive(false)
  }

  async function enableCameraWithConsent() {
    setShowConsent(false)
    setError('')
    setResult(null)
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setError('This browser does not support camera access (getUserMedia API unavailable).')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      })
      streamRef.current = stream
      setCameraActive(true)
      // Attach after state flips so ref is rendered
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream
        }
      }, 50)
    } catch (err) {
      if (err && (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError')) {
        setError('Camera permission was denied. You can continue using CalmPath normally with text.')
      } else if (err && (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError')) {
        setError('No camera device was found on this system. Text-based support remains fully active.')
      } else {
        setError(`Could not access camera: ${err?.message || 'Unknown error'}`)
      }
      stopTracks()
    }
  }

  function handleStopCamera() {
    stopTracks()
    setError('')
    setResult(null)
    if (onExpressionDetected) onExpressionDetected(null)
  }

  async function handleAnalyzeFrame() {
    if (!videoRef.current || !cameraActive) return
    setAnalyzing(true)
    setError('')
    try {
      const video = videoRef.current
      const canvas = canvasRef.current
      canvas.width = video.videoWidth || 320
      canvas.height = video.videoHeight || 240
      const ctx = canvas.getContext('2d')
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
      const dataUrl = canvas.toDataURL('image/jpeg', 0.85)
      const res = await api.analyzeCameraFrame(dataUrl, true)
      if (!res.ok) {
        setError(res.error || 'Could not analyze facial expression from this frame.')
        setResult(res.face_detected === false ? { noFace: true } : null)
        if (onExpressionDetected) onExpressionDetected(null)
      } else {
        setResult(res)
        if (onExpressionDetected) {
          onExpressionDetected({
            model_name: res.model_name,
            dominant_expression: res.dominant_expression,
            confidence: res.confidence,
            uncertain: res.uncertain,
            face_count: res.face_count,
            expressions: res.expressions,
          })
        }
      }
    } catch (err) {
      setError(err.message || 'Camera analysis request failed.')
    } finally {
      setAnalyzing(false)
    }
  }

  return (
    <div className="glass-card p-5 space-y-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <ScanFace className="h-4 w-4 text-lavender-600" />
            <h3 className="font-semibold text-slate-900 text-sm">Optional Camera Check-In</h3>
            <span className="badge-lavender text-[10px]">OFF by default</span>
          </div>
          <p className="text-xs text-slate-500 mt-1 leading-relaxed">
            Supplementary visible facial expression snapshot only. Frames are never saved and your written words always take priority.
          </p>
        </div>
      </div>

      {camStatus && !camStatus.available && (
        <div className="rounded-xl bg-amber-50 border border-amber-200 p-3 text-xs text-amber-800 flex items-start gap-2">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold">Expression ML Engine Not Installed</div>
            <div className="mt-0.5 leading-relaxed opacity-90">
              {camStatus.install_note || camStatus.engine}
            </div>
          </div>
        </div>
      )}

      {showConsent && (
        <div className="rounded-xl border border-lavender-200 bg-lavender-50 p-4 space-y-3">
          <div className="flex items-start gap-2 text-xs text-lavender-900">
            <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5 text-lavender-600" />
            <div className="space-y-1">
              <div className="font-semibold">Explicit Camera Permission & Privacy Consent</div>
              <p className="leading-relaxed">
                By clicking <strong>Allow Camera</strong>, your browser will show a live preview locally. Only when you click <strong>Start Analysis</strong> is a single frame sent in memory for visible expression scoring. No images or videos are saved. You can stop the camera anytime.
              </p>
            </div>
          </div>
          <div className="flex gap-2">
            <button type="button" onClick={enableCameraWithConsent} className="btn-primary text-xs py-1.5 px-3">
              Allow Camera
            </button>
            <button type="button" onClick={() => setShowConsent(false)} className="btn-secondary text-xs py-1.5 px-3">
              Cancel
            </button>
          </div>
        </div>
      )}

      {cameraActive ? (
        <div className="space-y-3">
          <div className="relative overflow-hidden rounded-xl border border-calm-200 bg-slate-900 aspect-video">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-full object-cover scale-x-[-1]"
            />
            <canvas ref={canvasRef} className="hidden" />
            <div className="absolute bottom-2 left-2 rounded-full bg-slate-900/70 px-2.5 py-0.5 text-[11px] font-medium text-white backdrop-blur-sm">
              Live preview · Not recorded
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleAnalyzeFrame}
              disabled={analyzing}
              className="btn-primary text-xs py-2 flex-1"
            >
              {analyzing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ScanFace className="h-3.5 w-3.5" />}
              {analyzing ? 'Analyzing Frame…' : 'Start Analysis'}
            </button>
            <button type="button" onClick={handleStopCamera} className="btn-secondary text-xs py-2">
              <CameraOff className="h-3.5 w-3.5" />
              Stop Camera
            </button>
          </div>
        </div>
      ) : (
        <button
          type="button"
          onClick={() => setShowConsent(true)}
          className="btn-secondary w-full text-xs py-2.5"
        >
          <Camera className="h-4 w-4" />
          Enable Optional Camera Preview
        </button>
      )}

      {error && (
        <div className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-xs text-rose-800 flex items-start gap-2">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {result && result.ok && (
        <div className="rounded-xl border border-lavender-200 bg-white p-3.5 space-y-2.5 text-xs">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                Visible Facial Expression (FER+ ONNX)
              </div>
              <div className="text-base font-bold text-lavender-800 mt-0.5">
                {formatLabel(result.dominant_expression)} ({Math.round((result.confidence || 0) * 100)}%)
              </div>
            </div>
            <div className="flex flex-col items-end gap-1">
              <span className="badge-lavender text-[10px]">
                {result.face_count === 1 ? '1 face' : `${result.face_count} faces`}
              </span>
              {result.uncertain && (
                <span className="rounded-full bg-amber-100 border border-amber-200 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                  Low conf
                </span>
              )}
            </div>
          </div>

          {result.warning && (
            <div className="rounded-lg bg-amber-50 border border-amber-200 p-2 text-[11px] text-amber-800">
              {result.warning}
            </div>
          )}

          {result.top_expressions?.length > 0 && (
            <div className="space-y-1">
              {result.top_expressions.slice(0, 4).map((e) => (
                <div key={e.label} className="space-y-0.5">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-slate-700 font-medium">{formatLabel(e.label)}</span>
                    <span className="font-mono text-slate-500">{(e.probability * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-lavender-100 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-lavender-500 to-calm-500"
                      style={{ width: `${Math.min(100, e.probability * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}

          {textEmotion && (
            <div className="border-t border-slate-100 pt-2 text-[11px] text-slate-600">
              Text Emotion (Priority): <strong className="text-calm-800">{formatLabel(textEmotion)}</strong>
            </div>
          )}
          <p className="text-[10px] text-slate-500 leading-relaxed">
            Visible expression only — never used to diagnose psychological conditions. Your own words always take priority.
          </p>
        </div>
      )}
    </div>
  )
}
