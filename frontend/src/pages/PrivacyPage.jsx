import React from 'react'
import { AlertTriangle, CameraOff, Lock, MicOff, ShieldCheck } from 'lucide-react'

export default function PrivacyPage() {
  return (
    <div className="space-y-8 animate-fade-up max-w-5xl mx-auto">
      <div className="space-y-2">
        <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">Privacy, Ethics &amp; Safety</h1>
        <p className="text-sm sm:text-base text-slate-600 leading-relaxed">
          Emotional support technology demands strict privacy boundaries and honest clinical limits. CalmPath is
          engineered with privacy-by-design defaults across text, camera, and voice modalities.
        </p>
      </div>

      {/* Non-diagnostic Notice */}
      <div className="glass-card p-6 border-rose-200 bg-rose-50/60 space-y-2">
        <div className="flex items-center gap-2 text-rose-900 font-bold text-base">
          <AlertTriangle className="h-5 w-5" />
          Important Non-Diagnostic Disclaimer
        </div>
        <p className="text-xs sm:text-sm text-rose-900/90 leading-relaxed">
          CalmPath provides general emotional support and evidence-informed self-help guidance. It is not a medical
          device, does not diagnose psychological conditions, and does not replace a licensed psychologist,
          psychiatrist, or healthcare professional.
        </p>
      </div>

      {/* Privacy Commitments */}
      <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-card p-5 space-y-2">
          <Lock className="h-5 w-5 text-calm-600" />
          <h2 className="font-bold text-slate-900 text-sm">No Default Chat Storage</h2>
          <p className="text-xs text-slate-600 leading-relaxed">
            Your conversation stays only in browser memory for your current session and is cleared on refresh or when you click <em>Clear Session</em>.
          </p>
        </div>
        <div className="glass-card p-5 space-y-2">
          <CameraOff className="h-5 w-5 text-lavender-600" />
          <h2 className="font-bold text-slate-900 text-sm">Camera Privacy</h2>
          <p className="text-xs text-slate-600 leading-relaxed">
            Webcam analysis is strictly optional, requires explicit consent, processes frames in memory only, never saves images or videos, and stops tracks when disabled.
          </p>
        </div>
        <div className="glass-card p-5 space-y-2">
          <MicOff className="h-5 w-5 text-indigo-600" />
          <h2 className="font-bold text-slate-900 text-sm">Voice Privacy</h2>
          <p className="text-xs text-slate-600 leading-relaxed">
            Microphone recording requires explicit consent, runs locally via the browser, analyzes raw acoustic features in memory without transcription, and discards audio immediately.
          </p>
        </div>
        <div className="glass-card p-5 space-y-2">
          <ShieldCheck className="h-5 w-5 text-emerald-600" />
          <h2 className="font-bold text-slate-900 text-sm">Multimodal Transparency</h2>
          <p className="text-xs text-slate-600 leading-relaxed">
            Individual text, voice, and facial expression predictions are always displayed separately. Your own written words always take priority over external cues.
          </p>
        </div>
      </div>
    </div>
  )
}
