const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

async function request(path, options = {}) {
  const url = `${API_BASE}${path}`
  const res = await fetch(url, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    throw new Error(data.detail || data.error || `Request failed (${res.status})`)
  }
  return data
}

export const api = {
  health: () => request('/api/health'),
  modelInfo: () => request('/api/model/info'),
  analyze: (payload) =>
    request('/api/analyze', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  predictEmotion: (text) =>
    request('/api/emotion/predict', {
      method: 'POST',
      body: JSON.stringify({ text }),
    }),
  analyzeContext: (text) =>
    request('/api/context/analyze', {
      method: 'POST',
      body: JSON.stringify({ text }),
    }),
  identifyRequirement: (text) =>
    request('/api/requirement/identify', {
      method: 'POST',
      body: JSON.stringify({ text }),
    }),
  knowledgeResources: (params = {}) => {
    const qs = new URLSearchParams()
    if (params.category) qs.set('category', params.category)
    if (params.context_domain) qs.set('context_domain', params.context_domain)
    const suffix = qs.toString() ? `?${qs.toString()}` : ''
    return request(`/api/knowledge/resources${suffix}`)
  },
  searchKnowledge: (payload) =>
    request('/api/knowledge/search', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  submitFeedback: (payload) =>
    request('/api/feedback', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  feedbackStats: () => request('/api/feedback/stats'),
  cameraStatus: () => request('/api/camera/status'),
  analyzeCameraFrame: (image_base64, consent_confirmed) =>
    request('/api/camera/analyze', {
      method: 'POST',
      body: JSON.stringify({ image_base64, consent_confirmed }),
    }),
  voiceStatus: () => request('/api/voice/status'),
  analyzeVoice: async (audioBlob, consentConfirmed) => {
    const formData = new FormData()
    const ext = audioBlob.type?.includes('ogg')
      ? 'ogg'
      : audioBlob.type?.includes('mp4')
        ? 'mp4'
        : audioBlob.type?.includes('wav')
          ? 'wav'
          : 'webm'
    formData.append('audio', audioBlob, `recording.${ext}`)
    formData.append('consent_confirmed', String(Boolean(consentConfirmed)))
    const url = `${API_BASE}/api/voice/analyze`
    const res = await fetch(url, { method: 'POST', body: formData })
    const data = await res.json().catch(() => ({}))
    if (!res.ok) {
      throw new Error(data.detail || data.error || `Voice request failed (${res.status})`)
    }
    return data
  },
  fuseModalities: (payload) =>
    request('/api/multimodal/fuse', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  safetyResources: () => request('/api/safety/resources'),
  getPreferences: (clientId) =>
    request(`/api/preferences?client_id=${encodeURIComponent(clientId)}`),
  savePreferences: (payload) =>
    request('/api/preferences', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
}
