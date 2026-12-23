const KEY = 'calmpath_anon_client_id'

export function getAnonymousClientId() {
  try {
    let id = localStorage.getItem(KEY)
    if (!id || id.length < 8) {
      id = `cp_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`
      localStorage.setItem(KEY, id)
    }
    return id
  } catch {
    return 'cp_session_guest'
  }
}

export function formatLabel(raw) {
  if (!raw) return 'Unspecified'
  return String(raw)
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}
