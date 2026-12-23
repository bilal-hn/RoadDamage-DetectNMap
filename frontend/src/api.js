const baseUrl = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')

export function apiUrl(path) {
  return baseUrl + path
}

function validationMessage(detail) {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail.map((error) => {
      const field = error.loc?.at(-1)
      return field ? `${String(field).replaceAll('_', ' ')}: ${error.msg}` : error.msg
    }).join('. ')
  }
  return ''
}

export async function api(path, options = {}) {
  let response
  try {
    response = await fetch(apiUrl(path), options)
  } catch (error) {
    if (error.name === 'AbortError') throw error
    throw new Error('The analysis server could not be reached. Check that the local API is running.')
  }

  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    const fallback = response.status === 503
      ? 'The analysis service is temporarily unavailable.'
      : `Request failed (HTTP ${response.status}).`
    throw new Error(validationMessage(payload?.detail) || fallback)
  }

  try {
    return await response.json()
  } catch {
    throw new Error('The server returned an unexpected response.')
  }
}
