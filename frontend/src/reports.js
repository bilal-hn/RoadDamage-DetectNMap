const dateFormatter = new Intl.DateTimeFormat(undefined, {
  dateStyle: 'medium',
  timeStyle: 'short',
})

const numberFormatter = new Intl.NumberFormat()
const percentFormatter = new Intl.NumberFormat(undefined, {
  style: 'percent',
  maximumFractionDigits: 1,
})

export const categories = {
  D00: { label: 'Longitudinal crack', color: '#087d6b', box: '#47e5bd' },
  D10: { label: 'Transverse crack', color: '#365cc5', box: '#91aaff' },
  D20: { label: 'Alligator crack', color: '#744ca1', box: '#d4a7fc' },
  D40: { label: 'Pothole', color: '#ae541e', box: '#ffb66e' },
}

export function category(code) {
  return categories[code] || { label: code, color: '#52625e', box: '#e3f2eb' }
}

export function formatDate(value) {
  return dateFormatter.format(new Date(value))
}

export function formatNumber(value) {
  return numberFormatter.format(value)
}

export function formatConfidence(value) {
  return value == null ? '—' : percentFormatter.format(value)
}

export function hasCoordinates(report) {
  return Number.isFinite(report.latitude) && Number.isFinite(report.longitude)
}
