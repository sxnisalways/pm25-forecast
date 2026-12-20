export const TH_PM25_LEVELS = [
  {
    key: 'very_good',
    label: 'ดีมาก',
    range: '0–15',
    min: 0,
    max: 15,
    color: '#0EA5E9',
    bgClass: 'bg-sky-50',
    textClass: 'text-sky-700',
    borderClass: 'border-sky-200',
  },
  {
    key: 'good',
    label: 'ดี',
    range: '15.1–25',
    min: 15.1,
    max: 25,
    color: '#22C55E',
    bgClass: 'bg-emerald-50',
    textClass: 'text-emerald-700',
    borderClass: 'border-emerald-200',
  },
  {
    key: 'moderate',
    label: 'ปานกลาง',
    range: '25.1–37.5',
    min: 25.1,
    max: 37.5,
    color: '#EAB308',
    bgClass: 'bg-amber-50',
    textClass: 'text-amber-700',
    borderClass: 'border-amber-200',
  },
  {
    key: 'unhealthy_sensitive',
    label: 'เริ่มมีผลกระทบ',
    range: '37.6–75',
    min: 37.6,
    max: 75,
    color: '#F97316',
    bgClass: 'bg-orange-50',
    textClass: 'text-orange-700',
    borderClass: 'border-orange-200',
  },
  {
    key: 'unhealthy',
    label: 'มีผลกระทบ',
    range: '>75',
    min: 75.1,
    max: 150,
    color: '#EF4444',
    bgClass: 'bg-red-50',
    textClass: 'text-red-700',
    borderClass: 'border-red-200',
  },
]

export function getPm25Level(value) {
  if (value <= 15) return TH_PM25_LEVELS[0]
  if (value <= 25) return TH_PM25_LEVELS[1]
  if (value <= 37.5) return TH_PM25_LEVELS[2]
  if (value <= 75) return TH_PM25_LEVELS[3]
  return TH_PM25_LEVELS[4]
}

/** Map PM2.5 value to 0–100% along the 5-segment Thailand scale bar */
export function getScaleMarkerPercent(value) {
  const v = Math.max(0, Number(value) || 0)
  if (v <= 15) return (v / 15) * 20
  if (v <= 25) return 20 + ((v - 15) / 10) * 20
  if (v <= 37.5) return 40 + ((v - 25) / 12.5) * 20
  if (v <= 75) return 60 + ((v - 37.5) / 37.5) * 20
  return Math.min(99, 80 + ((v - 75) / 50) * 20)
}

const TH_MONTHS_SHORT = [
  'ม.ค.',
  'ก.พ.',
  'มี.ค.',
  'เม.ย.',
  'พ.ค.',
  'มิ.ย.',
  'ก.ค.',
  'ส.ค.',
  'ก.ย.',
  'ต.ค.',
  'พ.ย.',
  'ธ.ค.',
]

export function formatThaiDateTime(isoString) {
  if (!isoString) return '-'
  const d = new Date(isoString)
  if (Number.isNaN(d.getTime())) return isoString
  const day = d.getDate()
  const month = TH_MONTHS_SHORT[d.getMonth()]
  const hh = String(d.getHours()).padStart(2, '0')
  const mm = String(d.getMinutes()).padStart(2, '0')
  return `${day} ${month} ${hh}:${mm} น.`
}

export function formatThaiAxisLabel(isoString) {
  if (!isoString) return ''
  const d = new Date(isoString)
  if (Number.isNaN(d.getTime())) return isoString
  const hh = String(d.getHours()).padStart(2, '0')
  if (d.getHours() === 0) {
    return `${d.getDate()} ${TH_MONTHS_SHORT[d.getMonth()]}`
  }
  return `${hh}:00`
}

export function formatThaiUpdatedTime(isoString) {
  if (!isoString) return '-'
  const d = new Date(isoString)
  if (Number.isNaN(d.getTime())) return isoString
  const day = d.getDate()
  const month = TH_MONTHS_SHORT[d.getMonth()]
  const year = d.getFullYear() + 543
  const hh = String(d.getHours()).padStart(2, '0')
  const mm = String(d.getMinutes()).padStart(2, '0')
  return `${day} ${month} ${year} เวลา ${hh}:${mm} น.`
}

export function getWindCompassTh(deg) {
  if (deg === null || deg === undefined || Number.isNaN(Number(deg))) return ''
  const dirs = ['เหนือ', 'ตอ.เฉียงเหนือ', 'ตะวันออก', 'ตอ.เฉียงใต้', 'ใต้', 'ตต.เฉียงใต้', 'ตะวันตก', 'ตต.เฉียงเหนือ']
  const idx = Math.round(((Number(deg) % 360) + 360) % 360 / 45) % 8
  return dirs[idx]
}
