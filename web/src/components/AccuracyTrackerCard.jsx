import React, { useMemo } from 'react'
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts'
import { Target, CheckCircle2, Info } from 'lucide-react'
import { formatThaiDateTime } from '../utils/airQuality.js'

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

function formatDayTick(isoString) {
  if (!isoString) return ''
  const d = new Date(isoString)
  if (Number.isNaN(d.getTime())) return isoString
  return `${d.getDate()} ${TH_MONTHS_SHORT[d.getMonth()]}`
}

function AccuracyTooltip({ active, payload }) {
  if (!active || !payload || payload.length === 0) return null
  const pt = payload[0]?.payload
  if (!pt) return null

  return (
    <div className="min-w-[220px] rounded-xl border border-slate-200 bg-white/95 p-3.5 text-xs shadow-lg backdrop-blur">
      <div className="mb-2 flex items-center justify-between gap-2 border-b border-slate-100 pb-2">
        <span className="font-semibold text-slate-800">
          {formatThaiDateTime(pt.timestamp)}
        </span>
        <span
          className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
            pt.source === 'live'
              ? 'bg-emerald-50 text-emerald-700'
              : 'bg-slate-100 text-slate-500'
          }`}
        >
          {pt.source === 'live' ? 'พยากรณ์จริง' : 'Backfill'}
        </span>
      </div>

      <div className="space-y-1.5">
        <div className="flex items-center justify-between">
          <span className="text-slate-500">ค่าจริง (Actual)</span>
          <span className="tabular-nums font-bold text-slate-900">
            {pt.actual.toFixed(1)} µg/m³
          </span>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-slate-500">ค่าพยากรณ์ (p50)</span>
          <span className="tabular-nums font-semibold text-orange-600">
            {pt.p50.toFixed(1)} µg/m³
          </span>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-slate-500">ช่วงความเชื่อมั่น (p10–p90)</span>
          <span className="tabular-nums font-medium text-sky-700">
            {pt.p10.toFixed(1)} – {pt.p90.toFixed(1)}
          </span>
        </div>
        <div className="mt-2 flex items-center justify-between border-t border-slate-100 pt-2">
          <span className="text-slate-500">ค่าคลาดเคลื่อน |จริง - พยากรณ์|</span>
          <span className="tabular-nums font-bold text-slate-800">
            {pt.abs_error.toFixed(1)} µg/m³
          </span>
        </div>
      </div>
    </div>
  )
}

export default function AccuracyTrackerCard({ accuracy }) {
  if (!accuracy || !accuracy.series || accuracy.series.length === 0) {
    return null
  }

  const chartData = useMemo(
    () =>
      accuracy.series.map((pt) => ({
        ...pt,
        band: [pt.p10, pt.p90],
        tickLabel: formatDayTick(pt.timestamp),
      })),
    [accuracy.series],
  )

  const yMax = useMemo(() => {
    const peak = Math.max(
      20,
      ...chartData.map((d) => Math.max(d.actual ?? 0, d.p90 ?? 0, d.p50 ?? 0)),
    )
    return Math.ceil(peak / 10) * 10
  }, [chartData])

  const liveHours = accuracy.live_logged_hours ?? 0
  const totalHours = accuracy.window_hours ?? chartData.length

  return (
    <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card sm:p-6">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600">
              <Target className="h-4 w-4" />
            </div>
            <h2 className="text-lg font-bold text-slate-900">
              ความแม่นยำจริงย้อนหลัง 7 วัน (Live Accuracy Tracker)
            </h2>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            เปรียบเทียบค่าพยากรณ์ล่วงหน้ากับค่าฝุ่น PM2.5 จริงย้อนหลัง {totalHours} ชั่วโมง จาก Open-Meteo API
          </p>
        </div>

        <div className="inline-flex items-center gap-1.5 self-start rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-[11px] font-medium text-slate-600">
          {liveHours >= totalHours ? (
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
          ) : (
            <Info className="h-3.5 w-3.5 text-sky-600" />
          )}
          <span className="tabular-nums">
            เก็บผลพยากรณ์จริง {liveHours}/{totalHours} ชม.
          </span>
        </div>
      </div>

      {/* 3 Summary KPI Boxes */}
      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <KpiBox
          label="MAE (7 วัน)"
          value={accuracy.mae_7d != null ? `${accuracy.mae_7d.toFixed(2)}` : '-'}
          unit="µg/m³"
          sub="ค่าคลาดเคลื่อนสัมบูรณ์เฉลี่ย"
          accent="border-sky-100 bg-sky-50/50 text-sky-900"
        />
        <KpiBox
          label="RMSE (7 วัน)"
          value={accuracy.rmse_7d != null ? `${accuracy.rmse_7d.toFixed(2)}` : '-'}
          unit="µg/m³"
          sub="รากที่สองของค่าคลาดเคลื่อนกำลังสองเฉลี่ย"
          accent="border-indigo-100 bg-indigo-50/50 text-indigo-900"
        />
        <KpiBox
          label="Coverage (p10–p90)"
          value={accuracy.coverage_7d != null ? `${accuracy.coverage_7d.toFixed(1)}%` : '-'}
          unit=""
          sub="อัตราค่าจริงตกอยู่ในช่วงความเชื่อมั่น"
          accent="border-emerald-100 bg-emerald-50/50 text-emerald-900"
        />
      </div>

      {/* Comparison Chart */}
      <div className="mt-5 h-[280px] w-full sm:h-[320px]">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart
            data={chartData}
            margin={{ top: 12, right: 16, left: -12, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />

            <XAxis
              dataKey="tickLabel"
              tick={{ fill: '#64748B', fontSize: 11 }}
              tickLine={false}
              axisLine={{ stroke: '#E2E8F0' }}
              interval={23}
              minTickGap={20}
            />

            <YAxis
              domain={[0, yMax]}
              tick={{ fill: '#64748B', fontSize: 11 }}
              tickLine={false}
              axisLine={false}
            />

            <Tooltip content={<AccuracyTooltip />} />

            {/* Subtle p10-p90 shaded band */}
            <Area
              type="monotone"
              dataKey="band"
              name="ช่วงความเชื่อมั่น (p10–p90)"
              stroke="none"
              fill="#38BDF8"
              fillOpacity={0.14}
              isAnimationActive={false}
            />

            {/* Actual PM2.5 solid dark-blue line */}
            <Line
              type="monotone"
              dataKey="actual"
              name="ค่าจริง (Actual)"
              stroke="#1E3A8A"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4, fill: '#1E3A8A', stroke: '#FFFFFF', strokeWidth: 2 }}
              isAnimationActive={false}
            />

            {/* Predicted p50 dashed orange line */}
            <Line
              type="monotone"
              dataKey="p50"
              name="ค่าพยากรณ์ (p50)"
              stroke="#F97316"
              strokeWidth={2}
              strokeDasharray="5 4"
              dot={false}
              activeDot={{ r: 4, fill: '#F97316', stroke: '#FFFFFF', strokeWidth: 2 }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* Legend + Backfill note */}
      <div className="mt-3 flex flex-wrap items-center justify-center gap-x-5 gap-y-2 border-t border-slate-100 pt-3 text-xs text-slate-600">
        <div className="flex items-center gap-2">
          <span className="h-0.5 w-5 rounded-full bg-blue-900" />
          <span>ค่าจริง (Actual)</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="w-5 border-t-2 border-dashed border-orange-500" />
          <span>ค่าพยากรณ์ (p50)</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="h-3 w-5 rounded-sm border border-sky-200 bg-sky-400/20" />
          <span>ช่วงความเชื่อมั่น (p10–p90)</span>
        </div>
      </div>

      {liveHours < totalHours ? (
        <p className="mt-2.5 text-center text-[11px] text-slate-400">
          หมายเหตุ: ในช่วงเริ่มต้นที่ยังเก็บผลพยากรณ์จริงไม่ครบ 7 วัน ระบบเติมส่วนที่ขาดด้วยการประเมินย้อนหลัง (strictly causal backfill) และจะค่อยๆ แทนที่ด้วยผลพยากรณ์จริงจาก GitHub Actions อัตโนมัติ
        </p>
      ) : null}
    </section>
  )
}

function KpiBox({ label, value, unit, sub, accent }) {
  return (
    <div className={`rounded-xl border px-4 py-3 ${accent}`}>
      <div className="text-[11px] font-semibold opacity-75">{label}</div>
      <div className="mt-1 flex items-baseline gap-1">
        <span className="tabular-nums text-2xl font-bold tracking-tight">{value}</span>
        {unit ? <span className="text-xs font-medium opacity-70">{unit}</span> : null}
      </div>
      <div className="mt-0.5 text-[11px] opacity-65">{sub}</div>
    </div>
  )
}
