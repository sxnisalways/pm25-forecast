import React, { useMemo, useState } from 'react'
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from 'recharts'
import { Wind, Thermometer, Activity } from 'lucide-react'
import {
  formatThaiAxisLabel,
  formatThaiDateTime,
  getPm25Level,
} from '../utils/airQuality.js'

function CustomTooltip({ active, payload }) {
  if (!active || !payload || payload.length === 0) return null
  const pt = payload[0]?.payload
  if (!pt) return null

  const level = getPm25Level(pt.p50)

  return (
    <div className="min-w-[215px] rounded-xl border border-slate-200 bg-white/95 p-3.5 text-xs shadow-lg backdrop-blur">
      <div className="mb-2 flex items-center justify-between gap-3 border-b border-slate-100 pb-2">
        <span className="font-semibold text-slate-800">
          {formatThaiDateTime(pt.timestamp)}
        </span>
        <span
          className="rounded-full px-2 py-0.5 text-[10px] font-semibold"
          style={{
            backgroundColor: `${level.color}20`,
            color: level.color === '#EAB308' ? '#A16207' : level.color,
          }}
        >
          {level.label}
        </span>
      </div>

      <div className="space-y-1.5">
        <div className="flex items-center justify-between">
          <span className="text-slate-500">ค่าพยากรณ์หลัก (p50)</span>
          <span className="tabular-nums text-sm font-bold text-slate-900">
            {pt.p50.toFixed(1)} µg/m³
          </span>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-slate-500">ช่วงความเชื่อมั่น (p10–p90)</span>
          <span className="tabular-nums font-medium text-sky-700">
            {pt.p10.toFixed(1)} – {pt.p90.toFixed(1)}
          </span>
        </div>

        <div className="mt-2 grid grid-cols-2 gap-2 border-t border-slate-100 pt-2 text-[11px] text-slate-600">
          <div className="flex items-center gap-1">
            <Wind className="h-3.5 w-3.5 text-sky-500" />
            <span className="tabular-nums">{pt.wind_speed_10m.toFixed(1)} กม./ชม.</span>
          </div>
          <div className="flex items-center gap-1">
            <Thermometer className="h-3.5 w-3.5 text-amber-500" />
            <span className="tabular-nums">{pt.temperature_2m.toFixed(1)} °C</span>
          </div>
        </div>
      </div>
    </div>
  )
}

export default function ForecastChartCard({ data }) {
  const [rangeHours, setRangeHours] = useState(48)
  const threshold = data.thresholds?.th_standard_pm25 ?? 37.5

  const chartData = useMemo(() => {
    return (data.forecast || []).slice(0, rangeHours).map((pt) => ({
      ...pt,
      band: [pt.p10, pt.p90],
      axisLabel: formatThaiAxisLabel(pt.timestamp),
    }))
  }, [data.forecast, rangeHours])

  const yMax = useMemo(() => {
    const peak = Math.max(
      threshold + 8,
      ...chartData.map((d) => d.p90 ?? d.p50 ?? 0),
    )
    return Math.ceil(peak / 10) * 10
  }, [chartData, threshold])

  const summary = data.summary_24h || {}

  return (
    <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card sm:p-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-50 text-sky-600">
              <Activity className="h-4 w-4" />
            </div>
            <h2 className="text-lg font-bold text-slate-900">
              กราฟพยากรณ์ฝุ่น PM2.5 ล่วงหน้า {rangeHours} ชั่วโมง
            </h2>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            เส้นทึบแสดงค่าพยากรณ์หลัก (p50) แถบแรเงาแสดงช่วงความเชื่อมั่น 80% (p10–p90)
          </p>
        </div>

        {/* Toggle 24h / 48h */}
        <div className="inline-flex self-start rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs font-medium">
          {[24, 48].map((h) => (
            <button
              key={h}
              type="button"
              onClick={() => setRangeHours(h)}
              className={`rounded-lg px-3 py-1.5 transition-all ${
                rangeHours === h
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-500 hover:text-slate-700'
              }`}
            >
              {h} ชม.
            </button>
          ))}
        </div>
      </div>

      {/* Quick 24h summary pills */}
      <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        <MiniStat label="ต่ำสุด (24 ชม.)" value={`${summary.min_p50?.toFixed(1) ?? '-'} µg/m³`} tone="sky" />
        <MiniStat label="เฉลี่ย (24 ชม.)" value={`${summary.avg_p50?.toFixed(1) ?? '-'} µg/m³`} tone="slate" />
        <MiniStat label="สูงสุด (24 ชม.)" value={`${summary.max_p50?.toFixed(1) ?? '-'} µg/m³`} tone="amber" />
        <MiniStat
          label="เกินเกณฑ์ 37.5"
          value={`${summary.hours_over_standard ?? 0} ชม.`}
          tone={(summary.hours_over_standard ?? 0) > 0 ? 'orange' : 'emerald'}
        />
      </div>

      {/* Recharts ComposedChart */}
      <div className="mt-5 h-[320px] w-full sm:h-[360px]">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart
            data={chartData}
            margin={{ top: 16, right: 16, left: -12, bottom: 4 }}
          >
            <defs>
              <linearGradient id="pm25BandGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#0EA5E9" stopOpacity={0.28} />
                <stop offset="100%" stopColor="#0EA5E9" stopOpacity={0.08} />
              </linearGradient>
            </defs>

            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />

            <XAxis
              dataKey="axisLabel"
              tick={{ fill: '#64748B', fontSize: 11 }}
              tickLine={false}
              axisLine={{ stroke: '#E2E8F0' }}
              interval={rangeHours === 48 ? 5 : 2}
              minTickGap={14}
            />

            <YAxis
              domain={[0, yMax]}
              tick={{ fill: '#64748B', fontSize: 11 }}
              tickLine={false}
              axisLine={false}
              unit=""
            />

            <Tooltip content={<CustomTooltip />} />

            <ReferenceLine
              y={threshold}
              stroke="#F97316"
              strokeDasharray="6 4"
              strokeWidth={1.75}
              label={{
                value: `เกณฑ์ไทย ${threshold}`,
                position: 'insideTopRight',
                fill: '#EA580C',
                fontSize: 11,
                fontWeight: 600,
              }}
            />

            {/* Floating Shaded Area between p10 and p90 */}
            <Area
              type="monotone"
              dataKey="band"
              name="ช่วงความเชื่อมั่น (p10–p90)"
              stroke="none"
              fill="url(#pm25BandGrad)"
              fillOpacity={1}
              isAnimationActive={false}
            />

            {/* Main median forecast line (p50) */}
            <Line
              type="monotone"
              dataKey="p50"
              name="ค่าพยากรณ์หลัก (p50)"
              stroke="#0284C7"
              strokeWidth={2.75}
              dot={false}
              activeDot={{
                r: 5,
                fill: '#0284C7',
                stroke: '#FFFFFF',
                strokeWidth: 2,
              }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* Custom Legend */}
      <div className="mt-3 flex flex-wrap items-center justify-center gap-x-5 gap-y-2 border-t border-slate-100 pt-3 text-xs text-slate-600">
        <div className="flex items-center gap-2">
          <span className="h-0.5 w-5 rounded-full bg-sky-600" />
          <span>ค่าพยากรณ์หลัก (p50)</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="h-3 w-5 rounded-sm border border-sky-200 bg-sky-400/25" />
          <span>ช่วงความเชื่อมั่น (p10–p90)</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="w-5 border-t-2 border-dashed border-orange-500" />
          <span>เกณฑ์มาตรฐานไทย ({threshold} µg/m³)</span>
        </div>
      </div>
    </section>
  )
}

function MiniStat({ label, value, tone = 'slate' }) {
  const toneClasses = {
    slate: 'bg-slate-50 text-slate-800 border-slate-100',
    sky: 'bg-sky-50/70 text-sky-800 border-sky-100',
    amber: 'bg-amber-50/70 text-amber-800 border-amber-100',
    orange: 'bg-orange-50/70 text-orange-800 border-orange-100',
    emerald: 'bg-emerald-50/70 text-emerald-800 border-emerald-100',
  }

  return (
    <div className={`rounded-xl border px-3 py-2 ${toneClasses[tone] || toneClasses.slate}`}>
      <div className="text-[11px] font-medium opacity-75">{label}</div>
      <div className="mt-0.5 tabular-nums text-sm font-bold">{value}</div>
    </div>
  )
}
