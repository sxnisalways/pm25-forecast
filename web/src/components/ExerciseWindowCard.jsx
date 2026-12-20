import React from 'react'
import { PersonStanding, Clock, Wind, Thermometer, CheckCircle2 } from 'lucide-react'

export default function ExerciseWindowCard({ windowInfo }) {
  if (!windowInfo) return null

  return (
    <section className="relative flex h-full flex-col overflow-hidden rounded-2xl border border-emerald-200/80 bg-white shadow-card">
      <div className="h-1.5 w-full bg-gradient-to-r from-sky-400 via-emerald-400 to-teal-500" />

      <div className="flex flex-1 flex-col p-5 sm:p-6">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-start gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600">
              <PersonStanding className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-900 sm:text-lg">
                ช่วงเวลาแนะนำสำหรับออกกำลังกายกลางแจ้ง
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                ช่วง {windowInfo.hours} ชั่วโมงต่อเนื่องที่ค่า PM2.5 (p50) ต่ำที่สุดในช่วง 05:00–21:00 น.
              </p>
            </div>
          </div>
        </div>

        {/* Highlighted time slot */}
        <div className="mt-5 rounded-2xl border border-emerald-100 bg-gradient-to-br from-emerald-50/90 via-teal-50/60 to-sky-50/70 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-800">
              <Clock className="h-3.5 w-3.5" />
              วันที่ {windowInfo.date_label}
            </div>
            <span
              className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold"
              style={{
                backgroundColor: windowInfo.badge_bg,
                color: windowInfo.badge_text,
              }}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: windowInfo.color }}
              />
              {windowInfo.category}
            </span>
          </div>

          <div className="mt-3 tabular-nums text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl">
            {windowInfo.start_label} – {windowInfo.end_label}{' '}
            <span className="text-lg font-medium text-slate-500">น.</span>
          </div>

          <div className="mt-3 flex flex-wrap items-baseline gap-x-4 gap-y-1 text-sm text-slate-700">
            <div>
              ค่าเฉลี่ย{' '}
              <span className="tabular-nums text-lg font-bold text-emerald-700">
                {windowInfo.avg_pm25.toFixed(1)}
              </span>{' '}
              <span className="text-xs text-slate-500">µg/m³</span>
            </div>
            <div className="text-xs text-slate-500 tabular-nums">
              (ช่วง {windowInfo.min_pm25.toFixed(1)} – {windowInfo.max_pm25.toFixed(1)} µg/m³)
            </div>
          </div>
        </div>

        {/* Supporting weather details */}
        <div className="mt-4 grid grid-cols-2 gap-2.5">
          <div className="flex items-center gap-2.5 rounded-xl border border-slate-100 bg-slate-50/80 px-3 py-2.5">
            <Wind className="h-4 w-4 text-sky-500" />
            <div>
              <div className="text-[11px] text-slate-500">ความเร็วลมเฉลี่ย</div>
              <div className="tabular-nums text-sm font-semibold text-slate-800">
                {windowInfo.avg_wind_speed_10m.toFixed(1)} กม./ชม.
              </div>
            </div>
          </div>
          <div className="flex items-center gap-2.5 rounded-xl border border-slate-100 bg-slate-50/80 px-3 py-2.5">
            <Thermometer className="h-4 w-4 text-amber-500" />
            <div>
              <div className="text-[11px] text-slate-500">อุณหภูมิเฉลี่ย</div>
              <div className="tabular-nums text-sm font-semibold text-slate-800">
                {windowInfo.avg_temperature_2m.toFixed(1)} °C
              </div>
            </div>
          </div>
        </div>

        <div className="mt-auto pt-4">
          <div className="flex items-start gap-2 rounded-xl bg-slate-50 px-3.5 py-2.5 text-xs leading-relaxed text-slate-600">
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            <span>{windowInfo.advice}</span>
          </div>
        </div>
      </div>
    </section>
  )
}
