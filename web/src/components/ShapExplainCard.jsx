import React from 'react'
import { Sparkles, TrendingUp, TrendingDown } from 'lucide-react'

export default function ShapExplainCard({ factors = [] }) {
  const maxAbsImpact = Math.max(
    0.5,
    ...factors.map((f) => Math.abs(f.impact_ug_m3 || 0)),
  )

  return (
    <section className="flex h-full flex-col rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card sm:p-6">
      <div className="flex items-start gap-2.5">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-violet-50 text-violet-600">
          <Sparkles className="h-4.5 w-4.5" />
        </div>
        <div>
          <h2 className="text-base font-bold text-slate-900 sm:text-lg">
            3 ปัจจัยหลักที่มีผลต่อค่าฝุ่น (Explainable AI)
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            วิเคราะห์ด้วย SHAP TreeExplainer จากค่าเฉลี่ยใน 24 ชั่วโมงข้างหน้า
          </p>
        </div>
      </div>

      <div className="mt-5 flex-1 space-y-3.5">
        {factors.length === 0 ? (
          <div className="rounded-xl bg-slate-50 p-4 text-center text-sm text-slate-500">
            ไม่มีข้อมูลปัจจัย SHAP ในรอบนี้
          </div>
        ) : (
          factors.map((factor, idx) => {
            const isUp = factor.direction === 'up'
            const barWidth = Math.min(
              100,
              Math.max(12, (Math.abs(factor.impact_ug_m3) / maxAbsImpact) * 100),
            )

            return (
              <div
                key={`${factor.feature}-${idx}`}
                className="rounded-xl border border-slate-100 bg-slate-50/70 p-3.5 transition-colors hover:bg-slate-50"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-white text-[11px] font-bold text-slate-600 ring-1 ring-slate-200">
                        {idx + 1}
                      </span>
                      <span className="text-sm font-semibold text-slate-900">
                        {factor.label}
                      </span>
                      {factor.mean_value_display && (
                        <span className="rounded-md bg-white px-2 py-0.5 text-[11px] font-medium text-slate-500 ring-1 ring-slate-200/80">
                          เฉลี่ย {factor.mean_value_display}
                        </span>
                      )}
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                      {factor.description}
                    </p>
                  </div>

                  <span
                    className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold tabular-nums ${
                      isUp
                        ? 'bg-orange-100 text-orange-700'
                        : 'bg-emerald-100 text-emerald-700'
                    }`}
                  >
                    {isUp ? (
                      <TrendingUp className="h-3.5 w-3.5" />
                    ) : (
                      <TrendingDown className="h-3.5 w-3.5" />
                    )}
                    {factor.impact_sign}
                    {Math.abs(factor.impact_ug_m3).toFixed(2)}
                  </span>
                </div>

                {/* Proportional impact bar */}
                <div className="mt-2.5 flex items-center gap-2">
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-200/70">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        isUp ? 'bg-orange-500' : 'bg-emerald-500'
                      }`}
                      style={{ width: `${barWidth}%` }}
                    />
                  </div>
                  <span className="text-[10px] font-medium text-slate-400">
                    {isUp ? 'ดันฝุ่นขึ้น' : 'ช่วยลดฝุ่น'}
                  </span>
                </div>
              </div>
            )
          })
        )}
      </div>
    </section>
  )
}
