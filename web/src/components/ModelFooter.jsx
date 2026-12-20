import React from 'react'
import { BarChart3, Info } from 'lucide-react'

const DISPLAY_HORIZONS = ['1', '6', '24', '48']

export default function ModelFooter({ metrics, dataSource }) {
  const modelLabel =
    metrics?.model_label || 'v4: Multi-Horizon Ensemble (XGB + LGBM) + CQR'
  const horizonMetrics = metrics?.horizon_metrics || {}
  const rows = DISPLAY_HORIZONS.map((h) => horizonMetrics[h]).filter(Boolean)

  return (
    <footer className="rounded-2xl border border-slate-200/80 bg-white/90 p-5 text-xs text-slate-600 shadow-sm sm:p-6">
      <div className="space-y-4">
        {/* Title & Badge */}
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2 font-semibold text-slate-800">
              <BarChart3 className="h-4 w-4 text-sky-600" />
              <span>ความโปร่งใสและความแม่นยำของโมเดล ({metrics?.cv_strategy || 'Multi-Horizon'})</span>
              <span className="rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700">
                {modelLabel}
              </span>
            </div>

            <div className="flex flex-wrap gap-2 text-[11px]">
              {metrics?.train_rows ? (
                <MetricChip label="ข้อมูลเทรน" value={`${metrics.train_rows.toLocaleString()} ชม.`} />
              ) : null}
              {metrics?.cqr_coverage_pct != null ? (
                <MetricChip
                  label="CQR Coverage เฉลี่ย"
                  value={`${metrics.cqr_coverage_pct.toFixed(1)}%`}
                  highlight
                />
              ) : null}
              {metrics?.data_start && metrics?.data_end ? (
                <span className="self-center text-slate-400">
                  ({metrics.data_start} ถึง {metrics.data_end})
                </span>
              ) : null}
            </div>
          </div>

          {/* Disclaimer */}
          <div className="flex max-w-md items-start gap-2 rounded-xl border border-slate-100 bg-slate-50 px-3.5 py-2.5 text-[11px] leading-relaxed text-slate-500">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />
            <div>
              <span className="font-semibold text-slate-700">แหล่งข้อมูล:</span>{' '}
              {dataSource?.note ||
                'ข้อมูลฝุ่น PM2.5 มาจากแบบจำลองบรรยากาศ Open-Meteo (CAMS) ไม่ใช่ค่าจากสถานีวัดภาคพื้นดินโดยตรง'}
            </div>
          </div>
        </div>

        {/* Multi-Horizon Accuracy Table (+1h / +6h / +24h / +48h) */}
        {rows.length > 0 ? (
          <div className="overflow-x-auto rounded-xl border border-slate-200/80">
            <table className="w-full min-w-[520px] border-collapse text-left text-xs">
              <thead>
                <tr className="bg-slate-50 text-[11px] font-semibold text-slate-500">
                  <th className="px-3.5 py-2">ระยะพยากรณ์</th>
                  <th className="px-3.5 py-2">MAE (µg/m³)</th>
                  <th className="px-3.5 py-2">RMSE (µg/m³)</th>
                  <th className="px-3.5 py-2">MAE &gt;37.5</th>
                  <th className="px-3.5 py-2">CQR Coverage</th>
                  <th className="px-3.5 py-2">สัดส่วน XGB / LGBM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {rows.map((m) => (
                  <tr key={m.horizon_hours} className="hover:bg-slate-50/70">
                    <td className="px-3.5 py-2 font-semibold text-slate-900">
                      +{m.horizon_hours} ชม.
                    </td>
                    <td className="tabular-nums px-3.5 py-2 font-semibold text-sky-700">
                      {m.mae != null ? m.mae.toFixed(2) : '-'}
                    </td>
                    <td className="tabular-nums px-3.5 py-2 text-slate-700">
                      {m.rmse != null ? m.rmse.toFixed(2) : '-'}
                    </td>
                    <td className="tabular-nums px-3.5 py-2 text-orange-700">
                      {m.high_pm_mae != null ? m.high_pm_mae.toFixed(2) : 'n/a'}
                    </td>
                    <td className="tabular-nums px-3.5 py-2">
                      <span className="rounded-full bg-emerald-50 px-2 py-0.5 font-semibold text-emerald-700">
                        {m.cqr_coverage_pct != null ? `${m.cqr_coverage_pct.toFixed(1)}%` : '-'}
                      </span>
                      {m.raw_coverage_pct != null ? (
                        <span className="ml-1.5 text-[10px] text-slate-400">
                          (ดิบ {m.raw_coverage_pct.toFixed(1)}%)
                        </span>
                      ) : null}
                    </td>
                    <td className="tabular-nums px-3.5 py-2 text-slate-600">
                      {Math.round((m.w_xgb ?? 0.5) * 100)}% / {Math.round((m.w_lgbm ?? 0.5) * 100)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
      </div>
    </footer>
  )
}

function MetricChip({ label, value, highlight = false }) {
  return (
    <div
      className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 ${
        highlight
          ? 'border-emerald-200 bg-emerald-50/70'
          : 'border-slate-200/80 bg-slate-50'
      }`}
    >
      <span className={highlight ? 'text-emerald-700' : 'text-slate-500'}>{label}:</span>
      <span className={`tabular-nums font-semibold ${highlight ? 'text-emerald-900' : 'text-slate-900'}`}>
        {value}
      </span>
    </div>
  )
}
