import React from 'react'
import { BarChart3, Info } from 'lucide-react'

export default function ModelFooter({ metrics, dataSource }) {
  const cqrCov = metrics?.cqr_coverage_pct ?? metrics?.interval_coverage_pct
  const rawCov = metrics?.raw_coverage_pct
  const modelLabel = metrics?.model_label || 'v3: Delta XGBoost + CQR + Ventilation Index'

  return (
    <footer className="rounded-2xl border border-slate-200/80 bg-white/90 p-5 text-xs text-slate-600 shadow-sm sm:p-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
        {/* Metrics */}
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2 font-semibold text-slate-800">
            <BarChart3 className="h-4 w-4 text-sky-600" />
            <span>ความโปร่งใสและความแม่นยำของโมเดล ({metrics?.cv_strategy || 'TimeSeriesSplit'})</span>
            <span className="rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700">
              {modelLabel}
            </span>
          </div>

          <div className="flex flex-wrap gap-2">
            <MetricChip label="MAE (p50)" value={metrics?.mae != null ? `${metrics.mae.toFixed(2)} µg/m³` : '-'} />
            <MetricChip label="RMSE (p50)" value={metrics?.rmse != null ? `${metrics.rmse.toFixed(2)} µg/m³` : '-'} />
            {metrics?.high_pm_mae != null ? (
              <MetricChip label="MAE (>37.5)" value={`${metrics.high_pm_mae.toFixed(2)} µg/m³`} />
            ) : null}
            <MetricChip
              label="CQR Coverage (p10–p90)"
              value={cqrCov != null ? `${cqrCov.toFixed(1)}%` : '-'}
              highlight
            />
            {rawCov != null ? (
              <MetricChip label="Raw Coverage" value={`${rawCov.toFixed(1)}%`} />
            ) : null}
            {metrics?.q_hat != null ? (
              <MetricChip label="CQR q̂" value={`${metrics.q_hat >= 0 ? '+' : ''}${metrics.q_hat.toFixed(2)} µg/m³`} />
            ) : null}
            {metrics?.train_rows ? (
              <MetricChip label="ข้อมูลเทรน" value={`${metrics.train_rows.toLocaleString()} ชม.`} />
            ) : null}
          </div>

          {metrics?.data_start && metrics?.data_end ? (
            <div className="text-[11px] text-slate-400">
              ช่วงข้อมูลฝึกสอน: {metrics.data_start} ถึง {metrics.data_end}
            </div>
          ) : null}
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
