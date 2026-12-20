import React from 'react'
import { BarChart3, Info } from 'lucide-react'

export default function ModelFooter({ metrics, dataSource }) {
  return (
    <footer className="rounded-2xl border border-slate-200/80 bg-white/90 p-5 text-xs text-slate-600 shadow-sm sm:p-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
        {/* Metrics */}
        <div className="space-y-2">
          <div className="flex items-center gap-1.5 font-semibold text-slate-800">
            <BarChart3 className="h-4 w-4 text-sky-600" />
            <span>ความโปร่งใสและความแม่นยำของโมเดล ({metrics?.cv_strategy || 'TimeSeriesSplit'})</span>
          </div>

          <div className="flex flex-wrap gap-2">
            <MetricChip label="MAE (p50)" value={metrics?.mae != null ? `${metrics.mae.toFixed(2)} µg/m³` : '-'} />
            <MetricChip label="RMSE (p50)" value={metrics?.rmse != null ? `${metrics.rmse.toFixed(2)} µg/m³` : '-'} />
            <MetricChip
              label="Interval Coverage (p10–p90)"
              value={metrics?.interval_coverage_pct != null ? `${metrics.interval_coverage_pct.toFixed(1)}%` : '-'}
            />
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

function MetricChip({ label, value }) {
  return (
    <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200/80 bg-slate-50 px-2.5 py-1">
      <span className="text-slate-500">{label}:</span>
      <span className="tabular-nums font-semibold text-slate-900">{value}</span>
    </div>
  )
}
