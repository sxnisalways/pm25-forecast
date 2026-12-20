import React from 'react'
import {
  MapPin,
  Clock,
  Wind,
  Thermometer,
  Droplets,
  Layers,
  RefreshCw,
  ShieldCheck,
  AlertTriangle,
} from 'lucide-react'
import {
  TH_PM25_LEVELS,
  formatThaiUpdatedTime,
  getPm25Level,
  getScaleMarkerPercent,
  getWindCompassTh,
} from '../utils/airQuality.js'

export default function HeaderStatusCard({ data }) {
  const { location, current, generated_at: generatedAt, anchor_time: anchorTime } = data
  const level = getPm25Level(current.pm2_5)
  const markerPct = getScaleMarkerPercent(current.pm2_5)
  const isOverStandard = current.pm2_5 > (data.thresholds?.th_standard_pm25 ?? 37.5)

  return (
    <header className="space-y-4">
      {/* Top Bar */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-700 shadow-sm">
              <MapPin className="h-3.5 w-3.5 text-sky-600" />
              {location.name}
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200/80 bg-emerald-50/80 px-2.5 py-1 text-xs font-medium text-emerald-700">
              <RefreshCw className="h-3 w-3" />
              อัปเดตอัตโนมัติทุก 3 ชม.
            </span>
          </div>
          <h1 className="mt-2.5 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
            พยากรณ์ฝุ่น PM2.5 แบบเรียลไทม์
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            พิกัด {location.latitude.toFixed(4)}°N, {location.longitude.toFixed(4)}°E •
            แบบจำลอง v4: Multi-Horizon Ensemble (XGB + LGBM) + CQR
          </p>
        </div>

        <div className="inline-flex items-center gap-2 self-start rounded-xl border border-slate-200/80 bg-white px-3.5 py-2.5 text-xs text-slate-600 shadow-sm sm:self-auto">
          <Clock className="h-4 w-4 shrink-0 text-slate-400" />
          <div>
            <div className="font-medium text-slate-700">อัปเดตล่าสุด</div>
            <div className="tabular-nums text-slate-500">
              {formatThaiUpdatedTime(generatedAt || anchorTime)}
            </div>
          </div>
        </div>
      </div>

      {/* Main Current Status Card */}
      <section className="overflow-hidden rounded-2xl border border-slate-200/80 bg-white shadow-card">
        <div
          className="h-1.5 w-full"
          style={{ backgroundColor: level.color }}
        />

        <div className="p-5 sm:p-7">
          <div className="grid gap-6 lg:grid-cols-12 lg:items-center">
            {/* Left: Current PM2.5 hero number */}
            <div className="lg:col-span-5">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                ค่าฝุ่น PM2.5 ปัจจุบัน (ข้อมูลชั่วโมง {anchorTime?.slice(11, 16) || '--:--'} น.)
              </div>

              <div className="mt-2 flex flex-wrap items-baseline gap-3">
                <span className="tabular-nums text-5xl font-bold tracking-tight text-slate-900 sm:text-6xl">
                  {current.pm2_5.toFixed(1)}
                </span>
                <div className="space-y-1">
                  <div className="text-sm font-medium text-slate-500">µg/m³</div>
                  <span
                    className="inline-flex items-center gap-1.5 rounded-full px-3 py-0.5 text-xs font-semibold"
                    style={{
                      backgroundColor: current.badge_bg,
                      color: current.badge_text,
                    }}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: current.color }}
                    />
                    {current.category}
                  </span>
                </div>
              </div>

              <div className="mt-3.5 flex items-start gap-2 rounded-xl bg-slate-50 px-3.5 py-2.5 text-sm text-slate-700">
                {isOverStandard ? (
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-orange-500" />
                ) : (
                  <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                )}
                <span>{current.advice}</span>
              </div>
            </div>

            {/* Right: Thailand standard scale + atmospheric metrics */}
            <div className="space-y-5 lg:col-span-7">
              {/* Thailand 5-color standard bar */}
              <div>
                <div className="mb-2 flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-600">
                    เกณฑ์มาตรฐานคุณภาพอากาศประเทศไทย (PM2.5 µg/m³)
                  </span>
                  <span className="font-medium text-slate-500">
                    ค่ามาตรฐานไม่เกิน 37.5 µg/m³
                  </span>
                </div>

                <div className="relative pt-3">
                  {/* Indicator marker */}
                  <div
                    className="absolute top-0 -translate-x-1/2 transition-all duration-500"
                    style={{ left: `${markerPct}%` }}
                  >
                    <div
                      className="h-3.5 w-3.5 rounded-full border-2 border-white shadow-md ring-2 ring-slate-900/10"
                      style={{ backgroundColor: level.color }}
                    />
                  </div>

                  <div className="grid grid-cols-5 overflow-hidden rounded-full bg-slate-100">
                    {TH_PM25_LEVELS.map((seg) => (
                      <div
                        key={seg.key}
                        className="h-2.5 first:rounded-l-full last:rounded-r-full"
                        style={{ backgroundColor: seg.color }}
                        title={`${seg.label}: ${seg.range} µg/m³`}
                      />
                    ))}
                  </div>

                  <div className="mt-2 grid grid-cols-5 gap-1 text-center text-[11px] leading-tight">
                    {TH_PM25_LEVELS.map((seg) => (
                      <div
                        key={seg.key}
                        className={
                          seg.key === level.key
                            ? 'font-semibold text-slate-900'
                            : 'text-slate-400'
                        }
                      >
                        <div className="tabular-nums">{seg.range}</div>
                        <div className="hidden sm:block">{seg.label}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Compact weather/PM10 stat pills */}
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                <StatPill
                  icon={<Layers className="h-4 w-4 text-slate-500" />}
                  label="PM10"
                  value={current.pm10 !== null ? `${current.pm10.toFixed(1)}` : '-'}
                  unit="µg/m³"
                />
                <StatPill
                  icon={<Wind className="h-4 w-4 text-sky-500" />}
                  label={`ลม${getWindCompassTh(current.wind_direction_10m)}`}
                  value={`${current.wind_speed_10m.toFixed(1)}`}
                  unit="กม./ชม."
                />
                <StatPill
                  icon={<Thermometer className="h-4 w-4 text-amber-500" />}
                  label="อุณหภูมิ"
                  value={`${current.temperature_2m.toFixed(1)}`}
                  unit="°C"
                />
                <StatPill
                  icon={<Droplets className="h-4 w-4 text-cyan-500" />}
                  label="ความชื้น"
                  value={`${Math.round(current.relative_humidity_2m)}`}
                  unit="%"
                />
              </div>
            </div>
          </div>
        </div>
      </section>
    </header>
  )
}

function StatPill({ icon, label, value, unit }) {
  return (
    <div className="rounded-xl border border-slate-100 bg-slate-50/80 px-3 py-2.5">
      <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
        {icon}
        <span className="truncate">{label}</span>
      </div>
      <div className="mt-1 flex items-baseline gap-1">
        <span className="tabular-nums text-base font-semibold text-slate-900">{value}</span>
        <span className="text-[11px] text-slate-500">{unit}</span>
      </div>
    </div>
  )
}
