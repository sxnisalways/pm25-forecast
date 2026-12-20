import React, { useEffect, useState } from 'react'
import { AlertCircle, RefreshCw } from 'lucide-react'
import HeaderStatusCard from './components/HeaderStatusCard.jsx'
import ForecastChartCard from './components/ForecastChartCard.jsx'
import ShapExplainCard from './components/ShapExplainCard.jsx'
import ExerciseWindowCard from './components/ExerciseWindowCard.jsx'
import AccuracyTrackerCard from './components/AccuracyTrackerCard.jsx'
import ModelFooter from './components/ModelFooter.jsx'

export default function App() {
  const [data, setData] = useState(null)
  const [accuracy, setAccuracy] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const loadForecast = async () => {
    setLoading(true)
    setError(null)
    try {
      const ts = Date.now()
      const [fcRes, accRes] = await Promise.all([
        fetch(`/data/forecast.json?t=${ts}`, { cache: 'no-store' }),
        fetch(`/data/accuracy_7d.json?t=${ts}`, { cache: 'no-store' }).catch(() => null),
      ])
      if (!fcRes.ok) {
        throw new Error(`ไม่สามารถโหลดข้อมูลได้ (HTTP ${fcRes.status})`)
      }
      const json = await fcRes.json()
      setData(json)
      if (accRes && accRes.ok) {
        const accJson = await accRes.json()
        setAccuracy(accJson)
      } else {
        setAccuracy(null)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'เกิดข้อผิดพลาดในการโหลดข้อมูล')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadForecast()
  }, [])

  if (loading) {
    return (
      <main className="mx-auto max-w-6xl space-y-5 px-4 py-8 sm:px-6 lg:px-8">
        <div className="h-10 w-64 animate-pulse rounded-xl bg-slate-200/70" />
        <div className="h-44 animate-pulse rounded-2xl bg-white shadow-sm" />
        <div className="h-80 animate-pulse rounded-2xl bg-white shadow-sm" />
        <div className="grid gap-5 lg:grid-cols-2">
          <div className="h-64 animate-pulse rounded-2xl bg-white shadow-sm" />
          <div className="h-64 animate-pulse rounded-2xl bg-white shadow-sm" />
        </div>
      </main>
    )
  }

  if (error || !data) {
    return (
      <main className="flex min-h-screen items-center justify-center px-4">
        <div className="max-w-md rounded-2xl border border-red-200 bg-white p-6 text-center shadow-card">
          <AlertCircle className="mx-auto h-10 w-10 text-red-500" />
          <h1 className="mt-3 text-lg font-bold text-slate-900">โหลดข้อมูลพยากรณ์ไม่สำเร็จ</h1>
          <p className="mt-1 text-sm text-slate-500">{error || 'ไม่พบไฟล์ /data/forecast.json'}</p>
          <button
            type="button"
            onClick={loadForecast}
            className="mt-4 inline-flex items-center gap-2 rounded-xl bg-sky-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-sky-700"
          >
            <RefreshCw className="h-4 w-4" />
            ลองใหม่อีกครั้ง
          </button>
        </div>
      </main>
    )
  }

  return (
    <div className="min-h-screen">
      <main className="mx-auto max-w-6xl space-y-5 px-4 py-6 sm:px-6 sm:py-8 lg:px-8">
        <HeaderStatusCard data={data} />

        <ForecastChartCard data={data} />

        <div className="grid gap-5 lg:grid-cols-2">
          <ShapExplainCard factors={data.shap_top_factors} />
          <ExerciseWindowCard windowInfo={data.best_exercise_window} />
        </div>

        <AccuracyTrackerCard accuracy={accuracy} />

        <ModelFooter
          metrics={data.model_metrics}
          dataSource={data.data_source}
        />
      </main>
    </div>
  )
}
