import { useMemo, useState, useEffect } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Cell
} from 'recharts'
import { useModelWeights } from '../hooks/useModelWeights.js'
import { mlpForward, linearForward } from '../utils/modelForward.js'
import {
  buildFeatureVector,
  DEFAULT_INPUTS,
  MONTHS,
  WEEKDAYS,
  WEATHER_OPTIONS
} from '../utils/featureBuilder.js'
import { findSwissHoliday } from '../utils/swissHolidays.js'

// Prüft, ob ein Datum ein Schwyzer Feiertag ist (dieselben 14 Tage wie im Training)
function isSwissHoliday(date) {
  return findSwissHoliday(date.getFullYear(), date.getMonth() + 1, date.getDate()) !== null
}

// WMO-Wettercodes → weather_cat (0=Clear, 1=Cloudy, 3=Rain, 4=Snow)
function wmoCat(code) {
  if (code === 0 || code === 1) return 0
  if (code <= 3 || code === 45 || code === 48) return 1
  if ((code >= 71 && code <= 77) || code === 85 || code === 86) return 4
  return 3
}

// Heutige Datums-Eingaben (ohne Wetter – wird separat geladen)
function todayInputs() {
  const now = new Date()
  const jsDay = now.getDay()
  return {
    ...DEFAULT_INPUTS,
    year: now.getFullYear(),
    hour: now.getHours(),
    dayOfWeek: jsDay === 0 ? 6 : jsDay - 1,
    month: now.getMonth() + 1,
    day: now.getDate(),
    isHoliday: isSwissHoliday(now)
  }
}

// Animations-Wrapper: rendert die Zahl bei Wert-Wechsel mit fade+slide-in
function AnimatedNumber({ value }) {
  return (
    <div
      key={value}
      className="animate-prediction metric-display text-[3.4rem] sm:text-[3.8rem] leading-[0.95]"
    >
      {value}
    </div>
  )
}

function PredictionCard({ title, value, r2, color, accent }) {
  return (
    <div className="card p-6 flex flex-col relative overflow-hidden">
      <div
        aria-hidden
        className="absolute inset-x-0 top-0 h-px"
        style={{ background: color, opacity: 0.5 }}
      />
      <div className="flex items-center justify-between mb-5">
        <div className="flex items-center gap-2.5">
          <span
            className="inline-block w-1.5 h-1.5 rounded-full"
            style={{ background: color }}
          />
          <h3 className="text-[0.95rem] tracking-tightish">{title}</h3>
          {accent && (
            <span className="text-[10px] eyebrow text-[var(--accent)]">primär</span>
          )}
        </div>
        <span
          className="text-[11px] font-mono px-2 py-0.5 rounded-full text-[var(--text-secondary)]"
          style={{ background: 'var(--bg-elevated)', border: '1px solid var(--border)' }}
        >
          R² <span style={{ color }}>{r2.toFixed(2)}</span>
        </span>
      </div>
      <AnimatedNumber value={value} />
      <div className="text-xs text-[var(--text-muted)] mt-3">
        Fahrzeuge pro Stunde
      </div>
    </div>
  )
}

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload || !payload.length) return null
  return (
    <div className="chart-tooltip">
      <div className="font-mono mb-1">{String(label).padStart(2, '0')}:00 Uhr</div>
      {payload.map((p) => (
        <div key={p.dataKey} className="row">
          <span className="label" style={{ color: p.color }}>
            {p.name}
          </span>
          <span>{p.value}</span>
        </div>
      ))}
    </div>
  )
}

export default function LiveVorhersage({ station, presetInputs, onGoToMap }) {
  const { loading, weights, error } = useModelWeights(station.id)
  // Voreinstellungen aus der Adresse haben Vorrang vor dem heutigen Datum
  const [inputs, setInputs] = useState(() =>
    presetInputs ? { ...todayInputs(), ...presetInputs } : todayInputs()
  )
  // Sichtbarkeit der Modelle im 24-Stunden-Verlauf (mindestens eines bleibt an)
  const [showMlp, setShowMlp] = useState(true)
  const [showLr, setShowLr] = useState(true)

  // Aktuelles Wetter für Kanton Schwyz (47.02°N, 8.65°E) von Open-Meteo laden
  // (entfällt, wenn die Eingaben aus der Adresse kommen)
  useEffect(() => {
    if (presetInputs) return
    fetch(
      'https://api.open-meteo.com/v1/forecast?latitude=47.02&longitude=8.65' +
      '&current=temperature_2m,precipitation,snowfall,weathercode,cloud_cover,is_day&timezone=Europe%2FZurich'
    )
      .then(r => r.json())
      .then(data => {
        const cur = data.current
        if (!cur) return
        // Sonnenschein in Minuten pro Stunde (wie MeteoSchweiz sre000h0),
        // grob aus der Bewölkung geschätzt; nachts 0
        const sun = cur.is_day === 0 ? 0 : Math.round(60 * Math.max(0, 1 - (cur.cloud_cover ?? 50) / 100))
        setInputs(s => ({
          ...s,
          temp: Math.round(cur.temperature_2m ?? s.temp),
          rain: Math.min(20, parseFloat((cur.precipitation ?? 0).toFixed(1))),
          // Open-Meteo liefert snowfall bereits in cm, wie snow_1h im Training
          snow: Math.min(10, parseFloat((cur.snowfall ?? 0).toFixed(1))),
          sun,
          weatherCat: wmoCat(cur.weathercode ?? cur.weather_code ?? 0)
        }))
      })
      .catch(() => {})
  }, [])

  // Festes Y-Maximum über alle 24 Stunden mit DEFAULT_INPUTS – unabhängig von Eingaben
  const fixedYMax = useMemo(() => {
    if (!weights) return 2000
    const maxVal = Math.max(...Array.from({ length: 24 }, (_, h) => {
      const v = buildFeatureVector({ ...DEFAULT_INPUTS, hour: h }, weights.mlp.features)
      return Math.max(mlpForward(v, weights.mlp), linearForward(v, weights.linear))
    }))
    return Math.ceil(maxVal / 100) * 100
  }, [weights])

  const update = (key) => (e) => {
    const val = e.target ? e.target.value : e
    setInputs((s) => ({ ...s, [key]: typeof val === 'string' ? Number(val) : val }))
  }

  // Vorhersage für aktuelle Eingaben
  const prediction = useMemo(() => {
    if (!weights) return { mlp: 0, linear: 0 }
    const v = buildFeatureVector(inputs, weights.mlp.features)
    return {
      mlp: mlpForward(v, weights.mlp),
      linear: linearForward(v, weights.linear)
    }
  }, [inputs, weights])

  // 24h-Verlauf für das Balkendiagramm
  const dayPredictions = useMemo(() => {
    if (!weights) return []
    return Array.from({ length: 24 }, (_, h) => {
      const v = buildFeatureVector({ ...inputs, hour: h }, weights.mlp.features)
      return {
        hour: h,
        DNN: mlpForward(v, weights.mlp),
        LR: linearForward(v, weights.linear)
      }
    })
  }, [inputs, weights])

  if (loading) {
    return (
      <div className="card p-16 text-center">
        <div className="inline-flex items-center gap-3 text-[var(--text-muted)] text-sm">
          <span className="inline-block w-1.5 h-1.5 rounded-full bg-[var(--accent)] animate-pulse" />
          Modell wird geladen
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="card p-10 max-w-md mx-auto text-center">
        <div className="eyebrow mb-2">Fehler</div>
        <h3 className="mb-2">Modell nicht verfügbar</h3>
        <p className="text-sm text-[var(--text-muted)]">
          Gewichte für Station <span className="font-mono">{station.id}</span> noch nicht
          exportiert.
        </p>
      </div>
    )
  }

  const mlpR2 = station.metrics.mlp.r2
  const lrR2 = station.metrics.linear.r2

  return (
    <div className="space-y-8">
      <div className="stagger-in">
        <h1 className="mb-2">
          <span className="text-[var(--text-secondary)]">Was sagt das Modell</span>{' '}
          – für diese Bedingungen?
        </h1>
        <p className="text-sm text-[var(--text-secondary)] max-w-prose">
          Stelle Uhrzeit, Wetter und Kalender frei ein. DNN und lineare Regression
          rechnen die Prognose live im Browser.
        </p>
      </div>

      <div className="grid lg:grid-cols-5 gap-6">
        {/* Linkes Panel: Eingabeformular */}
        <aside className="lg:col-span-2 card p-6 stagger-in">
          <div className="flex items-baseline justify-between mb-5">
            <h2>Eingaben</h2>
            <span className="eyebrow">Parameter</span>
          </div>

          <div className="mb-6 pb-5 border-b border-[var(--border)]">
            <div className="eyebrow mb-1.5">Station</div>
            <div className="flex items-center justify-between gap-3">
              <div className="text-sm text-[var(--text-primary)] truncate">
                {station.name} <span className="text-[var(--text-muted)]">· {station.direction}</span>
              </div>
              <button onClick={onGoToMap} className="btn-link shrink-0">
                Ändern
              </button>
            </div>
          </div>

        <div className="space-y-5">
          <Slider
            label="Uhrzeit"
            value={inputs.hour}
            min={0}
            max={23}
            onChange={update('hour')}
            display={`${String(inputs.hour).padStart(2, '0')}:00 Uhr`}
          />

          <Field label="Wochentag">
            <select value={inputs.dayOfWeek} onChange={update('dayOfWeek')}>
              {WEEKDAYS.map((d, i) => (
                <option key={i} value={i}>
                  {d}
                </option>
              ))}
            </select>
          </Field>

          <Field label="Monat">
            <select value={inputs.month} onChange={update('month')}>
              {MONTHS.map((m, i) => (
                <option key={i} value={i + 1}>
                  {m}
                </option>
              ))}
            </select>
          </Field>

          <Slider
            label="Temperatur"
            value={inputs.temp}
            min={-10}
            max={35}
            step={1}
            onChange={update('temp')}
            display={`${inputs.temp}°C`}
          />

          <Slider
            label="Niederschlag (rain_1h)"
            value={inputs.rain}
            min={0}
            max={20}
            step={0.5}
            onChange={update('rain')}
            display={`${inputs.rain.toFixed(1)} mm`}
          />

          <Slider
            label="Sonnenschein (sun_1h)"
            value={inputs.sun}
            min={0}
            max={60}
            step={5}
            onChange={update('sun')}
            display={`${inputs.sun} min/h`}
          />

          <Slider
            label="Neuschnee (snow_1h)"
            value={inputs.snow}
            min={0}
            max={10}
            step={0.5}
            onChange={update('snow')}
            display={`${inputs.snow.toFixed(1)} cm`}
          />

          <Field label="Wetterkategorie">
            <div className="radio-pill">
              {WEATHER_OPTIONS.map((w) => (
                <span key={w.id}>
                  <input
                    type="radio"
                    name="weather"
                    id={`w-${w.id}`}
                    checked={inputs.weatherCat === w.cat}
                    onChange={() => setInputs((s) => ({ ...s, weatherCat: w.cat }))}
                  />
                  <label htmlFor={`w-${w.id}`}>{w.label}</label>
                </span>
              ))}
            </div>
          </Field>

          <Field label="Feiertag">
            <label className="toggle">
              <input
                type="checkbox"
                checked={inputs.isHoliday}
                onChange={(e) =>
                  setInputs((s) => ({ ...s, isHoliday: e.target.checked }))
                }
              />
              <span className="slider" />
            </label>
          </Field>

          <Field label="Schulferien">
            <label className="toggle">
              <input
                type="checkbox"
                checked={inputs.isSchoolHoliday}
                onChange={(e) =>
                  setInputs((s) => ({ ...s, isSchoolHoliday: e.target.checked }))
                }
              />
              <span className="slider" />
            </label>
          </Field>
        </div>
      </aside>

        {/* Rechtes Panel: Ergebnisse */}
        <section className="lg:col-span-3 space-y-6 stagger-in" style={{ animationDelay: '80ms' }}>
          <div className="grid sm:grid-cols-2 gap-4">
            <PredictionCard
              title="DNN"
              value={prediction.mlp}
              r2={mlpR2}
              color="var(--accent)"
              accent
            />
            <PredictionCard
              title="Lineare Regression"
              value={prediction.linear}
              r2={lrR2}
              color="var(--lr-color)"
            />
          </div>

          <div className="card p-6">
            <div className="flex items-baseline justify-between mb-4">
              <h3>24-Stunden Verlauf</h3>
              <span className="text-xs text-[var(--text-muted)]">
                Aktuelle Stunde hervorgehoben
              </span>
            </div>
            <div style={{ width: '100%', height: 280 }}>
              <ResponsiveContainer>
                <BarChart data={dayPredictions} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
                  <CartesianGrid stroke="var(--border)" strokeDasharray="2 3" />
                  <XAxis
                    dataKey="hour"
                    stroke="var(--text-muted)"
                    tick={{ fontSize: 11 }}
                  />
                  <YAxis domain={[0, fixedYMax]} stroke="var(--text-muted)" tick={{ fontSize: 11 }} />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                    content={<CustomTooltip />}
                  />
                  {showMlp && (
                    <Bar dataKey="DNN" name="DNN" animationDuration={400} radius={[2, 2, 0, 0]}>
                      {dayPredictions.map((entry, i) => (
                        <Cell
                          key={`mlp-${i}`}
                          fill="var(--accent)"
                          fillOpacity={entry.hour === inputs.hour ? 1 : 0.28}
                        />
                      ))}
                    </Bar>
                  )}
                  {showLr && (
                    <Bar dataKey="LR" name="LR" animationDuration={400} radius={[2, 2, 0, 0]}>
                      {dayPredictions.map((entry, i) => (
                        <Cell
                          key={`lr-${i}`}
                          fill="var(--lr-color)"
                          fillOpacity={entry.hour === inputs.hour ? 1 : 0.28}
                        />
                      ))}
                    </Bar>
                  )}
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="flex items-center gap-5 mt-3 text-xs text-[var(--text-muted)]">
              <LegendToggle
                color="var(--accent)"
                label="DNN"
                checked={showMlp}
                disabled={showMlp && !showLr}
                onChange={setShowMlp}
              />
              <LegendToggle
                color="var(--lr-color)"
                label="Lineare Regression"
                checked={showLr}
                disabled={showLr && !showMlp}
                onChange={setShowLr}
              />
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}

// Legenden-Eintrag mit Häkchen: blendet das Modell im Verlauf ein oder aus.
// disabled verhindert, dass beide Modelle gleichzeitig ausgeblendet werden.
function LegendToggle({ color, label, checked, disabled, onChange }) {
  return (
    <label
      className="inline-flex items-center gap-2 select-none"
      style={{ cursor: disabled ? 'not-allowed' : 'pointer' }}
      title={disabled ? 'Mindestens ein Modell bleibt sichtbar' : undefined}
    >
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
        style={{ accentColor: color }}
      />
      <span
        className="inline-block w-2 h-2 rounded-full"
        style={{ background: color, opacity: checked ? 1 : 0.35 }}
      />
      <span style={{ opacity: checked ? 1 : 0.6 }}>{label}</span>
    </label>
  )
}

// Wiederverwendbarer Schieberegler-Block mit Label und Wert-Anzeige
function Slider({ label, value, min, max, step = 1, onChange, display }) {
  return (
    <div>
      <div className="flex items-baseline justify-between mb-2.5">
        <label className="eyebrow">{label}</label>
        <span className="font-mono text-sm text-[var(--text-primary)]">{display}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={onChange}
      />
    </div>
  )
}

function Field({ label, children }) {
  return (
    <div>
      <div className="eyebrow mb-2.5">{label}</div>
      {children}
    </div>
  )
}
