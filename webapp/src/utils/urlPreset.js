/**
 * Liest Voreinstellungen aus der Adresszeile, damit sich eine Ansicht mit
 * festen Werten direkt per Link öffnen lässt (z. B. für eine Vorführung).
 *
 * Unterstützte Parameter:
 *   ansicht   karte | vorhersage | datum | feiertage | schulferien |
 *             sensitivitaet | anomalie
 *   station   Stations-ID, z. B. 720_Schwyz_R1
 *   datum     Datum für die Datums-Analyse, JJJJ-MM-TT
 *   Live-Vorhersage:
 *   stunde (0..23), wochentag (0 = Montag .. 6), monat (1..12), tag (1..31),
 *   jahr, temp (°C), regen (mm), sonne (min/h), schnee (cm),
 *   wetter (klar | bewoelkt | regen | schnee), feiertag (0/1), ferien (0/1)
 *
 * Beispiel:
 *   /?ansicht=vorhersage&station=720_Schwyz_R1&stunde=3&wochentag=3&monat=2
 */

const VIEWS = [
  'karte', 'vorhersage', 'datum', 'feiertage', 'schulferien',
  'sensitivitaet', 'anomalie'
]

// Wetterkategorie aus dem Klartext in den LabelEncoder-Index übersetzen
const WEATHER_CATS = { klar: 0, bewoelkt: 1, regen: 3, schnee: 4 }

// Numerische Eingaben: Parametername → Schlüssel in den Eingaben
const NUMERIC_KEYS = {
  stunde: 'hour',
  wochentag: 'dayOfWeek',
  monat: 'month',
  tag: 'day',
  jahr: 'year',
  temp: 'temp',
  regen: 'rain',
  sonne: 'sun',
  schnee: 'snow'
}

// Liest einmalig alle Voreinstellungen aus window.location.search
export function readUrlPreset() {
  const params = new URLSearchParams(window.location.search)

  const view = VIEWS.includes(params.get('ansicht')) ? params.get('ansicht') : null
  const stationId = params.get('station')
  const datum = /^\d{4}-\d{2}-\d{2}$/.test(params.get('datum') || '')
    ? params.get('datum')
    : ''

  // Eingaben der Live-Vorhersage, nur wenn mindestens ein Wert gesetzt ist
  const inputs = {}
  for (const [param, key] of Object.entries(NUMERIC_KEYS)) {
    const raw = params.get(param)
    if (raw !== null && raw !== '' && !Number.isNaN(Number(raw))) {
      inputs[key] = Number(raw)
    }
  }
  const wetter = params.get('wetter')
  if (wetter in WEATHER_CATS) inputs.weatherCat = WEATHER_CATS[wetter]
  if (params.has('feiertag')) inputs.isHoliday = params.get('feiertag') === '1'
  if (params.has('ferien')) inputs.isSchoolHoliday = params.get('ferien') === '1'

  return {
    view,
    stationId,
    datum,
    inputs: Object.keys(inputs).length > 0 ? inputs : null
  }
}
