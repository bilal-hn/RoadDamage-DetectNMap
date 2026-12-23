import { useEffect, useState } from 'react'
import { divIcon } from 'leaflet'
import { MapContainer, Marker, Popup, TileLayer, useMap, useMapEvent } from 'react-leaflet'
import 'leaflet/dist/leaflet.css'
import { formatDate, formatNumber, hasCoordinates } from './reports'

const startCenter = [23, 0]
const startZoom = 2

const pinIcon = divIcon({
  className: 'road-map-pin',
  html: '<span aria-hidden="true"></span>',
  iconSize: [24, 30],
  iconAnchor: [12, 28],
  popupAnchor: [0, -26],
})

function MapTiles() {
  const [unavailable, setUnavailable] = useState(false)
  return (
    <>
      <TileLayer
        attribution='© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        maxZoom={19}
        eventHandlers={{ tileerror: () => setUnavailable(true) }}
      />
      {unavailable && (
        <div className="map-tiles-status" role="status">Some map tiles could not load.</div>
      )}
    </>
  )
}

function ReportPins({ reports }) {
  const map = useMap()

  useEffect(() => {
    if (reports.length === 1) {
      map.setView([reports[0].latitude, reports[0].longitude], 14)
    } else if (reports.length > 1) {
      map.fitBounds(reports.map(({ latitude, longitude }) => [latitude, longitude]), {
        padding: [45, 45],
        maxZoom: 15,
      })
    } else {
      map.setView(startCenter, startZoom)
    }
  }, [map, reports])

  return reports.map((report) => {
    const label = report.location_name || report.filename
    const count = report.detections.length
    return (
      <Marker
        key={report.id}
        position={[report.latitude, report.longitude]}
        icon={pinIcon}
        title={label}
        alt={label}
      >
        <Popup>
          <div className="map-popup">
            <strong>{label}</strong>
            <span>{formatNumber(count)} {count === 1 ? 'defect' : 'defects'}</span>
            <span>{formatDate(report.created_at)}</span>
            <a href={`#/report/${report.id}`}>View analysis</a>
          </div>
        </Popup>
      </Marker>
    )
  })
}

function PinPicker({ coordinates, onPick }) {
  useMapEvent('click', ({ latlng }) => {
    onPick(latlng.lat.toFixed(6), latlng.wrap().lng.toFixed(6))
  })

  if (!coordinates) return null

  return <Marker position={coordinates} icon={pinIcon} title="Selected location" />
}

export function LocationPicker({ latitude, longitude, onPick }) {
  const parsed = [Number(latitude), Number(longitude)]
  const coordinates = latitude.trim() && longitude.trim()
    && Number.isFinite(parsed[0]) && Number.isFinite(parsed[1])
    && Math.abs(parsed[0]) <= 90 && Math.abs(parsed[1]) <= 180 ? parsed : null
  return (
    <div className="map-frame picker-map" role="region" aria-label="Map for choosing report coordinates">
      <MapContainer center={coordinates || startCenter} zoom={coordinates ? 13 : startZoom} scrollWheelZoom={false}>
        <MapTiles />
        <PinPicker coordinates={coordinates} onPick={onPick} />
      </MapContainer>
    </div>
  )
}

export default function ReportMap({ reports }) {
  const mapped = reports.filter(hasCoordinates)
  return (
    <div className="map-frame reports-map" role="region" aria-label="Map of reported road defects">
      <MapContainer center={startCenter} zoom={startZoom} scrollWheelZoom={false}>
        <MapTiles />
        <ReportPins reports={mapped} />
      </MapContainer>
    </div>
  )
}
