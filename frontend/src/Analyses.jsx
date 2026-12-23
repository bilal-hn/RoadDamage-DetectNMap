import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowRight, Download, FileImage, MapPin, ScanLine, UploadCloud, X } from 'lucide-react'
import { api, apiUrl } from './api'
import { LocationPicker } from './ReportMap'
import { category, formatConfidence, formatDate, formatNumber, hasCoordinates } from './reports'

const formats = ['image/jpeg', 'image/png', 'image/webp']
const maximumBytes = 12 * 1024 * 1024

export function NewAnalysis({ onAnalyzed }) {
  const input = useRef(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [location, setLocation] = useState('')
  const [latitude, setLatitude] = useState('')
  const [longitude, setLongitude] = useState('')
  const [showMap, setShowMap] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!file) {
      setPreview('')
      return
    }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function selectFile(candidate) {
    if (!candidate) return
    setError('')
    if (candidate.type ? !formats.includes(candidate.type) : !/\.(jpe?g|png|webp)$/i.test(candidate.name)) {
      setError('Choose a JPEG, PNG, or WebP image.')
      return
    }
    if (!candidate.size || candidate.size > maximumBytes) {
      setError('Choose a readable image up to 12 MiB.')
      return
    }
    setFile(candidate)
  }

  async function submit(event) {
    event.preventDefault()
    if (busy) return
    setError('')
    if (!file) {
      setError('Choose a road image to analyze.')
      input.current?.focus()
      return
    }

    const lat = latitude.trim()
    const lon = longitude.trim()
    if (Boolean(lat) !== Boolean(lon)) {
      setError('Enter both latitude and longitude, or leave both fields empty.')
      return
    }

    const data = new FormData()
    data.append('image', file)
    if (location.trim()) data.append('location_name', location.trim())
    if (lat && lon) {
      data.append('latitude', lat)
      data.append('longitude', lon)
    }

    setBusy(true)
    try {
      onAnalyzed(await api('/analyses', { method: 'POST', body: data }))
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <form className="analysis-form" onSubmit={submit}>
      <fieldset disabled={busy}>
        <div className="panel form-panel">
          <h2>Road image</h2>
          <div
            className={`dropzone ${dragging ? 'is-dragging' : ''} ${file ? 'has-preview' : ''}`}
            onDragEnter={(event) => { event.preventDefault(); if (!busy) setDragging(true) }}
            onDragOver={(event) => event.preventDefault()}
            onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false) }}
            onDrop={(event) => {
              event.preventDefault()
              setDragging(false)
              if (!busy) selectFile(event.dataTransfer.files[0])
            }}
          >
            {file ? (
              <>
                {preview && <img className="upload-preview" src={preview} alt="Selected road image" />}
                <div className="selected-file">
                  <FileImage size={20} aria-hidden="true" />
                  <span>{file.name}</span>
                  <button
                    type="button"
                    className="icon-button"
                    aria-label="Remove selected image"
                    onClick={() => { setFile(null); setError(''); input.current.value = ''; input.current.focus() }}
                  >
                    <X size={16} aria-hidden="true" />
                  </button>
                </div>
              </>
            ) : (
              <>
                <span className="upload-icon"><UploadCloud size={23} aria-hidden="true" /></span>
                <strong>Drop a road image here</strong>
                <span className="muted">JPEG, PNG or WebP · Up to 12 MiB</span>
              </>
            )}
            <input
              className="visually-hidden file-input"
              ref={input}
              id="image"
              type="file"
              accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
              onChange={(event) => {
                selectFile(event.target.files[0])
                event.target.value = ''
              }}
            />
            <label className="button button-outline file-label" htmlFor="image">
              {file ? 'Change image' : 'Choose image'}
            </label>
          </div>
        </div>

        <div className="panel form-panel">
          <div className="section-heading">
            <h2>Location</h2>
            <span className="muted small">Optional</span>
          </div>
          <label className="field" htmlFor="location">
            Road or location name
            <input id="location" maxLength={160} value={location} onChange={(event) => setLocation(event.target.value)} />
          </label>
          <div className="field-grid">
            <label className="field" htmlFor="latitude">
              Latitude
              <input id="latitude" type="number" min="-90" max="90" step="any" placeholder="e.g. 31.5204" value={latitude} onChange={(event) => setLatitude(event.target.value)} />
            </label>
            <label className="field" htmlFor="longitude">
              Longitude
              <input id="longitude" type="number" min="-180" max="180" step="any" placeholder="e.g. 74.3587" value={longitude} onChange={(event) => setLongitude(event.target.value)} />
            </label>
          </div>
          <button type="button" className="link-button" aria-expanded={showMap} onClick={() => setShowMap(!showMap)}>
            <MapPin size={16} aria-hidden="true" /> {showMap ? 'Hide location map' : 'Choose a point on the map'}
          </button>
          {showMap && (
            <>
              <p className="muted small">Click the map to fill the coordinate fields.</p>
              <LocationPicker latitude={latitude} longitude={longitude} onPick={(lat, lon) => {
                if (!busy) { setLatitude(lat); setLongitude(lon) }
              }} />
            </>
          )}
        </div>

        <div className="form-actions">
          {error && <p className="error-message" role="alert">{error}</p>}
          <button className="button button-primary" type="submit">
            <ScanLine size={18} aria-hidden="true" /> {busy ? 'Analyzing image…' : 'Analyze image'}
          </button>
          {busy && <span className="visually-hidden" role="status">Analyzing image. This can take a moment.</span>}
        </div>
      </fieldset>
    </form>
  )
}

function DetectionImage({ report }) {
  const [showBoxes, setShowBoxes] = useState(true)
  const [loadFailed, setLoadFailed] = useState(false)

  return (
    <section className="panel image-panel" aria-labelledby="image-heading">
      <div className="section-heading">
        <h2 id="image-heading">Analyzed image</h2>
        {report.detections.length > 0 && (
          <label className="toggle-label">
            <input type="checkbox" checked={showBoxes} onChange={(event) => setShowBoxes(event.target.checked)} />
            Show boxes
          </label>
        )}
      </div>
      {loadFailed ? (
        <p className="error-message" role="status">The saved image could not be loaded.</p>
      ) : (
        <div className="image-frame" style={{ aspectRatio: `${report.width} / ${report.height}` }}>
          <img
            src={apiUrl(`/analyses/${report.id}/image`)}
            width={report.width}
            height={report.height}
            alt={`Analyzed road: ${report.filename}`}
            onError={() => setLoadFailed(true)}
          />
          {showBoxes && report.detections.map(({ code, label, confidence, box }, index) => {
            const [left, top, right, bottom] = box
            const info = category(code)
            return (
              <div
                aria-hidden="true"
                className="detection-box"
                key={index}
                style={{
                  '--box-color': info.box,
                  left: `${left / report.width * 100}%`,
                  top: `${top / report.height * 100}%`,
                  width: `${(right - left) / report.width * 100}%`,
                  height: `${(bottom - top) / report.height * 100}%`,
                }}
              >
                <span>{label || info.label} {formatConfidence(confidence)}</span>
              </div>
            )
          })}
        </div>
      )}
    </section>
  )
}

export function AnalysisDetails({ report }) {
  return (
    <>
      <div className="result-actions">
        <a className="button button-outline" href="#/history"><ArrowLeft size={16} aria-hidden="true" /> History</a>
        <a className="button button-outline" href={apiUrl(`/analyses/${report.id}/download`)} download><Download size={16} aria-hidden="true" /> Download JSON</a>
        <a className="button button-primary" href={apiUrl(`/analyses/${report.id}/annotated`)} download><Download size={16} aria-hidden="true" /> Download annotated image</a>
      </div>
      <div className="result-grid">
        <DetectionImage report={report} />
        <div className="panel result-panel">
          <div className="section-heading">
            <h2>Detected defects</h2>
            <span className="count-chip">{formatNumber(report.detections.length)}</span>
          </div>
          {report.detections.length ? (
            <ul className="detection-list">
              {report.detections.map(({ code, label, confidence }, index) => {
                const info = category(code)
                return (
                  <li key={index}>
                    <span className="color-dot" style={{ '--category-color': info.color }} aria-hidden="true" />
                    <span>{label || info.label}<small>{code}</small></span>
                    <strong>{formatConfidence(confidence)}</strong>
                  </li>
                )
              })}
            </ul>
          ) : (
            <p className="muted">No defects were detected in this image.</p>
          )}
          <dl className="report-details">
            <div><dt>Submitted</dt><dd>{formatDate(report.created_at)}</dd></div>
            <div><dt>Location</dt><dd>{report.location_name || '—'}</dd></div>
            <div><dt>GPS</dt><dd>{hasCoordinates(report) ? `${report.latitude}, ${report.longitude}` : '—'}</dd></div>
            <div><dt>Model</dt><dd>{report.model_version}</dd></div>
          </dl>
        </div>
      </div>
    </>
  )
}

export function ReportTable({ reports }) {
  return (
    <div className="table-scroll">
      <table className="report-table">
        <thead><tr><th scope="col">Image</th><th scope="col">Location</th><th scope="col">Defects</th><th scope="col">Submitted</th><th scope="col"><span className="visually-hidden">Details</span></th></tr></thead>
        <tbody>
          {reports.map((report) => (
            <tr key={report.id}>
              <td><span className="table-image"><FileImage size={17} aria-hidden="true" />{report.filename}</span></td>
              <td>{report.location_name || (hasCoordinates(report) ? `${report.latitude.toFixed(4)}, ${report.longitude.toFixed(4)}` : '—')}</td>
              <td>{formatNumber(report.detections.length)}</td>
              <td>{formatDate(report.created_at)}</td>
              <td><a className="table-view" aria-label={`View analysis for ${report.filename}`} href={`#/report/${report.id}`}>View <ArrowRight size={15} aria-hidden="true" /></a></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
