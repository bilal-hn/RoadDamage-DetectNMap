import { useEffect, useState } from 'react'
import {
  Activity, ArrowRight, ChevronLeft, ChevronRight, ClipboardList, Crosshair,
  FileImage, LayoutDashboard, MapPin, MapPinned, Plus, ScanLine, TriangleAlert,
} from 'lucide-react'
import { AnalysisDetails, NewAnalysis, ReportTable } from './Analyses'
import ReportMap from './ReportMap'
import { api } from './api'
import { categories, category, formatConfidence, formatNumber } from './reports'

const navigation = [
  { page: '', label: 'Overview', icon: LayoutDashboard },
  { page: 'new', label: 'New analysis', icon: ScanLine },
  { page: 'history', label: 'History', icon: ClipboardList },
  { page: 'map', label: 'Damage map', icon: MapPinned },
]

function useApi(path) {
  const [request, setRequest] = useState(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    api(path, { signal: controller.signal }).then(
      (data) => {
        if (!controller.signal.aborted) setRequest({ path, attempt, data })
      },
      (error) => {
        if (!controller.signal.aborted) setRequest({ path, attempt, error: error.message })
      },
    )
    return () => controller.abort()
  }, [path, attempt])

  const current = request?.path === path && request.attempt === attempt ? request : null
  return { data: current?.data, error: current?.error, retry: () => setAttempt((previous) => previous + 1) }
}

function RequestState({ error, retry }) {
  if (!error) return <p className="panel request-state muted" role="status">Loading reports…</p>
  return (
    <div className="panel request-state">
      <p className="error-message" role="alert">{error}</p>
      <button className="button button-outline" type="button" onClick={retry}>Try again</button>
    </div>
  )
}

function PageHeading({ title, description, action }) {
  return (
    <header className="page-heading">
      <div><h1>{title}</h1>{description && <p>{description}</p>}</div>
      {action}
    </header>
  )
}

function NewAnalysisLink() {
  return <a className="button button-primary" href="#/new"><Plus size={18} aria-hidden="true" /> New analysis</a>
}

function MetricCard({ title, value, icon: Icon }) {
  return (
    <div className="panel metric">
      <span className="metric-icon"><Icon size={20} aria-hidden="true" /></span>
      <p>{title}</p>
      <strong>{value}</strong>
    </div>
  )
}

function Distribution({ summary }) {
  const counts = new Map(summary.category_distribution.map(({ code, count, label }) => [code, { count, label }]))
  return (
    <section className="panel dashboard-panel">
      <h2>Damage categories</h2>
      <ul className="distribution-list">
        {Object.entries(categories).map(([code, info]) => {
          const item = counts.get(code)
          const count = item?.count || 0
          const share = summary.total_defects ? count / summary.total_defects : 0
          return (
            <li key={code}>
              <div><span>{item?.label || info.label}</span><strong>{formatNumber(count)}</strong></div>
              <div className="track" aria-hidden="true"><span style={{ width: `${share * 100}%`, backgroundColor: info.color }} /></div>
            </li>
          )
        })}
      </ul>
    </section>
  )
}

function ConfidencePanel({ confidence }) {
  return (
    <section className="panel dashboard-panel">
      <h2>Detection confidence</h2>
      {confidence.count ? (
        <>
          <strong className="confidence-value">{formatConfidence(confidence.mean)}</strong>
          <p className="muted small">Average across {formatNumber(confidence.count)} detections</p>
        </>
      ) : <p className="muted">Confidence statistics appear after the first detected defect.</p>}
      <dl className="confidence-range">
        <div><dt>Lowest</dt><dd>{formatConfidence(confidence.min)}</dd></div>
        <div><dt>Highest</dt><dd>{formatConfidence(confidence.max)}</dd></div>
      </dl>
    </section>
  )
}

function GeographicPreview() {
  const { data, error, retry } = useApi('/map')
  if (!data) return <RequestState error={error} retry={retry} />
  if (!data.items.length) {
    return <p className="muted empty-message">No located submissions have detected defects.</p>
  }
  return (
    <div className="geographic-preview">
      <ReportMap reports={data.items} />
    </div>
  )
}

function OverviewPage() {
  const { data, error, retry } = useApi('/dashboard')
  return (
    <>
      <PageHeading title="Overview" description="Track analyzed road images and reported defects." action={<NewAnalysisLink />} />
      {data ? (
        <>
          <div className="metric-grid">
            <MetricCard title="Images analyzed" value={formatNumber(data.total_images)} icon={FileImage} />
            <MetricCard title="Defects detected" value={formatNumber(data.total_defects)} icon={TriangleAlert} />
            <MetricCard title="Mapped damage reports" value={formatNumber(data.geotagged_reports)} icon={MapPin} />
            <MetricCard title="Average confidence" value={formatConfidence(data.confidence.mean)} icon={Activity} />
          </div>
          <div className="dashboard-grid">
            <Distribution summary={data} />
            <ConfidencePanel confidence={data.confidence} />
          </div>
          <section className="panel geographic-panel">
            <div className="panel-heading geographic-heading">
              <div>
                <h2>Geographic distribution</h2>
                <p className="muted">
                  {formatNumber(data.geotagged_reports)} of {formatNumber(data.total_images)} submissions have coordinates and detected defects.
                </p>
              </div>
              <a className="button button-outline" href="#/map"><MapPinned size={17} aria-hidden="true" /> Open damage map</a>
            </div>
            {data.geotagged_reports > 0 && <GeographicPreview />}
          </section>
          <section className="panel">
            <div className="section-heading panel-heading">
              <h2>Recent submissions</h2>
              <a className="link-button" href="#/history">View history <ArrowRight size={16} aria-hidden="true" /></a>
            </div>
            {data.recent_submissions.length ? <ReportTable reports={data.recent_submissions} /> : (
              <p className="muted empty-message">Your completed analyses will appear here.</p>
            )}
          </section>
        </>
      ) : <RequestState error={error} retry={retry} />}
    </>
  )
}

const pageSize = 20

function HistoryPage() {
  const [page, setPage] = useState(0)
  const { data, error, retry } = useApi(`/analyses?limit=${pageSize}&offset=${page * pageSize}`)
  return (
    <>
      <PageHeading title="Analysis history" description="Reopen and download previous road assessments." action={<NewAnalysisLink />} />
      {data ? (
        <section className="panel">
          <div className="section-heading panel-heading">
            <h2>Reports</h2>
            <span className="muted small">{formatNumber(data.total)} total</span>
          </div>
          {data.items.length ? <ReportTable reports={data.items} /> : <p className="muted empty-message">No analyses to display.</p>}
          {data.total > pageSize && (
            <div className="pagination">
              <button type="button" className="button button-outline" disabled={page === 0} onClick={() => setPage(page - 1)}><ChevronLeft size={17} aria-hidden="true" /> Previous</button>
              <span>Page {page + 1} of {Math.ceil(data.total / pageSize)}</span>
              <button type="button" className="button button-outline" disabled={(page + 1) * pageSize >= data.total} onClick={() => setPage(page + 1)}>Next <ChevronRight size={17} aria-hidden="true" /></button>
            </div>
          )}
        </section>
      ) : <RequestState error={error} retry={retry} />}
    </>
  )
}

function MapPage() {
  const [selectedCode, setSelectedCode] = useState('')
  const { data, error, retry } = useApi('/map')
  const reports = data?.items.filter(({ detections }) =>
    !selectedCode || detections.some(({ code }) => code === selectedCode),
  )

  return (
    <>
      <PageHeading title="Damage map" description="Explore road damage reports with saved GPS coordinates." action={<NewAnalysisLink />} />
      {reports ? (
        <section className="panel map-panel">
          <div className="section-heading panel-heading">
            <h2>{formatNumber(reports.length)} {reports.length === 1 ? 'mapped report' : 'mapped reports'}</h2>
            <label className="map-filter" htmlFor="category-filter">
              Damage category
              <select id="category-filter" value={selectedCode} onChange={(event) => setSelectedCode(event.target.value)}>
                <option value="">All categories</option>
                {Object.keys(categories).map((code) => <option key={code} value={code}>{category(code).label}</option>)}
              </select>
            </label>
          </div>
          <ReportMap reports={reports} />
          {!reports.length && <p className="muted empty-message">{selectedCode ? 'No mapped reports match this category.' : 'Located reports with detected defects will appear here.'}</p>}
          {reports.length > 0 && <ReportTable reports={reports} />}
        </section>
      ) : <RequestState error={error} retry={retry} />}
    </>
  )
}

function ReportPage({ id }) {
  const { data, error, retry } = useApi(`/analyses/${encodeURIComponent(id)}`)
  return (
    <>
      <PageHeading title="Analysis results" description={data?.filename} />
      {data ? <AnalysisDetails report={data} /> : <RequestState error={error} retry={retry} />}
    </>
  )
}

function readRoute() {
  const [page = '', id] = window.location.hash.replace(/^#\/?/, '').split('/')
  if (page === 'report' && id) return { page, id }
  if (navigation.some((item) => item.page === page)) return { page }
  return { page: '' }
}

export default function App() {
  const [route, setRoute] = useState(readRoute)

  useEffect(() => {
    function updateRoute() {
      setRoute(readRoute())
      window.scrollTo({ top: 0 })
      document.getElementById('main-content')?.focus({ preventScroll: true })
    }
    window.addEventListener('hashchange', updateRoute)
    return () => window.removeEventListener('hashchange', updateRoute)
  }, [])

  const active = route.page === 'report' ? 'history' : route.page

  return (
    <div className="app">
      <a className="skip-link" href="#main-content" onClick={(event) => {
        event.preventDefault()
        document.getElementById('main-content').focus()
      }}>Skip to content</a>
      <aside className="sidebar">
        <a className="brand" href="#/">
          <span className="brand-icon"><Crosshair size={21} aria-hidden="true" /></span>
          <span>RoadDetection<span className="brand-suffix">-D&amp;M</span></span>
        </a>
        <nav className="navigation" aria-label="Main navigation">
          {navigation.map(({ page, label, icon: Icon }) => (
            <a href={`#/${page}`} key={page} aria-current={active === page ? 'page' : undefined}>
              <Icon size={19} aria-hidden="true" /><span>{label}</span>
            </a>
          ))}
        </nav>
      </aside>
      <main id="main-content" className="main" tabIndex={-1}>
        <div className="content">
          {route.page === '' && <OverviewPage />}
          {route.page === 'new' && (
            <>
              <PageHeading title="New analysis" description="Upload a road image to detect cracks and potholes." />
              <NewAnalysis onAnalyzed={(report) => { window.location.hash = `/report/${report.id}` }} />
            </>
          )}
          {route.page === 'history' && <HistoryPage />}
          {route.page === 'map' && <MapPage />}
          {route.page === 'report' && <ReportPage key={route.id} id={route.id} />}
        </div>
        <footer className="app-footer">Detection results support professional road inspections.</footer>
      </main>
    </div>
  )
}
