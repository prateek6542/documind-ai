
import { useCallback, useEffect, useRef, useState } from 'react'
import { Navigate, Route, Routes, useNavigate } from 'react-router-dom'
import api, { getErrorMessage } from './api/client'
import Research from './pages/Research'
import { useAuth } from './context/AuthContext'
import Login from './pages/Login'
import './App.css'

function ProtectedRoute({ children }) {
  const { user, loading } = useAuth()

  if (loading) {
    return <div className="app-loading">Loading your workspace...</div>
  }

  return user ? children : <Navigate to="/login" replace />
}

function formatFileSize(bytes) {
  if (typeof bytes !== 'number' || bytes < 0) return 'Size unavailable'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function formatDate(value) {
  if (!value) return 'Date unavailable'

  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return 'Date unavailable'

  return date.toLocaleString(undefined, {
    dateStyle: 'medium',
    timeStyle: 'short',
  })
}

function getFileStyle(fileType, filename) {
  const extension = (
    fileType || filename?.split('.').pop() || ''
  ).toLowerCase()

  if (extension.includes('pdf')) return { label: 'P', color: 'purple' }
  if (extension.includes('doc')) return { label: 'W', color: 'blue' }
  return { label: 'T', color: 'orange' }
}

function getStatus(status) {
  const normalized = (status || 'unknown').toLowerCase()

  if (normalized === 'indexed' || normalized === 'processed') {
    return { label: 'Processed', className: 'processed' }
  }

  if (normalized === 'failed') {
    return { label: 'Failed', className: 'failed' }
  }

  if (
    normalized === 'uploaded' ||
    normalized === 'processing' ||
    normalized === 'pending'
  ) {
    return {
      label: normalized === 'uploaded' ? 'Queued' : 'Processing',
      className: 'processing',
    }
  }

  return { label: status || 'Unknown', className: 'unknown' }
}

function Dashboard() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()

  const fileInputRef = useRef(null)
  const profileMenuRef = useRef(null)

  const [documents, setDocuments] = useState([])
  const [totalDocuments, setTotalDocuments] = useState(0)
  const [loadingDocuments, setLoadingDocuments] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [profileMenuOpen, setProfileMenuOpen] = useState(false)

  // Automatically dismiss dashboard notifications after five seconds.
  useEffect(() => {
    if (!error && !notice) return undefined

    const timeoutId = window.setTimeout(() => {
      setError('')
      setNotice('')
    }, 5000)

    return () => window.clearTimeout(timeoutId)
  }, [error, notice])

  const loadDocuments = useCallback(async () => {
    try {
      const response = await api.get('/documents')
      const data = response.data

      setDocuments(Array.isArray(data.documents) ? data.documents : [])
      setTotalDocuments(
        typeof data.total_documents === 'number'
          ? data.total_documents
          : 0,
      )
      setError('')
    } catch (requestError) {
      setError(getErrorMessage(requestError))
    } finally {
      setLoadingDocuments(false)
    }
  }, [])

  useEffect(() => {
    const timeoutId = window.setTimeout(() => {
      loadDocuments()
    }, 0)

    return () => window.clearTimeout(timeoutId)
  }, [loadDocuments])

  useEffect(() => {
    const hasPendingDocuments = documents.some((document) => {
      const status = (document.status || '').toLowerCase()
      return ['uploaded', 'processing', 'pending'].includes(status)
    })

    if (!hasPendingDocuments) return undefined

    const interval = window.setInterval(() => {
      loadDocuments()
    }, 5000)

    return () => window.clearInterval(interval)
  }, [documents, loadDocuments])

  // Close the profile menu when clicking outside or pressing Escape.
  useEffect(() => {
    if (!profileMenuOpen) return undefined

    function handleOutsideClick(event) {
      if (
        profileMenuRef.current &&
        !profileMenuRef.current.contains(event.target)
      ) {
        setProfileMenuOpen(false)
      }
    }

    function handleEscape(event) {
      if (event.key === 'Escape') {
        setProfileMenuOpen(false)
      }
    }

    document.addEventListener('mousedown', handleOutsideClick)
    document.addEventListener('keydown', handleEscape)

    return () => {
      document.removeEventListener('mousedown', handleOutsideClick)
      document.removeEventListener('keydown', handleEscape)
    }
  }, [profileMenuOpen])

  async function handleUpload(event) {
    const file = event.target.files?.[0]
    event.target.value = ''

    if (!file) return

    const allowedExtensions = ['.pdf', '.docx', '.txt']
    const extension = `.${file.name.split('.').pop().toLowerCase()}`

    if (!allowedExtensions.includes(extension)) {
      setError('Only PDF, DOCX and TXT files are supported.')
      return
    }

    if (file.size > 10 * 1024 * 1024) {
      setError('The maximum file size is 10 MB.')
      return
    }

    if (file.size === 0) {
      setError(
        'This file is empty. Choose a file that contains content and try again.',
      )
      return
    }

    const formData = new FormData()
    formData.append('file', file)

    setUploading(true)
    setError('')
    setNotice('')

    try {
      await api.post('/documents/upload', formData)
      setNotice(`"${file.name}" uploaded. Indexing has been queued.`)
      await loadDocuments()
    } catch (requestError) {
      setError(getErrorMessage(requestError))
    } finally {
      setUploading(false)
    }
  }

  function openFilePicker() {
    fileInputRef.current?.click()
  }

  function handleLogout() {
    setProfileMenuOpen(false)
    logout()
    navigate('/login', { replace: true })
  }

  const processedDocuments = documents.filter(
    (document) =>
      ['indexed', 'processed'].includes(
        (document.status || '').toLowerCase(),
      ),
  ).length

  const displayName = user?.email?.split('@')[0] || 'User'
  const initials = displayName.slice(0, 2).toUpperCase()

  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">D</div>
          <span>
            DocuMind<span className="brand-ai"> AI</span>
          </span>
        </div>

        <div className="nav-section">
          <p className="nav-label">WORKSPACE</p>

          <a className="nav-item active" href="#overview">
            <span>▦</span> Overview
          </a>

          <a className="nav-item" href="#documents">
            <span>▤</span> My Documents
          </a>

          <a className="nav-item" href="#research">
            <span>✦</span> AI Research
          </a>
        </div>

        <div className="sidebar-bottom">
          <div className="storage-card">
            <div className="storage-heading">
              <span>Documents</span>
              <span>{totalDocuments}</span>
            </div>

            <div className="storage-track">
              <div
                className="storage-progress"
                style={{ width: `${totalDocuments ? 100 : 0}%` }}
              />
            </div>

            <p>Your uploaded document count</p>
          </div>

          <div className="profile">
            <div className="avatar">{initials}</div>

            <div className="profile-details">
              <strong title={user?.email}>
                {user?.email || 'Signed in user'}
              </strong>
              <span>{user?.role || 'User'} workspace</span>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace <span>/</span> Overview
          </div>

          <div className="topbar-right">
            <span className="system-status">
              <i /> API connected
            </span>

            <div className="profile-dropdown-wrapper" ref={profileMenuRef}>
              <button
                type="button"
                className="topbar-profile-button"
                onClick={() => setProfileMenuOpen((open) => !open)}
                aria-label="Open profile menu"
                aria-expanded={profileMenuOpen}
                aria-haspopup="true"
              >
                <span className="avatar small-avatar">{initials}</span>
                <span className="profile-chevron">
                  {profileMenuOpen ? '⌃' : '⌄'}
                </span>
              </button>

              {profileMenuOpen && (
                <div className="profile-dropdown">
                  <div className="profile-dropdown-info">
                    <div className="profile-dropdown-avatar">
                      {initials}
                    </div>

                    <div className="profile-dropdown-identity">
                      <strong title={user?.email}>
                        {user?.email || 'Signed in user'}
                      </strong>
                      <span>{user?.role || 'User'} workspace</span>
                    </div>
                  </div>

                  <div className="profile-dropdown-divider" />

                  <button
                    type="button"
                    className="profile-logout-button"
                    onClick={handleLogout}
                  >
                    <span className="logout-icon">↪</span>
                    Sign out
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        <div className="page-content" id="overview">
          <section className="welcome-section">
            <div>
              <p className="eyebrow">YOUR KNOWLEDGE WORKSPACE</p>
              <h1>
                Welcome back <span>✦</span>
              </h1>
              <p className="welcome-description">
                Your documents, organised and ready to answer your questions.
              </p>
            </div>

            <button
              className="primary-button"
              onClick={openFilePicker}
              disabled={uploading}
            >
              <span>＋</span>
              {uploading ? 'Uploading...' : 'Upload document'}
            </button>

            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,.txt"
              hidden
              onChange={handleUpload}
            />
          </section>

          {(error || notice) && (
            <div
              className={`dashboard-toast ${
                error
                  ? 'dashboard-toast-error'
                  : 'dashboard-toast-success'
              }`}
              role={error ? 'alert' : 'status'}
              aria-live={error ? 'assertive' : 'polite'}
            >
              <span className="dashboard-toast-icon" aria-hidden="true">
                {error ? '!' : '✓'}
              </span>

              <div className="dashboard-toast-content">
                <strong>
                  {error
                    ? error.toLowerCase().includes('empty')
                      ? 'This file is empty'
                      : 'Something needs attention'
                    : 'Upload successful'}
                </strong>
                <p>{error || notice}</p>
              </div>

              <button
                type="button"
                className="dashboard-toast-close"
                onClick={() => {
                  setError('')
                  setNotice('')
                }}
                aria-label="Dismiss notification"
              >
                ×
              </button>
            </div>
          )}

          <section className="stats-grid">
            <div className="stat-card">
              <div className="stat-top">
                <span>Total documents</span>
                <span className="stat-icon purple-icon">▤</span>
              </div>
              <h2>{loadingDocuments ? '—' : totalDocuments}</h2>
              <p>Across your workspace</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>Processed documents</span>
                <span className="stat-icon green-icon">✓</span>
              </div>
              <h2>{loadingDocuments ? '—' : processedDocuments}</h2>
              <p>Ready for AI research</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>Questions asked</span>
                <span className="stat-icon blue-icon">✧</span>
              </div>
              <h2>—</h2>
              <p>Question history not yet tracked</p>
            </div>
          </section>

          <section className="workspace-grid">
            <div className="main-column" id="documents">
              <div className="section-heading">
                <div>
                  <h2>Recent documents</h2>
                  <p>Your uploaded files</p>
                </div>

                <button
                  className="text-button"
                  onClick={loadDocuments}
                  disabled={loadingDocuments}
                >
                  Refresh ↻
                </button>
              </div>

              <div className="documents-card">
                {loadingDocuments && (
                  <p className="empty-state">Loading your documents...</p>
                )}

                {!loadingDocuments && documents.length === 0 && (
                  <div className="empty-state">
                    <strong>No documents yet</strong>
                    <p>
                      Upload your first PDF, DOCX or TXT file to get started.
                    </p>
                    <button className="text-button" onClick={openFilePicker}>
                      Upload your first document →
                    </button>
                  </div>
                )}

                {!loadingDocuments &&
                  documents.map((document) => {
                    const fileStyle = getFileStyle(
                      document.file_type,
                      document.filename,
                    )
                    const status = getStatus(document.status)

                    return (
                      <div
                        className="document-row"
                        key={document.document_id}
                      >
                        <div className={`file-icon ${fileStyle.color}`}>
                          {fileStyle.label}
                        </div>

                        <div className="document-info">
                          <strong title={document.filename}>
                            {document.filename}
                          </strong>
                          <span>
                            {formatFileSize(document.file_size)}
                            {' · '}
                            {formatDate(document.created_at)}
                          </span>
                        </div>

                        <span className={`status ${status.className}`}>
                          <i /> {status.label}
                        </span>
                      </div>
                    )
                  })}
              </div>

              <div className="upload-banner">
                <div className="upload-symbol">↥</div>
                <div>
                  <h3>Bring your knowledge together</h3>
                  <p>
                    Upload PDF, DOCX or TXT files to start researching with AI.
                  </p>
                </div>
                <button
                  className="secondary-button"
                  onClick={openFilePicker}
                  disabled={uploading}
                >
                  Upload files
                </button>
              </div>
            </div>

            <aside className="right-column" id="research">
              <div className="section-heading">
                <div>
                  <h2>AI research</h2>
                  <p>Explore your documents</p>
                </div>
              </div>

              <div className="research-card">
                <div className="research-icon">✦</div>
                <h3>Ask your documents</h3>
                <p>
                  Get answers from your files with relevant source references.
                </p>
                <button
                  className="research-button"
                  onClick={() => navigate('/research')}
                >
                  Start researching →
                </button>
                <div className="research-divider" />
                <div className="research-example">
                  <span>TRY ASKING</span>
                  <p>"Summarise the key findings in my report."</p>
                </div>
              </div>

              <div className="activity-card">
                <h3>Workspace overview</h3>
                <div className="activity-item">
                  <span className="activity-dot purple-dot" />
                  <div>
                    <strong>{processedDocuments} documents processed</strong>
                    <p>Available for document research</p>
                  </div>
                </div>
                <div className="activity-item">
                  <span className="activity-dot blue-dot" />
                  <div>
                    <strong>
                      {totalDocuments - processedDocuments} awaiting or failed
                    </strong>
                    <p>Includes documents still processing</p>
                  </div>
                </div>
              </div>
            </aside>
          </section>

          <footer className="footer">
            <span>DocuMind AI</span>
            <span>Intelligent document research, made simple.</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

function App() {
  const { loading } = useAuth()

  if (loading) {
    return <div className="app-loading">Loading DocuMind AI...</div>
  }

  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route
        path="/"
        element={
          <ProtectedRoute>
            <Dashboard />
          </ProtectedRoute>
        }
      />
      <Route
        path="/research"
        element={
          <ProtectedRoute>
            <Research />
          </ProtectedRoute>
        }
      />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}

export default App
