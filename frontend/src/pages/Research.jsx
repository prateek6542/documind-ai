
import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import api, { getErrorMessage } from '../api/client'
import './Research.css'

function formatPage(pageNumber) {
  return pageNumber ? `Page ${pageNumber}` : 'Page not specified'
}

function renderFormattedAnswer(answer, sources, conversationIndex) {
  const pattern =
    /(\*\*.+?\*\*|__.+?__|\*[^*\n]+?\*|_[^_\n]+?_|`[^`\n]+?`|\[Source\s+\d+\])/g

  const parts = answer.split(pattern)

  return parts.map((part, index) => {
    const sourceMatch = part.match(/^\[Source\s+(\d+)\]$/)

    if (sourceMatch) {
      const sourceIndex = Number(sourceMatch[1]) - 1
      const source = sources[sourceIndex]

      if (!source) return part

      return (
        <a
          key={`${conversationIndex}-${index}`}
          className="research-citation"
          href={`#research-source-${conversationIndex}-${sourceIndex}`}
          title={`View ${source.source || `Source ${sourceIndex + 1}`}`}
        >
          {part}
        </a>
      )
    }

    if (
      (part.startsWith('**') && part.endsWith('**')) ||
      (part.startsWith('__') && part.endsWith('__'))
    ) {
      return (
        <strong key={`${conversationIndex}-${index}`}>
          {part.slice(2, -2)}
        </strong>
      )
    }

    if (
      (part.startsWith('*') && part.endsWith('*')) ||
      (part.startsWith('_') && part.endsWith('_'))
    ) {
      return (
        <em key={`${conversationIndex}-${index}`}>
          {part.slice(1, -1)}
        </em>
      )
    }

    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code key={`${conversationIndex}-${index}`}>
          {part.slice(1, -1)}
        </code>
      )
    }

    return part.split('\n').map((line, lineIndex) => (
      <span key={`${conversationIndex}-${index}-${lineIndex}`}>
        {lineIndex > 0 && <br />}
        {line}
      </span>
    ))
  })
}

function Research() {
  const [documents, setDocuments] = useState([])
  const [selectedDocumentId, setSelectedDocumentId] = useState('')
  const [question, setQuestion] = useState('')
  const [conversation, setConversation] = useState([])
  const [loadingDocuments, setLoadingDocuments] = useState(true)
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')

  const loadDocuments = useCallback(async () => {
    try {
      const response = await api.get('/documents')

      const availableDocuments = Array.isArray(response.data.documents)
        ? response.data.documents.filter(
            (document) => document.status === 'indexed',
          )
        : []

      setDocuments(availableDocuments)

      setSelectedDocumentId((currentId) => {
        if (
          currentId &&
          availableDocuments.some(
            (document) => document.document_id === currentId,
          )
        ) {
          return currentId
        }

        return availableDocuments[0]?.document_id || ''
      })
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

  function handleDocumentChange(event) {
    setSelectedDocumentId(event.target.value)
    setConversation([])
    setError('')
  }

  async function handleSubmit(event) {
    event.preventDefault()

    const trimmedQuestion = question.trim()

    if (!trimmedQuestion || !selectedDocumentId || sending) {
      return
    }

    const currentQuestion = trimmedQuestion

    setQuestion('')
    setError('')
    setSending(true)

    try {
      const response = await api.post(
        `/documents/${selectedDocumentId}/ask`,
        {
          question: currentQuestion,
          top_k: 3,
        },
      )

      setConversation((previous) => [
        ...previous,
        {
          question: currentQuestion,
          result: response.data,
        },
      ])
    } catch (requestError) {
      setQuestion(currentQuestion)
      setError(getErrorMessage(requestError))
    } finally {
      setSending(false)
    }
  }

  const selectedDocument = documents.find(
    (document) => document.document_id === selectedDocumentId,
  )

  return (
    <div className="research-page">
      <header className="research-topbar">
        <Link to="/" className="research-brand">
          <span className="research-brand-icon">D</span>
          <span>DocuMind <strong>AI</strong></span>
        </Link>

        <Link to="/" className="research-back-link">
          ← Back to dashboard
        </Link>
      </header>

      <main className="research-container">
        <section className="research-heading">
          <span className="research-eyebrow">
            INTELLIGENT DOCUMENT RESEARCH
          </span>
          <h1>Ask your documents <span>✦</span></h1>
          <p>
            Ask questions and get answers grounded in your uploaded documents.
          </p>
        </section>

        <section className="research-document-panel">
          <div>
            <label htmlFor="research-document">SELECT DOCUMENT</label>
            <select
              id="research-document"
              value={selectedDocumentId}
              onChange={handleDocumentChange}
              disabled={
                loadingDocuments || documents.length === 0 || sending
              }
            >
              {loadingDocuments && (
                <option value="">Loading documents...</option>
              )}

              {!loadingDocuments && documents.length === 0 && (
                <option value="">No processed documents available</option>
              )}

              {documents.map((document) => (
                <option
                  key={document.document_id}
                  value={document.document_id}
                >
                  {document.filename}
                </option>
              ))}
            </select>
          </div>

          {selectedDocument && (
            <div className="research-document-status">
              <span className="research-status-dot" />
              Processed and ready
            </div>
          )}
        </section>

        {error && (
          <div className="research-error" role="alert">
            {error}
          </div>
        )}

        {!loadingDocuments && documents.length === 0 && (
          <section className="research-empty">
            <div className="research-empty-icon">▤</div>
            <h2>No processed documents yet</h2>
            <p>
              Upload a document and wait for indexing to finish before
              asking questions.
            </p>
            <Link to="/" className="research-primary-link">
              Go to dashboard →
            </Link>
          </section>
        )}

        {documents.length > 0 && (
          <>
            <section className="research-chat">
              {conversation.length === 0 && (
                <div className="research-welcome">
                  <div className="research-welcome-icon">✦</div>
                  <h2>What would you like to know?</h2>
                  <p>
                    Ask a specific question about the selected document.
                    DocuMind AI will retrieve relevant passages and generate
                    a grounded answer.
                  </p>

                  <div className="research-suggestion">
                    <span>EXAMPLE QUESTION</span>
                    <p>
                      What are the key findings and important figures
                      mentioned in this document?
                    </p>
                  </div>
                </div>
              )}

              {conversation.map((item, index) => (
                <article className="research-conversation" key={index}>
                  <div className="research-question">
                    <span className="research-message-avatar">You</span>
                    <div>
                      <span className="research-message-label">
                        YOUR QUESTION
                      </span>
                      <p>{item.question}</p>
                    </div>
                  </div>

                  <div className="research-answer">
                    <div className="research-answer-heading">
                      <span className="research-ai-avatar">D</span>
                      <strong>DocuMind AI</strong>
                      <span className={`answer-status ${item.result.status}`}>
                        {item.result.status.replaceAll('_', ' ')}
                      </span>
                    </div>

                    <div className="research-answer-text">
                      {renderFormattedAnswer(
                        item.result.answer,
                        item.result.sources || [],
                        index,
                      )}
                    </div>

                    {item.result.sources?.length > 0 && (
                      <div className="research-sources">
                        <h3>Source references</h3>

                        {item.result.sources.map((source, sourceIndex) => (
                          <div
                            className="research-source"
                            id={`research-source-${index}-${sourceIndex}`}
                            key={source.chunk_id || sourceIndex}
                          >
                            <div className="research-source-heading">
                              <strong>
                                {source.source || `Source ${sourceIndex + 1}`}
                              </strong>
                              <span>
                                {formatPage(source.page_number)}
                              </span>
                            </div>

                            <p className="research-source-filename">
                              {selectedDocument?.filename ||
                                source.filename ||
                                'Unknown document'}
                            </p>

                            <p className="research-source-text">
                              {source.text}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </article>
              ))}

              {sending && (
                <div className="research-thinking" role="status">
                  <span className="research-spinner" />
                  DocuMind AI is searching your document and preparing an answer...
                </div>
              )}
            </section>

            <form className="research-question-form" onSubmit={handleSubmit}>
              <label htmlFor="research-question">
                YOUR QUESTION
              </label>

              <textarea
                id="research-question"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="Ask anything about your selected document..."
                rows={3}
                maxLength={2000}
                disabled={sending}
              />

              <div className="research-form-footer">
                <span>
                  Answers are generated using the selected document only.
                </span>

                <button
                  type="submit"
                  disabled={
                    !question.trim() || !selectedDocumentId || sending
                  }
                >
                  {sending ? 'Generating...' : 'Ask DocuMind AI →'}
                </button>
              </div>
            </form>
          </>
        )}

        <footer className="research-footer">
          DocuMind AI · Intelligent document research
        </footer>
      </main>
    </div>
  )
}

export default Research
