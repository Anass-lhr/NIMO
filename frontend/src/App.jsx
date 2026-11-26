import React, { useEffect, useState } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';

function isStandaloneMathExpression(text) {
  const trimmed = text.trim();
  if (!trimmed) return false;
  if (
    trimmed.includes('\\begin{bmatrix}') ||
    trimmed.includes('\\frac') ||
    trimmed.includes('\\sqrt') ||
    trimmed.includes('\\sum') ||
    trimmed.includes('\\int')
  ) {
    return true;
  }
  // Never run KaTeX on multi-word prose sentences (KaTeX math mode strips spaces!)
  const longWords = trimmed.match(/[A-Za-zÀ-ÖØ-öø-ÿ]{4,}/g) || [];
  return longWords.length <= 2;
}

/**
 * Component to render mathematical formulas cleanly using KaTeX
 * ONLY for genuine standalone math expressions, with automatic fallback to plain text.
 */
function MathLine({ text, kind }) {
  const isFormula = kind === 'formula';
  const hasExplicitLatex =
    text.includes('\\begin{') ||
    text.includes('\\frac') ||
    text.includes('\\sqrt') ||
    text.includes('$$');

  if ((isFormula || hasExplicitLatex) && isStandaloneMathExpression(text)) {
    try {
      let mathContent = text.trim();
      if (mathContent.startsWith('$$') && mathContent.endsWith('$$')) {
        mathContent = mathContent.slice(2, -2).trim();
      } else if (mathContent.startsWith('$') && mathContent.endsWith('$')) {
        mathContent = mathContent.slice(1, -1).trim();
      }

      const html = katex.renderToString(mathContent, {
        throwOnError: false,
        displayMode: mathContent.includes('\\begin{bmatrix}'),
      });

      return (
        <span
          className="math-rendered"
          dangerouslySetInnerHTML={{ __html: html }}
        />
      );
    } catch {
      return <span className="line-text">{text}</span>;
    }
  }

  return <span className="line-text">{text}</span>;
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [cameraStatus, setCameraStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Board OCR state
  const [isReading, setIsReading] = useState(false);
  const [boardLines, setBoardLines] = useState([]);
  const [rawText, setRawText] = useState('');
  const [viewMode, setViewMode] = useState('document'); // 'document' | 'blocks'
  const [copied, setCopied] = useState(false);
  const [lastOcrMeta, setLastOcrMeta] = useState(null);
  const [ocrError, setOcrError] = useState(null);

  // Poll backend health & camera status
  useEffect(() => {
    const fetchStatus = () => {
      fetch('/api/health')
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data) {
            setHealth(data);
            setLoading(false);
          }
        })
        .catch((err) => {
          setError(err.message);
          setLoading(false);
        });

      fetch('/api/video/status')
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data) setCameraStatus(data);
        })
        .catch(() => {});
    };

    fetchStatus();
    const interval = setInterval(fetchStatus, 3000);
    return () => clearInterval(interval);
  }, []);

  // Handle manual OCR trigger
  const handleReadBoardNow = async () => {
    setIsReading(true);
    setOcrError(null);
    try {
      const res = await fetch('/api/sessions/current/ocr-now', {
        method: 'POST',
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Erreur serveur (${res.status})`);
      }
      const data = await res.json();
      const lines = data.lines || [];
      setBoardLines(lines);
      setRawText(data.raw_text || lines.map((l) => l.text).join('\n'));
      setCopied(false);
      setLastOcrMeta({
        engine: data.engine,
        duration_s: data.duration_s,
        captured_at: data.captured_at,
      });
    } catch (err) {
      setOcrError(err.message);
    } finally {
      setIsReading(false);
    }
  };

  const handleCopyFullText = async () => {
    const textToCopy = rawText || boardLines.map((l) => l.text).join('\n');
    if (!textToCopy) return;
    try {
      await navigator.clipboard.writeText(textToCopy);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Fallback for non-HTTPS clipboard contexts
      const ta = document.createElement('textarea');
      ta.value = textToCopy;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const isCameraOnline = cameraStatus?.state === 'CONNECTED';
  const instructionLines = boardLines.filter(
    (l) => l.text.toUpperCase().includes('NIMO')
  );
  const hasContent = boardLines.length > 0 || rawText.trim().length > 0;

  return (
    <div className="app-container">
      {/* Top Header */}
      <header className="header">
        <div className="brand">
          <div className="logo-badge">NIMO</div>
          <div>
            <h1>Assistant Pédagogique Intelligent</h1>
          </div>
        </div>
        <div className="status-pill">
          <span className={`indicator ${health?.status === 'healthy' ? 'online' : 'offline'}`} />
          <span>{health?.status === 'healthy' ? 'Système Connecté' : 'Hors Ligne'}</span>
        </div>
      </header>

      {/* System Status Bar */}
      <section className="status-bar">
        <div className="status-item">
          <span className="status-label">Caméra</span>
          <span className={`status-value ${isCameraOnline ? 'badge-online' : 'badge-offline'}`}>
            {cameraStatus ? `${cameraStatus.state} (${cameraStatus.fps} FPS)` : 'Connexion...'}
          </span>
        </div>
        <div className="status-item">
          <span className="status-label">Résolution</span>
          <span className="status-value">
            {cameraStatus?.width ? `${cameraStatus.width} × ${cameraStatus.height}` : 'Attente flux'}
          </span>
        </div>
        <div className="status-item">
          <span className="status-label">Session</span>
          <span className="status-value">Active</span>
        </div>
      </section>

      {error && (
        <div className="error-box">
          <p>Connexion backend indisponible: <strong>{error}</strong></p>
          <small>Vérifiez que le backend FastAPI est démarré sur http://localhost:8000.</small>
        </div>
      )}

      {/* Main Workspace Grid */}
      <main className="dashboard-grid">
        {/* Left Column: Live Camera Feed */}
        <div className="panel camera-panel">
          <div className="panel-header">
            <h2>Flux Vidéo en Direct</h2>
            <span className={`badge ${isCameraOnline ? 'badge-success' : ''}`}>
              {isCameraOnline ? 'Direct 1080p' : 'Hors ligne'}
            </span>
          </div>

          <div className="video-viewport">
            {isCameraOnline ? (
              <img
                src="/api/video/stream"
                alt="Flux Tableau Enseignant"
                className="video-stream"
                onError={(e) => {
                  e.target.style.display = 'none';
                }}
              />
            ) : (
              <div className="viewport-placeholder">
                <div className="camera-icon">📷</div>
                <p>En attente du flux vidéo...</p>
                <span className="placeholder-sub">
                  Vérifiez que l'application IP Webcam est démarrée sur votre téléphone
                </span>
              </div>
            )}
          </div>

          <div className="panel-actions">
            <button
              className="btn btn-primary"
              onClick={handleReadBoardNow}
              disabled={!isCameraOnline || isReading}
            >
              {isReading ? '⏳ Analyse OCR en cours...' : '🔍 Lire le tableau maintenant'}
            </button>
            <button className="btn btn-secondary" disabled>
              ⚙️ Calibrer ROI
            </button>
          </div>

          {ocrError && (
            <div className="error-box" style={{ marginTop: '1rem' }}>
              <p>Erreur OCR: <strong>{ocrError}</strong></p>
            </div>
          )}

          {lastOcrMeta && (
            <div className="meta-info">
              <span>Dernière analyse: <strong>{lastOcrMeta.duration_s}s</strong></span>
            </div>
          )}
        </div>

        {/* Right Column: Board Memory Feed & Instructions */}
        <div className="content-stack">
          {/* Board Memory Content Feed */}
          <div className="panel">
            <div className="panel-header">
              <h2>Contenu Extrait (Page / Tableau)</h2>
              <div className="panel-header-actions">
                {hasContent && (
                  <>
                    <div className="view-toggle" role="tablist">
                      <button
                        type="button"
                        className={`toggle-btn ${viewMode === 'document' ? 'active' : ''}`}
                        onClick={() => setViewMode('document')}
                      >
                        Document complet
                      </button>
                      <button
                        type="button"
                        className={`toggle-btn ${viewMode === 'blocks' ? 'active' : ''}`}
                        onClick={() => setViewMode('blocks')}
                      >
                        Blocs détectés ({boardLines.length})
                      </button>
                    </div>
                    <button
                      type="button"
                      className={`copy-btn ${copied ? 'copied' : ''}`}
                      onClick={handleCopyFullText}
                      title="Copier tout le texte extrait"
                    >
                      {copied ? '✓ Copié !' : '📋 Copier'}
                    </button>
                  </>
                )}
              </div>
            </div>

            {!hasContent ? (
              <div className="empty-state">
                <p>Aucun contenu transcrit pour le moment.</p>
                <span>
                  Pointez la caméra vers le tableau ou votre page et cliquez sur <strong>"Lire le tableau maintenant"</strong>.
                </span>
              </div>
            ) : viewMode === 'document' ? (
              <div className="document-view">
                {(rawText ? rawText.split('\n') : boardLines.map((l) => l.text)).map((lineStr, idx) => {
                  if (!lineStr.trim()) {
                    return <div key={idx} className="doc-spacer" />;
                  }
                  const matched = boardLines.find((b) => b.text === lineStr);
                  const kind = matched ? matched.kind : 'text';
                  return (
                    <div key={idx} className={`doc-line doc-${kind}`}>
                      <MathLine text={lineStr} kind={kind} />
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="lines-list">
                {boardLines.map((line, idx) => (
                  <div key={idx} className={`line-item line-${line.kind}`}>
                    <span className="line-num">{idx + 1}</span>
                    <div className="line-content">
                      <MathLine text={line.text} kind={line.kind} />
                    </div>
                    <span className={`line-badge badge-${line.kind}`}>
                      {line.kind}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Assistant & Instructions */}
          <div className="panel">
            <div className="panel-header">
              <h2>Instructions Détectées & Réponses</h2>
              <span className="badge">Commandes NIMO</span>
            </div>

            {instructionLines.length === 0 ? (
              <div className="empty-state">
                <p>En attente d'instructions enseignant...</p>
                <span>
                  Écrivez par exemple <code>NIMO: résume</code> ou <code>NIMO: pdf</code> sur le tableau.
                </span>
              </div>
            ) : (
              <div className="instructions-list">
                {instructionLines.map((inst, i) => (
                  <div key={i} className="instruction-card">
                    <div className="instruction-header">
                      <span className="instruction-tag">COMMANDE REÇUE</span>
                      <span className="instruction-time">À l'instant</span>
                    </div>
                    <div className="instruction-body">
                      <code>{inst.text}</code>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
