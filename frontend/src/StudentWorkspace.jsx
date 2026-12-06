import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowUp,
  Download,
  FileText,
  LogOut,
  PanelLeftClose,
  PanelLeftOpen,
} from 'lucide-react';
import MarkdownMessage from './MarkdownMessage';

export default function StudentWorkspace({ currentUser, onLogout }) {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [seances, setSeances] = useState([]);
  const [activeSeance, setActiveSeance] = useState(null);
  const [messages, setMessages] = useState([]);
  const [promptInput, setPromptInput] = useState('');
  const [sending, setSending] = useState(false);
  const [wsError, setWsError] = useState(null);

  const messagesEndRef = useRef(null);
  const activeSeanceIdRef = useRef(null);

  const myFullName = `${currentUser.first_name} ${currentUser.last_name}`;

  useEffect(() => {
    activeSeanceIdRef.current = activeSeance?.id ?? null;
  }, [activeSeance]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const loadSeances = async () => {
    try {
      const res = await fetch('/api/seances', { credentials: 'same-origin' });
      if (res.ok) {
        const list = await res.json();
        setSeances(Array.isArray(list) ? list : []);
      }
    } catch {
      // Ignore transient load error
    }
  };

  useEffect(() => {
    loadSeances();
    const timer = setInterval(loadSeances, 10000);
    return () => clearInterval(timer);
  }, []);

  // Subscribe to class-scoped real-time discussion & board updates
  useEffect(() => {
    const es = new EventSource('/api/sessions/current/events');

    es.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (
          msg.type === 'seance_message' &&
          msg.seance_id === activeSeanceIdRef.current &&
          msg.message
        ) {
          setMessages((prev) =>
            prev.some((m) => m.id === msg.message.id) ? prev : [...prev, msg.message]
          );
        } else if (
          msg.type === 'agent_message' &&
          msg.seance_id === activeSeanceIdRef.current
        ) {
          setMessages((prev) => {
            const next = [...prev];
            for (const part of [msg.command, msg.assistant]) {
              if (part && !next.some((m) => m.id === part.id)) {
                next.push(part);
              }
            }
            return next;
          });
        }
      } catch {
        // Ignore malformed SSE payload
      }
    };

    return () => es.close();
  }, []);

  const selectSeance = async (seanceId) => {
    setWsError(null);
    try {
      const res = await fetch(`/api/seances/${seanceId}`, { credentials: 'same-origin' });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Impossible de charger la séance');
      setActiveSeance(data.seance);
      setMessages(data.messages || []);
    } catch (err) {
      setWsError(err.message);
    }
  };

  const handleSendDiscussion = async (e) => {
    e.preventDefault();
    if (!activeSeance || !promptInput.trim()) return;
    const text = promptInput.trim();
    setPromptInput('');
    setSending(true);
    setWsError(null);

    try {
      const res = await fetch(`/api/seances/${activeSeance.id}/discuss`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ message: text }),
      });
      const created = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(created.detail || "Impossible d'envoyer le message");
      setMessages((prev) =>
        prev.some((m) => m.id === created.id) ? prev : [...prev, created]
      );
    } catch (err) {
      setWsError(err.message);
    } finally {
      setSending(false);
    }
  };

  const canDownloadPdf =
    activeSeance && activeSeance.has_pdf && activeSeance.published_to_students;

  return (
    <div className="chat-shell">
      {/* Left Sidebar matching TeacherWorkspace */}
      <aside className={`chat-sidebar ${sidebarOpen ? '' : 'collapsed'}`}>
        <div className="sidebar-top">
          <div className="sidebar-brand">
            <svg className="sidebar-brand-icon" viewBox="0 0 32 32" fill="none">
              <rect x="3" y="5" width="26" height="18" rx="4" stroke="#5b84f8" strokeWidth="2.4" />
              <path d="M9 12.5H17M9 16.5H23" stroke="#5b84f8" strokeWidth="2.2" strokeLinecap="round" />
              <path d="M12 26.5H20" stroke="#5b84f8" strokeWidth="2.4" strokeLinecap="round" />
            </svg>
            <span className="sidebar-wordmark">nimo</span>
          </div>
          <button
            type="button"
            className="icon-ghost-btn"
            onClick={() => setSidebarOpen(false)}
            title="Réduire la barre latérale"
          >
            <PanelLeftClose size={18} />
          </button>
        </div>

        <div className="sidebar-list">
          <div className="sidebar-section-label">Mes séances ({seances.length})</div>
          {seances.length === 0 ? (
            <p className="sidebar-empty">Aucune séance disponible pour vos classes.</p>
          ) : (
            seances.map((s) => (
              <div
                key={s.id}
                className={`sidebar-seance-row ${activeSeance?.id === s.id ? 'active' : ''}`}
              >
                <button
                  type="button"
                  className="sidebar-seance-item"
                  onClick={() => selectSeance(s.id)}
                >
                  <span className="seance-item-title">{s.title}</span>
                  <span className="seance-item-sub">
                    {s.class_label}
                    {s.has_pdf && s.published_to_students ? ' · PDF' : ''}
                  </span>
                </button>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-footer">
          <div className="sidebar-user-row">
            <div className="user-avatar">
              {currentUser.first_name?.[0]?.toUpperCase() || 'E'}
            </div>
            <div className="sidebar-user-meta">
              <span className="sidebar-user-name">{myFullName}</span>
              <span className="sidebar-user-email">
                {currentUser.matricule || currentUser.email}
              </span>
            </div>
          </div>
          <div className="sidebar-footer-actions">
            <button type="button" className="sidebar-mini-btn" onClick={onLogout}>
              <LogOut size={14} /> Quitter
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="chat-main">
        {!sidebarOpen && (
          <button
            type="button"
            className="sidebar-reopen-btn"
            onClick={() => setSidebarOpen(true)}
            title="Ouvrir la barre latérale"
          >
            <PanelLeftOpen size={18} />
          </button>
        )}

        {!activeSeance ? (
          <div className="chat-landing">
            <div className="landing-hero">
              <svg className="landing-logo-icon" viewBox="0 0 32 32" fill="none">
                <rect x="3" y="5" width="26" height="18" rx="4" stroke="#5b84f8" strokeWidth="2.4" />
                <path d="M9 12.5H17M9 16.5H23" stroke="#5b84f8" strokeWidth="2.2" strokeLinecap="round" />
                <path d="M12 26.5H20" stroke="#5b84f8" strokeWidth="2.4" strokeLinecap="round" />
              </svg>
              <h1>Bonjour, {currentUser.first_name}.</h1>
            </div>
            <p className="auth-notice" style={{ maxWidth: '460px' }}>
              {seances.length === 0
                ? "Vous n'êtes inscrit dans aucune séance pour le moment."
                : 'Sélectionnez une séance dans la barre latérale pour télécharger la fiche de cours et discuter avec votre enseignant.'}
            </p>
          </div>
        ) : (
          <div className="chat-active-wrap">
            <header className="chat-topbar">
              <div className="chat-topbar-info">
                <h2>{activeSeance.title}</h2>
                <span className="matte-pill pill-student">{activeSeance.class_label}</span>
              </div>

              <div className="chat-topbar-actions">
                {canDownloadPdf ? (
                  <a
                    href={`/api/seances/${activeSeance.id}/pdf`}
                    target="_blank"
                    rel="noreferrer"
                    className="pill-action-btn published"
                  >
                    <Download size={15} />
                    <span>Télécharger PDF</span>
                  </a>
                ) : (
                  <span className="matte-pill">
                    <FileText size={13} style={{ verticalAlign: 'middle', marginRight: '0.3rem' }} />
                    Fiche non encore publiée
                  </span>
                )}
              </div>
            </header>

            {wsError && (
              <div className="auth-error-pill" style={{ margin: '0.75rem 1.5rem 0' }}>
                {wsError}
              </div>
            )}

            <div className="chat-messages">
              {messages.length === 0 ? (
                <div className="chat-empty-hint">
                  <p>
                    Espace d&apos;échange pour <strong>{activeSeance.title}</strong>.
                  </p>
                  <span>
                    Posez vos questions à l&apos;enseignant ci-dessous ou téléchargez la fiche de séance dès qu&apos;elle est publiée.
                  </span>
                </div>
              ) : (
                messages.map((m, idx) => {
                  const isMine =
                    m.sender === 'student' && m.agent_name === myFullName;
                  const rowRole = isMine ? 'self' : m.sender;
                  return (
                    <div key={m.id || idx} className={`chat-bubble-row role-${rowRole}`}>
                      <div className={`chat-bubble ${isMine ? 'bubble-teacher' : `bubble-${m.sender}`}`}>
                        {!isMine && (
                          <div className="agent-badge-tag">
                            {m.sender === 'teacher'
                              ? m.agent_name || 'Enseignant'
                              : m.sender === 'student'
                                ? `Étudiant · ${m.agent_name || ''}`
                                : m.sender === 'board_command'
                                  ? 'Tableau'
                                  : 'NIMO'}
                          </div>
                        )}
                        <div className="bubble-content">
                          <MarkdownMessage content={m.content} />
                        </div>
                      </div>
                    </div>
                  );
                })
              )}
              <div ref={messagesEndRef} />
            </div>

            <div className="chat-bottom-composer-wrap">
              <form onSubmit={handleSendDiscussion} className="composer-card">
                <textarea
                  className="composer-textarea"
                  rows={2}
                  placeholder="Poser une question ou discuter avec l'enseignant..."
                  value={promptInput}
                  onChange={(e) => setPromptInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault();
                      handleSendDiscussion(e);
                    }
                  }}
                />
                <div className="composer-bottom-row">
                  <div className="composer-chips">
                    <span className="composer-chip-info">
                      Discussion de classe · {activeSeance.class_label}
                    </span>
                  </div>
                  <button
                    type="submit"
                    className="composer-send-btn"
                    disabled={sending || !promptInput.trim()}
                    title="Envoyer"
                  >
                    <ArrowUp size={18} />
                  </button>
                </div>
              </form>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
