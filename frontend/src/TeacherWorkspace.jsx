import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUp,
  Camera,
  Check,
  Download,
  FileText,
  LogOut,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  RefreshCw,
  Send,
  Shield,
  Square,
  Trash2,
  Video,
  X,
} from 'lucide-react';

export default function TeacherWorkspace({
  currentUser,
  onLogout,
  onOpenAdmin,
}) {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [classes, setClasses] = useState([]);
  const [seances, setSeances] = useState([]);
  const [activeSeance, setActiveSeance] = useState(null);
  const [messages, setMessages] = useState([]);

  // New seance landing state
  const [selectedClassId, setSelectedClassId] = useState('');
  const [newTitle, setNewTitle] = useState('');
  const [promptInput, setPromptInput] = useState('');
  const [chatMode, setChatMode] = useState('agents'); // 'agents' | 'students'
  const [sending, setSending] = useState(false);
  const [generatingPdf, setGeneratingPdf] = useState(false);
  const [wsError, setWsError] = useState(null);

  // Live board & camera drawer
  const [showBoardDrawer, setShowBoardDrawer] = useState(false);
  const [cameraStatus, setCameraStatus] = useState(null);
  const [cameraNoticeDismissed, setCameraNoticeDismissed] = useState(false);
  const [retryingCamera, setRetryingCamera] = useState(false);
  const [autoEnabled, setAutoEnabled] = useState(true);
  const [liveState, setLiveState] = useState('watching');
  const [watcherState, setWatcherState] = useState('waiting_camera');
  const [boardText, setBoardText] = useState('');
  const [isReading, setIsReading] = useState(false);

  // Video recording state
  const [recordingStatus, setRecordingStatus] = useState({ recording: false, seance_id: null });

  const messagesEndRef = useRef(null);
  const activeSeanceIdRef = useRef(null);

  useEffect(() => {
    activeSeanceIdRef.current = activeSeance?.id ?? null;
  }, [activeSeance]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const loadInitialData = async () => {
    try {
      const [clsRes, seaRes, recRes] = await Promise.all([
        fetch('/api/classes', { credentials: 'same-origin' }),
        fetch('/api/seances', { credentials: 'same-origin' }),
        fetch('/api/seances/recording/status', { credentials: 'same-origin' }),
      ]);
      if (clsRes.ok) {
        const clsData = await clsRes.json();
        setClasses(clsData);
        if (clsData.length > 0 && !selectedClassId) {
          setSelectedClassId(String(clsData[0].id));
        }
      }
      if (seaRes.ok) {
        setSeances(await seaRes.json());
      }
      if (recRes.ok) {
        setRecordingStatus(await recRes.json());
      }
    } catch {
      // Ignore transient startup error
    }
  };

  useEffect(() => {
    loadInitialData();
  }, []);

  // Poll camera status ONLY while a seance is open/started
  useEffect(() => {
    if (!activeSeance?.id) {
      setCameraStatus(null);
      setCameraNoticeDismissed(false);
      return;
    }
    let cancelled = false;
    setCameraNoticeDismissed(false);
    const fetchCam = () => {
      fetch('/api/video/status', { credentials: 'same-origin' })
        .then((r) => (r.ok ? r.json() : null))
        .then((data) => {
          if (!cancelled && data) setCameraStatus(data);
        })
        .catch(() => {});
    };
    fetchCam();
    const initialFollowup = setTimeout(fetchCam, 1800);
    const timer = setInterval(fetchCam, 3000);
    return () => {
      cancelled = true;
      clearTimeout(initialFollowup);
      clearInterval(timer);
    };
  }, [activeSeance?.id]);

  // Subscribe to real-time SSE events (OCR updates + live_agent board commands)
  useEffect(() => {
    const es = new EventSource('/api/sessions/current/events');

    es.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === 'snapshot' && msg.data) {
          setAutoEnabled(Boolean(msg.data.auto_enabled));
          setLiveState(msg.data.state || 'watching');
          setWatcherState(msg.data.watcher_state || 'waiting_camera');
          setIsReading(msg.data.state === 'reading');
          if (msg.data.latest_result?.raw_text) {
            setBoardText(msg.data.latest_result.raw_text);
          }
        } else if (msg.type === 'status') {
          if (typeof msg.auto_enabled === 'boolean') setAutoEnabled(msg.auto_enabled);
          if (msg.state) {
            setLiveState(msg.state);
            setIsReading(msg.state === 'reading');
          }
          if (msg.watcher_state) setWatcherState(msg.watcher_state);
        } else if (msg.type === 'ocr_result' && msg.data) {
          setBoardText(msg.data.raw_text || '');
          setIsReading(false);
        } else if (
          msg.type === 'seance_message' &&
          msg.seance_id === activeSeanceIdRef.current &&
          msg.message
        ) {
          setMessages((prev) =>
            prev.some((m) => m.id === msg.message.id) ? prev : [...prev, msg.message]
          );
        } else if (msg.type === 'agent_message') {
          if (msg.seance_id && msg.seance_id === activeSeanceIdRef.current) {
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
      if (data.seance.board_transcript) {
        setBoardText(data.seance.board_transcript);
      }
      await fetch(`/api/seances/${seanceId}/activate`, {
        method: 'POST',
        credentials: 'same-origin',
      }).catch(() => {});
    } catch (err) {
      setWsError(err.message);
    }
  };

  const handleStartNewSeance = () => {
    setActiveSeance(null);
    setMessages([]);
    setNewTitle('');
    setPromptInput('');
    setWsError(null);
  };

  const handleDeleteSeance = async (e, seanceId) => {
    e.stopPropagation();
    setWsError(null);
    try {
      const res = await fetch(`/api/seances/${seanceId}`, {
        method: 'DELETE',
        credentials: 'same-origin',
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Suppression impossible');
      setSeances((prev) => prev.filter((item) => item.id !== seanceId));
      if (activeSeance?.id === seanceId) {
        setActiveSeance(null);
        setMessages([]);
      }
    } catch (err) {
      setWsError(err.message);
    }
  };

  const handleCreateOrSend = async (e) => {
    e.preventDefault();
    setWsError(null);

    // Case 1: Creating a new seance from the landing view
    if (!activeSeance) {
      if (!selectedClassId) {
        setWsError("Aucune classe assignée. Demandez à l'administration de vous assigner une classe.");
        return;
      }
      setSending(true);
      try {
        const res = await fetch('/api/seances', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          credentials: 'same-origin',
          body: JSON.stringify({
            class_id: Number(selectedClassId),
            title: newTitle.trim() || null,
          }),
        });
        const created = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(created.detail || 'Impossible de créer la séance');

        setSeances((prev) => [created, ...prev]);
        setActiveSeance(created);
        setMessages([]);

        if (promptInput.trim()) {
          const initialMsg = promptInput.trim();
          setPromptInput('');
          await sendChatMessage(created.id, initialMsg);
        }
      } catch (err) {
        setWsError(err.message);
      } finally {
        setSending(false);
      }
      return;
    }

    // Case 2: Sending chat in active seance
    if (!promptInput.trim()) return;
    const text = promptInput.trim();
    setPromptInput('');
    setSending(true);
    try {
      await sendChatMessage(activeSeance.id, text);
    } catch (err) {
      setWsError(err.message);
    } finally {
      setSending(false);
    }
  };

  const sendChatMessage = async (seanceId, messageText) => {
    if (chatMode === 'students') {
      const res = await fetch(`/api/seances/${seanceId}/discuss`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ message: messageText }),
      });
      const created = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(created.detail || "Erreur lors de l'envoi aux étudiants");
      }
      setMessages((prev) =>
        prev.some((m) => m.id === created.id) ? prev : [...prev, created]
      );
      return;
    }

    const optimistic = {
      id: `tmp-${Date.now()}`,
      sender: 'teacher',
      content: messageText,
    };
    setMessages((prev) => [...prev, optimistic]);

    const res = await fetch(`/api/seances/${seanceId}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'same-origin',
      body: JSON.stringify({ message: messageText }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setMessages((prev) => prev.filter((m) => m.id !== optimistic.id));
      throw new Error(data.detail || 'Erreur lors de la réponse des agents');
    }

    setMessages((prev) => [
      ...prev.filter((m) => m.id !== optimistic.id),
      data.user_message,
      data.assistant_message,
    ]);
    if (data.seance) {
      setActiveSeance(data.seance);
      setSeances((prev) => prev.map((s) => (s.id === data.seance.id ? data.seance : s)));
    }
  };

  const handleGenerateSummary = async () => {
    if (!activeSeance) return;
    setGeneratingPdf(true);
    setWsError(null);
    try {
      const res = await fetch(`/api/seances/${activeSeance.id}/generate-summary`, {
        method: 'POST',
        credentials: 'same-origin',
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Échec de génération de la fiche');
      setActiveSeance(data.seance);
      setMessages(data.messages || []);
      setSeances((prev) => prev.map((s) => (s.id === data.seance.id ? data.seance : s)));
    } catch (err) {
      setWsError(err.message);
    } finally {
      setGeneratingPdf(false);
    }
  };

  const handleTogglePublish = async () => {
    if (!activeSeance) return;
    setWsError(null);
    try {
      const res = await fetch(`/api/seances/${activeSeance.id}/publish`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ published: !activeSeance.published_to_students }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Impossible de modifier la publication');
      setActiveSeance(data);
      setSeances((prev) => prev.map((s) => (s.id === data.id ? data : s)));
    } catch (err) {
      setWsError(err.message);
    }
  };

  const handleToggleRecording = async () => {
    if (!activeSeance) return;
    setWsError(null);
    const isRecThis = recordingStatus.recording && recordingStatus.seance_id === activeSeance.id;
    const url = isRecThis
      ? `/api/seances/${activeSeance.id}/record/stop`
      : `/api/seances/${activeSeance.id}/record/start`;
    try {
      const res = await fetch(url, { method: 'POST', credentials: 'same-origin' });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Erreur enregistrement vidéo');
      setRecordingStatus(data);
    } catch (err) {
      setWsError(err.message);
    }
  };

  const handleToggleAutoOcr = async () => {
    try {
      const res = await fetch('/api/sessions/current/auto', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ enabled: !autoEnabled }),
      });
      if (res.ok) {
        const snap = await res.json();
        setAutoEnabled(Boolean(snap.auto_enabled));
        setLiveState(snap.state || 'watching');
      }
    } catch {
      // Ignore
    }
  };

  const handleReadNow = async () => {
    setIsReading(true);
    setWsError(null);
    try {
      const res = await fetch('/api/sessions/current/ocr-now', {
        method: 'POST',
        credentials: 'same-origin',
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setBoardText(data.raw_text || '');
      } else {
        setWsError(data.detail || 'Caméra non disponible pour lire le tableau');
      }
    } catch {
      setWsError('Caméra non disponible pour lire le tableau');
    } finally {
      setIsReading(false);
    }
  };

  const handleRetryCamera = async () => {
    setRetryingCamera(true);
    setCameraNoticeDismissed(false);
    try {
      const res = await fetch('/api/video/connect', {
        method: 'POST',
        credentials: 'same-origin',
      });
      if (res.ok) {
        const data = await res.json();
        setCameraStatus(data);
      }
      setTimeout(() => {
        fetch('/api/video/status', { credentials: 'same-origin' })
          .then((r) => (r.ok ? r.json() : null))
          .then((data) => {
            if (data) setCameraStatus(data);
          })
          .catch(() => {})
          .finally(() => setRetryingCamera(false));
      }, 1800);
    } catch {
      setRetryingCamera(false);
    }
  };

  const isCameraOnline = cameraStatus?.state === 'CONNECTED';
  const showCameraUnavailableBanner = Boolean(
    activeSeance &&
      !cameraNoticeDismissed &&
      cameraStatus &&
      cameraStatus.state !== 'CONNECTED' &&
      cameraStatus.error_message
  );
  const isRecordingHere =
    recordingStatus.recording && activeSeance && recordingStatus.seance_id === activeSeance.id;

  return (
    <div className="chat-shell">
      {/* Left Sidebar */}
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

        <button type="button" className="new-chat-pill" onClick={handleStartNewSeance}>
          <Plus size={16} />
          <span>Nouvelle séance</span>
        </button>

        <div className="sidebar-list">
          <div className="sidebar-section-label">Séances récentes</div>
          {seances.length === 0 ? (
            <p className="sidebar-empty">Aucune séance enregistrée</p>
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
                  <span className="seance-item-sub">{s.class_label}</span>
                </button>
                <button
                  type="button"
                  className="seance-delete-btn"
                  onClick={(e) => handleDeleteSeance(e, s.id)}
                  title="Supprimer la séance"
                >
                  <Trash2 size={14} />
                </button>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-footer">
          <div className="sidebar-user-row">
            <div className="user-avatar">
              {currentUser.first_name?.[0]?.toUpperCase() || 'U'}
            </div>
            <div className="sidebar-user-meta">
              <span className="sidebar-user-name">
                {currentUser.first_name} {currentUser.last_name}
              </span>
              <span className="sidebar-user-email">{currentUser.email}</span>
            </div>
          </div>
          <div className="sidebar-footer-actions">
            {onOpenAdmin && (
              <button type="button" className="sidebar-mini-btn" onClick={onOpenAdmin} title="Administration">
                <Shield size={14} /> Admin
              </button>
            )}
            <button type="button" className="sidebar-mini-btn" onClick={onLogout} title="Déconnexion">
              <LogOut size={14} /> Quitter
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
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
          /* Centered Landing View */
          <div className="chat-landing">
            <div className="landing-hero">
              <svg className="landing-logo-icon" viewBox="0 0 32 32" fill="none">
                <rect x="3" y="5" width="26" height="18" rx="4" stroke="#5b84f8" strokeWidth="2.4" />
                <path d="M9 12.5H17M9 16.5H23" stroke="#5b84f8" strokeWidth="2.2" strokeLinecap="round" />
                <path d="M12 26.5H20" stroke="#5b84f8" strokeWidth="2.4" strokeLinecap="round" />
              </svg>
              <h1>Bonjour, {currentUser.first_name}. Prêt pour votre séance ?</h1>
            </div>

            {wsError && <div className="auth-error-pill">{wsError}</div>}

            <form onSubmit={handleCreateOrSend} className="composer-card composer-centered">
              <div className="composer-meta-row">
                <select
                  className="composer-select"
                  value={selectedClassId}
                  onChange={(e) => setSelectedClassId(e.target.value)}
                  aria-label="Choisir la classe et le groupe"
                >
                  {classes.length === 0 ? (
                    <option value="">Aucune classe assignée</option>
                  ) : (
                    classes.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.label} ({c.student_ids.length} étud.)
                      </option>
                    ))
                  )}
                </select>
                <input
                  type="text"
                  className="composer-title-input"
                  placeholder="Titre de la séance (optionnel)"
                  value={newTitle}
                  onChange={(e) => setNewTitle(e.target.value)}
                />
              </div>

              <textarea
                className="composer-textarea"
                rows={2}
                placeholder="Démarrez la séance directement ou posez une question à NIMO..."
                value={promptInput}
                onChange={(e) => setPromptInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleCreateOrSend(e);
                  }
                }}
              />

              <div className="composer-bottom-row">
                <div className="composer-chips">
                  <span className="composer-chip-info">
                    Orchestrateur Multi-Agents · Live + Summary + Style + QA
                  </span>
                </div>
                <button
                  type="submit"
                  className="composer-send-btn"
                  disabled={sending || !selectedClassId}
                  title="Créer et démarrer la séance"
                >
                  <ArrowUp size={18} />
                </button>
              </div>
            </form>
          </div>
        ) : (
          /* Active Séance Conversation View */
          <div className="chat-active-wrap">
            <header className="chat-topbar">
              <div className="chat-topbar-info">
                <h2>{activeSeance.title}</h2>
                <span className="badge">{activeSeance.class_label}</span>
              </div>

              <div className="chat-topbar-actions">
                <button
                  type="button"
                  className={`pill-action-btn ${showBoardDrawer ? 'active' : ''}`}
                  onClick={() => setShowBoardDrawer((v) => !v)}
                >
                  <Camera size={15} />
                  <span>Tableau</span>
                </button>

                <button
                  type="button"
                  className={`pill-action-btn ${isRecordingHere ? 'recording' : ''}`}
                  onClick={handleToggleRecording}
                >
                  {isRecordingHere ? <Square size={14} /> : <Video size={15} />}
                  <span>{isRecordingHere ? 'Arrêter vidéo' : 'Enregistrer vidéo'}</span>
                </button>

                <button
                  type="button"
                  className="pill-action-btn"
                  onClick={handleGenerateSummary}
                  disabled={generatingPdf}
                >
                  <FileText size={15} />
                  <span>{generatingPdf ? 'Validation QA...' : 'Générer fiche'}</span>
                </button>

                {activeSeance.has_pdf && (
                  <>
                    <a
                      href={`/api/seances/${activeSeance.id}/pdf`}
                      target="_blank"
                      rel="noreferrer"
                      className="pill-action-btn"
                    >
                      <Download size={15} />
                      <span>PDF</span>
                    </a>
                    <button
                      type="button"
                      className={`pill-action-btn ${activeSeance.published_to_students ? 'published' : ''}`}
                      onClick={handleTogglePublish}
                    >
                      {activeSeance.published_to_students ? <Check size={15} /> : <Send size={14} />}
                      <span>
                        {activeSeance.published_to_students ? 'Publié' : 'Publier étudiants'}
                      </span>
                    </button>
                  </>
                )}
              </div>
            </header>

            {showCameraUnavailableBanner && (
              <div className="camera-warning-banner" role="status">
                <div className="camera-warning-text">
                  <AlertTriangle size={16} />
                  <span>
                    Caméra non disponible — vous pouvez continuer la séance (chat, fiches PDF et
                    discussion étudiants) ou connecter la caméra puis réessayer.
                  </span>
                </div>
                <div className="camera-warning-actions">
                  <button
                    type="button"
                    className="camera-warning-btn"
                    onClick={handleRetryCamera}
                    disabled={retryingCamera}
                  >
                    <RefreshCw size={13} />
                    <span>{retryingCamera ? 'Vérification...' : 'Réessayer'}</span>
                  </button>
                  <button
                    type="button"
                    className="icon-ghost-btn"
                    onClick={() => setCameraNoticeDismissed(true)}
                    title="Masquer"
                    aria-label="Masquer l'alerte caméra"
                  >
                    <X size={15} />
                  </button>
                </div>
              </div>
            )}

            {showBoardDrawer && (
              <div className="board-drawer">
                <div className="board-drawer-cam">
                  {isCameraOnline ? (
                    <img src="/api/video/stream" alt="Tableau en direct" className="drawer-video" />
                  ) : (
                    <div className="drawer-cam-empty">Caméra hors ligne</div>
                  )}
                  <div className="drawer-cam-controls">
                    <button type="button" className="copy-btn" onClick={handleToggleAutoOcr}>
                      {autoEnabled ? '⏸ Pause auto' : '▶ Auto actif'}
                    </button>
                    <button
                      type="button"
                      className="copy-btn"
                      onClick={handleReadNow}
                      disabled={!isCameraOnline || isReading}
                    >
                      {isReading ? 'Lecture...' : '🔄 Lire maintenant'}
                    </button>
                    <span className="drawer-status">
                      {liveState === 'reading' ? 'Analyse...' : watcherState}
                    </span>
                  </div>
                </div>
                <div className="board-drawer-text">
                  <div className="drawer-text-head">Transcription live du tableau</div>
                  <pre className="drawer-transcript">
                    {boardText || 'En attente de contenu écrit sur le tableau...'}
                  </pre>
                </div>
              </div>
            )}

            {wsError && (
              <div className="auth-error-pill" style={{ margin: '0.75rem 1.5rem 0' }}>
                {wsError}
              </div>
            )}

            <div className="chat-messages">
              {messages.length === 0 ? (
                <div className="chat-empty-hint">
                  <p>
                    Séance prête pour <strong>{activeSeance.class_label}</strong>.
                  </p>
                  <span>
                    Posez une question ci-dessous, écrivez <code>NIMO: ...</code> sur le tableau, ou cliquez sur <strong>Générer fiche</strong>.
                  </span>
                </div>
              ) : (
                messages.map((m, idx) => (
                  <div key={m.id || idx} className={`chat-bubble-row role-${m.sender}`}>
                    <div className={`chat-bubble bubble-${m.sender}`}>
                      {m.sender === 'assistant' && m.agent_name && (
                        <div className="agent-badge-tag">{m.agent_name}</div>
                      )}
                      {m.sender === 'student' && (
                        <div className="agent-badge-tag">
                          Étudiant · {m.agent_name || ''}
                        </div>
                      )}
                      {m.sender === 'board_command' && (
                        <div className="agent-badge-tag">Ordre détecté sur le tableau</div>
                      )}
                      <div className="bubble-content">{m.content}</div>
                    </div>
                  </div>
                ))
              )}
              <div ref={messagesEndRef} />
            </div>

            <div className="chat-bottom-composer-wrap">
              <form onSubmit={handleCreateOrSend} className="composer-card">
                <textarea
                  className="composer-textarea"
                  rows={2}
                  placeholder={
                    chatMode === 'students'
                      ? 'Envoyer un message directement aux étudiants de la séance...'
                      : 'Discuter avec NIMO (ou demander la fiche finale)...'
                  }
                  value={promptInput}
                  onChange={(e) => setPromptInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault();
                      handleCreateOrSend(e);
                    }
                  }}
                />
                <div className="composer-bottom-row">
                  <div className="composer-chips">
                    <button
                      type="button"
                      className={`composer-chip-btn ${chatMode === 'agents' ? 'active' : ''}`}
                      onClick={() => setChatMode('agents')}
                    >
                      🤖 Agents
                    </button>
                    <button
                      type="button"
                      className={`composer-chip-btn ${chatMode === 'students' ? 'active' : ''}`}
                      onClick={() => setChatMode('students')}
                    >
                      💬 Répondre aux étudiants
                    </button>
                    <button
                      type="button"
                      className={`composer-chip-btn ${showBoardDrawer ? 'active' : ''}`}
                      onClick={() => setShowBoardDrawer((v) => !v)}
                    >
                      📷 Tableau live
                    </button>
                    <button
                      type="button"
                      className="composer-chip-btn"
                      onClick={handleGenerateSummary}
                      disabled={generatingPdf}
                    >
                      📄 Fiche Étudiants (QA)
                    </button>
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
