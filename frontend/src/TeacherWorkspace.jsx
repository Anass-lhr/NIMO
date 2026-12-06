import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUp,
  Camera,
  Check,
  Download,
  FilePlus2,
  FileText,
  LogOut,
  PanelLeftClose,
  PanelLeftOpen,
  Paperclip,
  Plus,
  RefreshCw,
  Send,
  Shield,
  Square,
  Trash2,
  Video,
  X,
} from 'lucide-react';
import MarkdownMessage from './MarkdownMessage';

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
  const [attachedFile, setAttachedFile] = useState(null);
  const [addToSummary, setAddToSummary] = useState(false);
  const [sending, setSending] = useState(false);
  const [generatingPdf, setGeneratingPdf] = useState(false);
  const [wsError, setWsError] = useState(null);

  // Live board & camera drawer
  const [showBoardDrawer, setShowBoardDrawer] = useState(false);
  const [cameraStatus, setCameraStatus] = useState(null);
  const [cameraNoticeDismissed, setCameraNoticeDismissed] = useState(false);
  const [retryingCamera, setRetryingCamera] = useState(false);
  const [camModeUi, setCamModeUi] = useState('usb_tethering'); // 'usb_tethering' | 'wifi'
  const [wifiUrlInput, setWifiUrlInput] = useState('');
  const [autoEnabled, setAutoEnabled] = useState(true);
  const [liveState, setLiveState] = useState('watching');
  const [watcherState, setWatcherState] = useState('waiting_camera');
  const [boardText, setBoardText] = useState('');
  const [boardChunks, setBoardChunks] = useState([]);
  const [boardViewMode, setBoardViewMode] = useState('structured'); // 'structured' | 'raw'
  const [isReading, setIsReading] = useState(false);

  // Video recording state
  const [recordingStatus, setRecordingStatus] = useState({ recording: false, seance_id: null });

  const messagesEndRef = useRef(null);
  const activeSeanceIdRef = useRef(null);
  const fileInputRef = useRef(null);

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
        .catch(() => { });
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
        } else if (
          msg.type === 'board_structured' &&
          msg.seance_id === activeSeanceIdRef.current
        ) {
          if (msg.board_transcript) setBoardText(msg.board_transcript);
          if (Array.isArray(msg.chunks)) setBoardChunks(msg.chunks);
        } else if (msg.type === 'agent_message') {
          if (msg.seance_id && msg.seance_id === activeSeanceIdRef.current) {
            if (msg.board_transcript) setBoardText(msg.board_transcript);
            if (Array.isArray(msg.board_chunks)) setBoardChunks(msg.board_chunks);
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
      setBoardText(data.seance.board_transcript || '');
      const chunksRes = await fetch(`/api/seances/${seanceId}/board-chunks`, {
        credentials: 'same-origin',
      }).catch(() => null);
      if (chunksRes && chunksRes.ok) {
        setBoardChunks(await chunksRes.json());
      } else {
        setBoardChunks([]);
      }
      await fetch(`/api/seances/${seanceId}/activate`, {
        method: 'POST',
        credentials: 'same-origin',
      }).catch(() => { });
    } catch (err) {
      setWsError(err.message);
    }
  };

  const handleStartNewSeance = () => {
    setActiveSeance(null);
    setMessages([]);
    setBoardText('');
    setBoardChunks([]);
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
        setBoardText('');
        setBoardChunks([]);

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

    // Case 2: Sending chat (or file/image attachment) in active seance
    if (!promptInput.trim() && !(chatMode === 'agents' && attachedFile)) return;
    const text = promptInput.trim();
    const fileToSend = chatMode === 'agents' ? attachedFile : null;
    const shouldAddSummary = chatMode === 'agents' ? addToSummary : false;

    setPromptInput('');
    setAttachedFile(null);
    setAddToSummary(false);
    setSending(true);
    try {
      await sendChatMessage(activeSeance.id, text, fileToSend, shouldAddSummary);
    } catch (err) {
      setWsError(err.message);
    } finally {
      setSending(false);
    }
  };

  const sendChatMessage = async (
    seanceId,
    messageText,
    fileToSend = null,
    shouldAddSummary = false
  ) => {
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

    const previewLabel = fileToSend
      ? `${messageText ? `${messageText}\n\n` : ''}📎 Pièce jointe : \`${fileToSend.name}\``
      : messageText;
    const optimistic = {
      id: `tmp-${Date.now()}`,
      sender: 'teacher',
      content: previewLabel,
    };
    setMessages((prev) => [...prev, optimistic]);

    let res;
    if (fileToSend) {
      const formData = new FormData();
      formData.append('file', fileToSend);
      formData.append('message', messageText);
      formData.append('add_to_summary', shouldAddSummary ? 'true' : 'false');
      res = await fetch(`/api/seances/${seanceId}/chat-upload`, {
        method: 'POST',
        credentials: 'same-origin',
        body: formData,
      });
    } else {
      res = await fetch(`/api/seances/${seanceId}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({
          message: messageText,
          add_to_summary: shouldAddSummary,
        }),
      });
    }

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
    if (Array.isArray(data.board_chunks)) {
      setBoardChunks(data.board_chunks);
    }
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
          .catch(() => { })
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
                  <div className="drawer-text-head-row">
                    <span className="drawer-text-head">
                      Mémoire structurée du tableau (pgvector)
                    </span>
                    <div className="board-view-toggle">
                      <button
                        type="button"
                        className={`board-toggle-btn ${boardViewMode === 'structured' ? 'active' : ''}`}
                        onClick={() => setBoardViewMode('structured')}
                      >
                        Structuré ({boardChunks.length})
                      </button>
                      <button
                        type="button"
                        className={`board-toggle-btn ${boardViewMode === 'raw' ? 'active' : ''}`}
                        onClick={() => setBoardViewMode('raw')}
                      >
                        Texte brut
                      </button>
                    </div>
                  </div>

                  {boardViewMode === 'structured' ? (
                    boardChunks.length === 0 ? (
                      <div className="drawer-transcript">
                        En attente d&apos;extraction du tableau vers la base vectorielle...
                      </div>
                    ) : (
                      <div className="board-chunks-list">
                        {boardChunks.map((chunk, idx) => (
                          <div key={chunk.id || idx} className="board-chunk-card">
                            <div className="board-chunk-head">
                              <span className="board-chunk-type">{chunk.chunk_type}</span>
                              <span className="board-chunk-title">{chunk.section_title}</span>
                              <button
                                type="button"
                                className="board-chunk-discuss-btn"
                                onClick={() => {
                                  setChatMode('agents');
                                  setPromptInput(
                                    `Explique et discute la section « ${chunk.section_title} » du tableau : `
                                  );
                                }}
                                title="Discuter de cette section avec NIMO"
                              >
                                Discuter
                              </button>
                            </div>
                            <pre className="board-chunk-body">{chunk.content}</pre>
                            {chunk.formulas && chunk.formulas.length > 0 && (
                              <div className="board-chunk-formulas">
                                {chunk.formulas.map((f, fIdx) => (
                                  <span key={fIdx} className="board-formula-chip">
                                    {f}
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    )
                  ) : (
                    <pre className="drawer-transcript">
                      {boardText || 'En attente de contenu écrit sur le tableau...'}
                    </pre>
                  )}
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
                      <div className="bubble-content">
                        <MarkdownMessage content={m.content} />
                      </div>
                    </div>
                  </div>
                ))
              )}
              <div ref={messagesEndRef} />
            </div>

            <div className="chat-bottom-composer-wrap">
              <form onSubmit={handleCreateOrSend} className="composer-card">
                {chatMode === 'agents' && attachedFile && (
                  <div className="attachment-preview-row">
                    <span className="attachment-preview-pill">
                      <Paperclip size={13} />
                      <span>{attachedFile.name}</span>
                      <button
                        type="button"
                        className="attachment-remove-btn"
                        onClick={() => setAttachedFile(null)}
                        title="Retirer la pièce jointe"
                      >
                        <X size={13} />
                      </button>
                    </span>
                  </div>
                )}

                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*,.pdf,.txt,.md,.docx,.csv"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    const picked = e.target.files?.[0] || null;
                    setAttachedFile(picked);
                    e.target.value = '';
                  }}
                />

                <textarea
                  className="composer-textarea"
                  rows={2}
                  placeholder={
                    chatMode === 'students'
                      ? 'Envoyer un message directement aux étudiants de la séance...'
                      : attachedFile
                        ? `Consigne pour "${attachedFile.name}" (ou envoyer pour extraire / ajouter)...`
                        : addToSummary
                          ? 'Écrivez ce que NIMO doit ajouter au résumé du cours...'
                          : 'Discuter avec NIMO (ou joindre une image/fichier pour compléter le cours)...'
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
                    {chatMode === 'agents' && (
                      <>
                        <button
                          type="button"
                          className={`composer-chip-btn ${attachedFile ? 'active' : ''}`}
                          onClick={() => fileInputRef.current?.click()}
                          title="Joindre une image, un PDF, un DOCX ou un fichier texte"
                        >
                          <Paperclip size={13} style={{ verticalAlign: 'middle', marginRight: '0.25rem' }} />
                          Joindre image/fichier
                        </button>
                        <button
                          type="button"
                          className={`composer-chip-btn ${addToSummary ? 'active' : ''}`}
                          onClick={() => setAddToSummary((v) => !v)}
                          title="Intégrer ce message ou cette pièce jointe dans le résumé PDF"
                        >
                          <FilePlus2 size={13} style={{ verticalAlign: 'middle', marginRight: '0.25rem' }} />
                          Ajouter au résumé
                        </button>
                      </>
                    )}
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
                    disabled={sending || (!promptInput.trim() && !(chatMode === 'agents' && attachedFile))}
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
