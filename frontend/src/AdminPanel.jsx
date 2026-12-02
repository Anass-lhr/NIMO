import React, { useEffect, useState } from 'react';
import {
  Check,
  GraduationCap,
  LogOut,
  MessageSquare,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  RefreshCw,
  Trash2,
  UserPlus,
  Users,
  X,
} from 'lucide-react';

const ROLE_LABELS = {
  student: 'Étudiant',
  teacher: 'Enseignant',
  administrator: 'Administrateur',
};

const SPECIALITE_LABELS = {
  ai_data: 'AI & Data',
  developement: 'Développement',
  cybersecurity: 'Cybersécurité',
};

export default function AdminPanel({ currentUser, onLogout, onOpenSeances }) {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [section, setSection] = useState('users'); // 'users' | 'classes'

  const [users, setUsers] = useState([]);
  const [classes, setClasses] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Collapsible creation drawers
  const [showUserForm, setShowUserForm] = useState(false);
  const [showClassForm, setShowClassForm] = useState(false);
  const [editingTeachersClassId, setEditingTeachersClassId] = useState(null);
  const [editingTeacherIds, setEditingTeacherIds] = useState([]);
  const [editingStudentsClassId, setEditingStudentsClassId] = useState(null);
  const [editingStudentIds, setEditingStudentIds] = useState([]);

  // New user fields
  const [creatingUser, setCreatingUser] = useState(false);
  const [role, setRole] = useState('student');
  const [firstName, setFirstName] = useState('');
  const [lastName, setLastName] = useState('');
  const [matricule, setMatricule] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [birthdate, setBirthdate] = useState('');
  const [adresse, setAdresse] = useState('');

  // New class fields
  const [creatingClass, setCreatingClass] = useState(false);
  const [classYear, setClassYear] = useState(5);
  const [classSpecialite, setClassSpecialite] = useState('ai_data');
  const [classGroup, setClassGroup] = useState('G1');
  const [selectedStudentIds, setSelectedStudentIds] = useState([]);
  const [selectedTeacherIds, setSelectedTeacherIds] = useState([]);

  const fetchAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [uRes, cRes] = await Promise.all([
        fetch('/api/auth/users', { credentials: 'same-origin' }),
        fetch('/api/classes', { credentials: 'same-origin' }),
      ]);
      const uData = await uRes.json().catch(() => []);
      const cData = await cRes.json().catch(() => []);
      if (!uRes.ok) throw new Error(uData.detail || 'Impossible de charger les utilisateurs');
      if (!cRes.ok) throw new Error(cData.detail || 'Impossible de charger les classes');
      setUsers(Array.isArray(uData) ? uData : []);
      setClasses(Array.isArray(cData) ? cData : []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchAll();
  }, []);

  const handleCreateUser = async (e) => {
    e.preventDefault();
    setCreatingUser(true);
    setError(null);
    try {
      const res = await fetch('/api/auth/users', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({
          first_name: firstName,
          last_name: lastName,
          email,
          password,
          birthdate,
          adresse,
          role,
          matricule: role === 'administrator' ? null : matricule,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(typeof data.detail === 'string' ? data.detail : 'Erreur lors de la création');
      }
      setFirstName('');
      setLastName('');
      setMatricule('');
      setEmail('');
      setPassword('');
      setBirthdate('');
      setAdresse('');
      setShowUserForm(false);
      await fetchAll();
    } catch (err) {
      setError(err.message);
    } finally {
      setCreatingUser(false);
    }
  };

  const handleDeleteUser = async (userId) => {
    setError(null);
    try {
      const res = await fetch(`/api/auth/users/${userId}`, {
        method: 'DELETE',
        credentials: 'same-origin',
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Suppression impossible');
      setUsers((prev) => prev.filter((u) => u.id !== userId));
    } catch (err) {
      setError(err.message);
    }
  };

  const toggleId = (setter, id) => {
    setter((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const handleCreateClass = async (e) => {
    e.preventDefault();
    setCreatingClass(true);
    setError(null);
    try {
      const res = await fetch('/api/classes', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({
          year: Number(classYear),
          specialite: classSpecialite,
          group_name: classGroup,
          student_ids: selectedStudentIds,
          teacher_ids: selectedTeacherIds,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Impossible de créer la classe');
      setSelectedStudentIds([]);
      setSelectedTeacherIds([]);
      setShowClassForm(false);
      await fetchAll();
    } catch (err) {
      setError(err.message);
    } finally {
      setCreatingClass(false);
    }
  };

  const handleDeleteClass = async (classId) => {
    setError(null);
    try {
      const res = await fetch(`/api/classes/${classId}`, {
        method: 'DELETE',
        credentials: 'same-origin',
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Suppression impossible');
      setClasses((prev) => prev.filter((c) => c.id !== classId));
    } catch (err) {
      setError(err.message);
    }
  };

  const openAssignTeachers = (cls) => {
    setEditingStudentsClassId(null);
    setEditingTeachersClassId(cls.id);
    setEditingTeacherIds(cls.teacher_ids || []);
  };

  const handleSaveClassTeachers = async (classId) => {
    setError(null);
    try {
      const res = await fetch(`/api/classes/${classId}/teachers`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ teacher_ids: editingTeacherIds }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Impossible de mettre à jour les enseignants');
      setClasses((prev) => prev.map((c) => (c.id === classId ? data : c)));
      setEditingTeachersClassId(null);
    } catch (err) {
      setError(err.message);
    }
  };

  const openAssignStudents = (cls) => {
    setEditingTeachersClassId(null);
    setEditingStudentsClassId(cls.id);
    setEditingStudentIds(cls.student_ids || []);
  };

  const handleSaveClassStudents = async (classId) => {
    setError(null);
    try {
      const res = await fetch(`/api/classes/${classId}/students`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ student_ids: editingStudentIds }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Impossible de mettre à jour les étudiants');
      setClasses((prev) => prev.map((c) => (c.id === classId ? data : c)));
      setEditingStudentsClassId(null);
    } catch (err) {
      setError(err.message);
    }
  };

  const studentUsers = users.filter((u) => u.role === 'student');
  const teacherUsers = users.filter((u) => u.role === 'teacher');
  const userById = Object.fromEntries(users.map((u) => [u.id, u]));

  return (
    <div className="chat-shell">
      {/* Matte Left Sidebar matching TeacherWorkspace */}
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
            title="Réduire"
          >
            <PanelLeftClose size={18} />
          </button>
        </div>

        <nav className="admin-nav">
          <div className="sidebar-section-label">Administration</div>
          <button
            type="button"
            className={`admin-nav-item ${section === 'users' ? 'active' : ''}`}
            onClick={() => setSection('users')}
          >
            <Users size={16} />
            <span>Utilisateurs</span>
            <span className="nav-count">{users.length}</span>
          </button>
          <button
            type="button"
            className={`admin-nav-item ${section === 'classes' ? 'active' : ''}`}
            onClick={() => setSection('classes')}
          >
            <GraduationCap size={16} />
            <span>Classes</span>
            <span className="nav-count">{classes.length}</span>
          </button>

          {onOpenSeances && (
            <>
              <div className="sidebar-section-label" style={{ marginTop: '0.85rem' }}>
                Cours
              </div>
              <button type="button" className="admin-nav-item" onClick={onOpenSeances}>
                <MessageSquare size={16} />
                <span>Espace Séances</span>
              </button>
            </>
          )}
        </nav>

        <div className="sidebar-footer">
          <div className="sidebar-user-row">
            <div className="user-avatar">
              {currentUser.first_name?.[0]?.toUpperCase() || 'A'}
            </div>
            <div className="sidebar-user-meta">
              <span className="sidebar-user-name">
                {currentUser.first_name} {currentUser.last_name}
              </span>
              <span className="sidebar-user-email">{currentUser.email}</span>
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

        <header className="admin-topbar">
          <div className="admin-topbar-title">
            <h1>{section === 'users' ? 'Utilisateurs' : 'Classes & Groupes'}</h1>
            <span className="admin-topbar-sub">
              {section === 'users'
                ? `${users.length} compte(s) enregistré(s)`
                : `${classes.length} classe(s) configurée(s)`}
            </span>
          </div>

          <div className="admin-topbar-actions">
            <button
              type="button"
              className="icon-ghost-btn"
              onClick={fetchAll}
              title="Actualiser"
            >
              <RefreshCw size={16} />
            </button>
            {section === 'users' ? (
              <button
                type="button"
                className="matte-btn-primary"
                onClick={() => setShowUserForm((v) => !v)}
              >
                <UserPlus size={15} />
                <span>{showUserForm ? 'Fermer' : 'Nouvel utilisateur'}</span>
              </button>
            ) : (
              <button
                type="button"
                className="matte-btn-primary"
                onClick={() => setShowClassForm((v) => !v)}
              >
                <Plus size={15} />
                <span>{showClassForm ? 'Fermer' : 'Nouvelle classe'}</span>
              </button>
            )}
          </div>
        </header>

        <div className="admin-content">
          {error && (
            <div className="auth-error-pill" style={{ marginBottom: '1rem' }}>
              {error}
            </div>
          )}

          {section === 'users' ? (
            <>
              {showUserForm && (
                <form onSubmit={handleCreateUser} className="admin-drawer-card">
                  <div className="drawer-card-head">
                    <h3>Ajouter un utilisateur</h3>
                    <button
                      type="button"
                      className="icon-ghost-btn"
                      onClick={() => setShowUserForm(false)}
                    >
                      <X size={16} />
                    </button>
                  </div>

                  <div className="admin-form-grid">
                    <div className="matte-field">
                      <label htmlFor="admin-role">Rôle</label>
                      <select
                        id="admin-role"
                        value={role}
                        onChange={(e) => setRole(e.target.value)}
                      >
                        <option value="student">Étudiant</option>
                        <option value="teacher">Enseignant</option>
                        <option value="administrator">Administrateur</option>
                      </select>
                    </div>
                    <div className="matte-field">
                      <label htmlFor="admin-fn">Prénom</label>
                      <input
                        id="admin-fn"
                        type="text"
                        required
                        value={firstName}
                        onChange={(e) => setFirstName(e.target.value)}
                      />
                    </div>
                    <div className="matte-field">
                      <label htmlFor="admin-ln">Nom</label>
                      <input
                        id="admin-ln"
                        type="text"
                        required
                        value={lastName}
                        onChange={(e) => setLastName(e.target.value)}
                      />
                    </div>
                    {role !== 'administrator' && (
                      <div className="matte-field">
                        <label htmlFor="admin-mat">Matricule</label>
                        <input
                          id="admin-mat"
                          type="text"
                          required
                          value={matricule}
                          onChange={(e) => setMatricule(e.target.value)}
                        />
                      </div>
                    )}
                    <div className="matte-field">
                      <label htmlFor="admin-email">Email</label>
                      <input
                        id="admin-email"
                        type="email"
                        required
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                      />
                    </div>
                    <div className="matte-field">
                      <label htmlFor="admin-pw">Mot de passe</label>
                      <input
                        id="admin-pw"
                        type="password"
                        required
                        minLength={6}
                        value={password}
                        onChange={(e) => setPassword(e.target.value)}
                      />
                    </div>
                    <div className="matte-field">
                      <label htmlFor="admin-bd">Date de naissance</label>
                      <input
                        id="admin-bd"
                        type="date"
                        required
                        value={birthdate}
                        onChange={(e) => setBirthdate(e.target.value)}
                      />
                    </div>
                    <div className="matte-field">
                      <label htmlFor="admin-addr">Adresse</label>
                      <input
                        id="admin-addr"
                        type="text"
                        required
                        value={adresse}
                        onChange={(e) => setAdresse(e.target.value)}
                      />
                    </div>
                  </div>

                  <div className="drawer-card-actions">
                    <button type="submit" className="matte-btn-primary" disabled={creatingUser}>
                      {creatingUser ? 'Enregistrement...' : 'Créer le compte'}
                    </button>
                  </div>
                </form>
              )}

              <div className="admin-table-surface">
                {loading ? (
                  <p className="admin-empty-text">Chargement...</p>
                ) : (
                  <div className="table-scroll">
                    <table className="matte-table">
                      <thead>
                        <tr>
                          <th>Nom</th>
                          <th>Rôle</th>
                          <th>Matricule</th>
                          <th>Email</th>
                          <th>Naissance</th>
                          <th>Adresse</th>
                          <th></th>
                        </tr>
                      </thead>
                      <tbody>
                        {users.map((u) => (
                          <tr key={u.id}>
                            <td className="cell-strong">{u.first_name} {u.last_name}</td>
                            <td>
                              <span className={`matte-pill pill-${u.role}`}>
                                {ROLE_LABELS[u.role] || u.role}
                              </span>
                            </td>
                            <td className="cell-mono">{u.matricule || '—'}</td>
                            <td>{u.email}</td>
                            <td className="cell-muted">{u.birthdate}</td>
                            <td className="cell-muted">{u.adresse}</td>
                            <td className="cell-action">
                              <button
                                type="button"
                                className="icon-delete-btn"
                                disabled={u.id === currentUser.id}
                                onClick={() => handleDeleteUser(u.id)}
                                title={u.id === currentUser.id ? 'Compte actif' : 'Supprimer'}
                              >
                                <Trash2 size={15} />
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </>
          ) : (
            <>
              {showClassForm && (
                <form onSubmit={handleCreateClass} className="admin-drawer-card">
                  <div className="drawer-card-head">
                    <h3>Créer une classe</h3>
                    <button
                      type="button"
                      className="icon-ghost-btn"
                      onClick={() => setShowClassForm(false)}
                    >
                      <X size={16} />
                    </button>
                  </div>

                  <div className="admin-form-grid">
                    <div className="matte-field">
                      <label htmlFor="cls-year">Année</label>
                      <select
                        id="cls-year"
                        value={classYear}
                        onChange={(e) => setClassYear(Number(e.target.value))}
                      >
                        <option value={1}>1ère année</option>
                        <option value={2}>2ème année</option>
                        <option value={3}>3ème année</option>
                        <option value={4}>4ème année</option>
                        <option value={5}>5ème année</option>
                      </select>
                    </div>
                    <div className="matte-field">
                      <label htmlFor="cls-spec">Spécialité</label>
                      <select
                        id="cls-spec"
                        value={classSpecialite}
                        onChange={(e) => setClassSpecialite(e.target.value)}
                      >
                        <option value="ai_data">AI &amp; Data</option>
                        <option value="developement">Développement</option>
                        <option value="cybersecurity">Cybersécurité</option>
                      </select>
                    </div>
                    <div className="matte-field">
                      <label htmlFor="cls-group">Groupe</label>
                      <input
                        id="cls-group"
                        type="text"
                        required
                        value={classGroup}
                        onChange={(e) => setClassGroup(e.target.value)}
                        placeholder="G1"
                      />
                    </div>
                  </div>

                  <div className="admin-check-columns">
                    <div className="matte-field">
                      <label>Enseignants assignés ({selectedTeacherIds.length})</label>
                      <div className="matte-checklist">
                        {teacherUsers.length === 0 ? (
                          <span className="cell-muted">Aucun enseignant créé</span>
                        ) : (
                          teacherUsers.map((t) => (
                            <label key={t.id} className="matte-check-item">
                              <input
                                type="checkbox"
                                checked={selectedTeacherIds.includes(t.id)}
                                onChange={() => toggleId(setSelectedTeacherIds, t.id)}
                              />
                              <span>{t.first_name} {t.last_name}</span>
                              <small>{t.matricule || t.email}</small>
                            </label>
                          ))
                        )}
                      </div>
                    </div>

                    <div className="matte-field">
                      <label>Étudiants inscrits ({selectedStudentIds.length})</label>
                      <div className="matte-checklist">
                        {studentUsers.length === 0 ? (
                          <span className="cell-muted">Aucun étudiant créé</span>
                        ) : (
                          studentUsers.map((stu) => (
                            <label key={stu.id} className="matte-check-item">
                              <input
                                type="checkbox"
                                checked={selectedStudentIds.includes(stu.id)}
                                onChange={() => toggleId(setSelectedStudentIds, stu.id)}
                              />
                              <span>{stu.first_name} {stu.last_name}</span>
                              <small>{stu.matricule || stu.email}</small>
                            </label>
                          ))
                        )}
                      </div>
                    </div>
                  </div>

                  <div className="drawer-card-actions">
                    <button type="submit" className="matte-btn-primary" disabled={creatingClass}>
                      {creatingClass ? 'Création...' : 'Enregistrer la classe'}
                    </button>
                  </div>
                </form>
              )}

              <div className="admin-table-surface">
                {loading ? (
                  <p className="admin-empty-text">Chargement...</p>
                ) : classes.length === 0 ? (
                  <p className="admin-empty-text">Aucune classe configurée pour le moment.</p>
                ) : (
                  <div className="table-scroll">
                    <table className="matte-table">
                      <thead>
                        <tr>
                          <th>Année</th>
                          <th>Spécialité</th>
                          <th>Groupe</th>
                          <th>Enseignants assignés</th>
                          <th>Étudiants</th>
                          <th></th>
                        </tr>
                      </thead>
                      <tbody>
                        {classes.map((cls) => (
                          <React.Fragment key={cls.id}>
                            <tr>
                              <td className="cell-strong">
                                {cls.year === 1 ? '1ère année' : `${cls.year}ème année`}
                              </td>
                              <td>{SPECIALITE_LABELS[cls.specialite] || cls.specialite}</td>
                              <td><span className="matte-pill">{cls.group_name}</span></td>
                              <td>
                                <div className="inline-tags-row">
                                  {(cls.teacher_ids || []).length === 0 ? (
                                    <span className="cell-muted">Non assignée</span>
                                  ) : (
                                    cls.teacher_ids.map((tid) => {
                                      const u = userById[tid];
                                      return (
                                        <span key={tid} className="matte-pill pill-teacher">
                                          {u ? `${u.first_name} ${u.last_name}` : `#${tid}`}
                                        </span>
                                      );
                                    })
                                  )}
                                  <button
                                    type="button"
                                    className="matte-link-btn"
                                    onClick={() =>
                                      editingTeachersClassId === cls.id
                                        ? setEditingTeachersClassId(null)
                                        : openAssignTeachers(cls)
                                    }
                                  >
                                    {editingTeachersClassId === cls.id ? 'Annuler' : 'Assigner'}
                                  </button>
                                </div>
                              </td>
                              <td>
                                <div className="inline-tags-row">
                                  {cls.student_ids.length === 0 ? (
                                    <span className="cell-muted">Aucun</span>
                                  ) : (
                                    cls.student_ids.map((sid) => {
                                      const u = userById[sid];
                                      return (
                                        <span key={sid} className="matte-pill pill-student">
                                          {u ? `${u.first_name} ${u.last_name}` : `#${sid}`}
                                        </span>
                                      );
                                    })
                                  )}
                                  <button
                                    type="button"
                                    className="matte-link-btn"
                                    onClick={() =>
                                      editingStudentsClassId === cls.id
                                        ? setEditingStudentsClassId(null)
                                        : openAssignStudents(cls)
                                    }
                                  >
                                    {editingStudentsClassId === cls.id ? 'Annuler' : 'Assigner'}
                                  </button>
                                </div>
                              </td>
                              <td className="cell-action">
                                <button
                                  type="button"
                                  className="icon-delete-btn"
                                  onClick={() => handleDeleteClass(cls.id)}
                                  title="Supprimer la classe"
                                >
                                  <Trash2 size={15} />
                                </button>
                              </td>
                            </tr>
                            {editingTeachersClassId === cls.id && (
                              <tr className="inline-edit-row">
                                <td colSpan={6}>
                                  <div className="inline-assign-box">
                                    <span className="cell-muted">Enseignants pour {cls.label} :</span>
                                    <div className="inline-assign-checks">
                                      {teacherUsers.length === 0 ? (
                                        <span className="cell-muted">Aucun enseignant disponible</span>
                                      ) : (
                                        teacherUsers.map((t) => (
                                          <label key={t.id} className="inline-check-pill">
                                            <input
                                              type="checkbox"
                                              checked={editingTeacherIds.includes(t.id)}
                                              onChange={() => toggleId(setEditingTeacherIds, t.id)}
                                            />
                                            <span>{t.first_name} {t.last_name}</span>
                                          </label>
                                        ))
                                      )}
                                    </div>
                                    <button
                                      type="button"
                                      className="matte-btn-primary"
                                      onClick={() => handleSaveClassTeachers(cls.id)}
                                    >
                                      <Check size={14} /> Enregistrer
                                    </button>
                                  </div>
                                </td>
                              </tr>
                            )}
                            {editingStudentsClassId === cls.id && (
                              <tr className="inline-edit-row">
                                <td colSpan={6}>
                                  <div className="inline-assign-box">
                                    <span className="cell-muted">Étudiants pour {cls.label} :</span>
                                    <div className="inline-assign-checks">
                                      {studentUsers.length === 0 ? (
                                        <span className="cell-muted">Aucun étudiant disponible</span>
                                      ) : (
                                        studentUsers.map((stu) => (
                                          <label key={stu.id} className="inline-check-pill">
                                            <input
                                              type="checkbox"
                                              checked={editingStudentIds.includes(stu.id)}
                                              onChange={() => toggleId(setEditingStudentIds, stu.id)}
                                            />
                                            <span>{stu.first_name} {stu.last_name}</span>
                                          </label>
                                        ))
                                      )}
                                    </div>
                                    <button
                                      type="button"
                                      className="matte-btn-primary"
                                      onClick={() => handleSaveClassStudents(cls.id)}
                                    >
                                      <Check size={14} /> Enregistrer
                                    </button>
                                  </div>
                                </td>
                              </tr>
                            )}
                          </React.Fragment>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </main>
    </div>
  );
}
