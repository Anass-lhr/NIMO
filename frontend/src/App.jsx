import React, { useEffect, useState } from 'react';
import AuthGate from './AuthGate';
import AdminPanel from './AdminPanel';
import StudentWorkspace from './StudentWorkspace';
import TeacherWorkspace from './TeacherWorkspace';

export default function App() {
  const [currentUser, setCurrentUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [activeTab, setActiveTab] = useState('board'); // 'board' | 'users'

  useEffect(() => {
    fetch('/api/auth/me', { credentials: 'same-origin' })
      .then((res) => (res.ok ? res.json() : null))
      .then((user) => {
        setCurrentUser(user);
        if (user?.role === 'administrator') {
          setActiveTab('users');
        }
        setAuthLoading(false);
      })
      .catch(() => {
        setCurrentUser(null);
        setAuthLoading(false);
      });
  }, []);

  const handleLogout = async () => {
    await fetch('/api/auth/logout', {
      method: 'POST',
      credentials: 'same-origin',
    }).catch(() => {});
    setCurrentUser(null);
    setActiveTab('board');
  };

  if (authLoading) {
    return (
      <div className="auth-screen">
        <div className="auth-minimal" style={{ textAlign: 'center', alignItems: 'center' }}>
          <span className="auth-brand-wordmark">nimo</span>
          <p className="auth-notice">Vérification de la session...</p>
        </div>
      </div>
    );
  }

  if (!currentUser) {
    return (
      <AuthGate
        onAuthenticated={(user) => {
          setCurrentUser(user);
          setActiveTab(user.role === 'administrator' ? 'users' : 'board');
        }}
      />
    );
  }

  if (currentUser.role === 'administrator' && activeTab !== 'board') {
    return (
      <AdminPanel
        currentUser={currentUser}
        onLogout={handleLogout}
        onOpenSeances={() => setActiveTab('board')}
      />
    );
  }

  if (currentUser.role === 'student') {
    return (
      <StudentWorkspace
        currentUser={currentUser}
        onLogout={handleLogout}
      />
    );
  }

  return (
    <TeacherWorkspace
      currentUser={currentUser}
      onLogout={handleLogout}
      onOpenAdmin={currentUser.role === 'administrator' ? () => setActiveTab('users') : null}
    />
  );
}
