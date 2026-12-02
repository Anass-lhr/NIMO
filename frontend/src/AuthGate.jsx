import React, { useState } from 'react';
import { Eye, EyeOff } from 'lucide-react';

export default function AuthGate({ onAuthenticated }) {
  const [identifier, setIdentifier] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [authError, setAuthError] = useState(null);

  const handleLogin = async (e) => {
    e.preventDefault();
    setSubmitting(true);
    setAuthError(null);
    try {
      const res = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ identifier, password }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || 'Identifiants invalides');
      }
      onAuthenticated(data.user);
    } catch (err) {
      setAuthError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="auth-screen">
      <div className="auth-minimal">
        <div className="auth-logo-row">
          <svg
            className="auth-brand-icon"
            viewBox="0 0 32 32"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
            aria-hidden="true"
          >
            <rect x="3" y="5" width="26" height="18" rx="4" stroke="#5b84f8" strokeWidth="2.4" />
            <path d="M9 12.5H17M9 16.5H23" stroke="#5b84f8" strokeWidth="2.2" strokeLinecap="round" />
            <path d="M12 26.5H20" stroke="#5b84f8" strokeWidth="2.4" strokeLinecap="round" />
          </svg>
          <span className="auth-brand-wordmark">nimo</span>
        </div>

        {authError && (
          <div className="auth-error-pill" role="alert">
            {authError}
          </div>
        )}

        <form onSubmit={handleLogin} className="auth-minimal-form">
          <div className="pill-input-wrap">
            <input
              id="login-identifier"
              type="text"
              className="pill-input"
              required
              autoComplete="username"
              aria-label="Adresse e-mail ou Matricule"
              placeholder="Adresse e-mail / Matricule"
              value={identifier}
              onChange={(e) => setIdentifier(e.target.value)}
            />
          </div>

          <div className="pill-input-wrap">
            <input
              id="login-password"
              type={showPassword ? 'text' : 'password'}
              className="pill-input pill-input-password"
              required
              autoComplete="current-password"
              aria-label="Mot de passe"
              placeholder="Mot de passe"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
            <button
              type="button"
              className="pill-eye-btn"
              onClick={() => setShowPassword((prev) => !prev)}
              aria-label={showPassword ? 'Masquer le mot de passe' : 'Afficher le mot de passe'}
            >
              {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
            </button>
          </div>

          <p className="auth-notice">
            L&apos;accès est réservé aux comptes créés par l&apos;administration.
          </p>

          <button type="submit" className="pill-submit-btn" disabled={submitting}>
            {submitting ? 'Connexion...' : 'Se connecter'}
          </button>
        </form>
      </div>

      <footer className="auth-footer">
        NIMO &middot; Assistant Pédagogique Intelligent
      </footer>
    </div>
  );
}
