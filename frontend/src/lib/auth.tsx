import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { api, refreshSession, sessionUser, setAccessToken } from './api'
import type { Me } from './types'

interface AuthState {
  user: Me | null
  ready: boolean
  login: (email: string, password: string) => Promise<void>
  register: (email: string, password: string, displayName: string) => Promise<void>
  logout: () => Promise<void>
  setUser: (u: Me) => void
}

const Ctx = createContext<AuthState | null>(null)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<Me | null>(null)
  const [ready, setReady] = useState(false)
  const qc = useQueryClient()

  useEffect(() => {
    // restore a session from the HttpOnly refresh cookie on page load
    refreshSession().then((ok) => {
      if (ok) setUser(sessionUser as Me)
      setReady(true)
    })
  }, [])

  const accept = useCallback((body: { access_token: string; user: Me }) => {
    setAccessToken(body.access_token)
    setUser(body.user)
    qc.invalidateQueries()
  }, [qc])

  const login = useCallback(async (email: string, password: string) => {
    accept(await api('/auth/login', { method: 'POST', json: { email, password } }))
  }, [accept])

  const register = useCallback(async (email: string, password: string, display_name: string) => {
    accept(await api('/auth/register', { method: 'POST', json: { email, password, display_name } }))
  }, [accept])

  const logout = useCallback(async () => {
    try { await api('/auth/logout', { method: 'POST' }) } finally {
      setAccessToken(null)
      setUser(null)
      qc.clear()
    }
  }, [qc])

  const value = useMemo(() => ({ user, ready, login, register, logout, setUser }), [user, ready, login, register, logout])
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

export function useAuth() {
  const v = useContext(Ctx)
  if (!v) throw new Error('useAuth outside AuthProvider')
  return v
}
