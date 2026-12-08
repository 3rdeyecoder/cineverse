import type { ReactNode } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { Lock } from 'lucide-react'
import { useAuth } from '../lib/auth'
import { EmptyState, Skeleton } from './ui'

export function RequireAuth({ children, reason }: { children: ReactNode; reason: string }) {
  const { user, ready } = useAuth()
  const loc = useLocation()
  if (!ready) return <Skeleton className="h-64 w-full" />
  if (!user) {
    return (
      <EmptyState icon={<Lock className="h-6 w-6" />} title="Sign in to continue" body={reason}
        action={<div className="flex gap-3">
          <Link to="/login" state={{ from: loc.pathname }} className="btn-primary">Sign in</Link>
          <Link to="/register" state={{ from: loc.pathname }} className="btn-ghost">Create an account</Link>
        </div>} />
    )
  }
  return <>{children}</>
}
