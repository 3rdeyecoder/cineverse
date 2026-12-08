import { lazy, Suspense } from 'react'
import { Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { Skeleton } from './components/ui'
import Discover from './pages/Discover'
import MovieDetail from './pages/MovieDetail'
import ForYou from './pages/ForYou'
import { CollectionPage, CollectionsIndex } from './pages/Collections'
import { ForgotPassword, Login, NotFound, Profile, Register, ResetPassword, Watchlist } from './pages/Account'

// heavy, chart/graph-based pages are code-split
const MovieDna = lazy(() => import('./pages/MovieDna'))
const Insights = lazy(() => import('./pages/Insights'))
const Research = lazy(() => import('./pages/Research'))

export default function App() {
  return (
    <Suspense fallback={<Skeleton className="m-10 h-96" />}>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Discover />} />
          <Route path="movie/:id" element={<MovieDetail />} />
          <Route path="dna" element={<MovieDna />} />
          <Route path="for-you" element={<ForYou />} />
          <Route path="collections" element={<CollectionsIndex />} />
          <Route path="collections/:slug" element={<CollectionPage />} />
          <Route path="insights" element={<Insights />} />
          <Route path="research" element={<Research />} />
          <Route path="watchlist" element={<Watchlist />} />
          <Route path="profile" element={<Profile />} />
          <Route path="login" element={<Login />} />
          <Route path="register" element={<Register />} />
          <Route path="forgot-password" element={<ForgotPassword />} />
          <Route path="reset-password" element={<ResetPassword />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </Suspense>
  )
}
