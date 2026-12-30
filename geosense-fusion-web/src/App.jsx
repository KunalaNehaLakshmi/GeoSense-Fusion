import React, { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import LenisProvider from './components/LenisProvider.jsx'
import CustomCursor from './components/CustomCursor.jsx'
import { useSimulation } from './hooks/useSimulation.js'
import Landing from './pages/Landing.jsx'
import Dashboard from './pages/Dashboard.jsx'

export default function App() {
  const [page, setPage] = useState(window.location.pathname === '/dashboard' ? 'dashboard' : 'home')
  const sim = useSimulation()

  useEffect(() => {
    const onPop = () => setPage(window.location.pathname === '/dashboard' ? 'dashboard' : 'home')
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  const openDashboard = () => {
    window.history.pushState({}, '', '/dashboard')
    setPage('dashboard')
    window.scrollTo({ top: 0, behavior: 'instant' })
  }

  const openHome = () => {
    window.history.pushState({}, '', '/')
    setPage('home')
    window.scrollTo({ top: 0, behavior: 'instant' })
  }

  return (
    <>
      <LenisProvider />
      <CustomCursor />
      <AnimatePresence mode="wait">
        {page === 'dashboard' ? (
          <motion.div key="dashboard" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.42, ease: 'easeOut' }}>
            <Dashboard sim={sim} onBack={openHome} />
          </motion.div>
        ) : (
          <motion.div key="landing" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.35 }}>
            <Landing telemetry={sim.telemetry} onLaunch={openDashboard} />
          </motion.div>
        )}
      </AnimatePresence>
    </>
  )
}
