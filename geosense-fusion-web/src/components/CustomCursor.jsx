import { useEffect } from 'react'
import { motion, useMotionValue, useSpring } from 'motion/react'

export default function CustomCursor() {
  const x = useMotionValue(-100)
  const y = useMotionValue(-100)
  const sx = useSpring(x, { stiffness: 260, damping: 25, mass: 0.28 })
  const sy = useSpring(y, { stiffness: 260, damping: 25, mass: 0.28 })

  useEffect(() => {
    const fine = window.matchMedia('(pointer: fine)').matches
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    if (!fine || reduce) return
    const move = (event) => { x.set(event.clientX); y.set(event.clientY) }
    window.addEventListener('pointermove', move, { passive: true })
    return () => window.removeEventListener('pointermove', move)
  }, [x, y])

  return (
    <>
      <motion.div className="cursor-core" style={{ x, y }} />
      <motion.div className="cursor-orbit" style={{ x: sx, y: sy }} />
    </>
  )
}
