import React, { Suspense } from 'react'
import { Canvas } from '@react-three/fiber'
import { PerformanceMonitor } from '@react-three/drei'
import World from '../simulation/World.jsx'

export default function RoadCanvas({ telemetry, cameraView = 'Overview', detections = true, showLabels = true, className = '' }) {
  return (
    <div className={`road-canvas ${className}`}>
      <Canvas
        camera={{ position: [17, 15, 20], fov: 38, near: 0.1, far: 120 }}
        dpr={[1, 1.6]}
        shadows
        fallback={<div className="webgl-fallback">This scene needs WebGL enabled in your browser.</div>}
        gl={{ antialias: true, alpha: false, powerPreference: 'high-performance' }}
      >
        <PerformanceMonitor />
        <Suspense fallback={null}>
          <World telemetry={telemetry} cameraView={cameraView} detections={detections} showLabels={showLabels} />
        </Suspense>
      </Canvas>
      <div className="canvas-credit">PROCEDURAL ENVIRONMENT <span>·</span> LIVE SIMULATION</div>
    </div>
  )
}
