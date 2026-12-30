import React, { useEffect, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import { Html, Line, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'

function Building({ position, width, depth, height, tone = '#d7d5cc' }) {
  return (
    <group position={position}>
      <mesh position={[0, height / 2, 0]} castShadow receiveShadow>
        <boxGeometry args={[width, height, depth]} />
        <meshStandardMaterial color={tone} roughness={0.92} />
      </mesh>
      {Array.from({ length: Math.max(2, Math.floor(height / 1.6)) }).map((_, row) =>
        Array.from({ length: Math.max(2, Math.floor(width / 1.3)) }).map((__, col) => (
          <mesh key={`${row}-${col}`} position={[-width / 2 + 0.55 + col * 1.25, 0.8 + row * 1.45, depth / 2 + 0.012]}>
            <planeGeometry args={[0.48, 0.58]} />
            <meshStandardMaterial color="#94aaa8" emissive="#526f70" emissiveIntensity={0.08} roughness={0.5} />
          </mesh>
        )),
      )}
    </group>
  )
}

function Tree({ position, scale = 1 }) {
  return (
    <group position={position} scale={scale}>
      <mesh position={[0, 0.65, 0]} castShadow><cylinderGeometry args={[0.13, 0.18, 1.3, 7]} /><meshStandardMaterial color="#8d765f" /></mesh>
      <mesh position={[0, 1.75, 0]} castShadow><icosahedronGeometry args={[0.95, 1]} /><meshStandardMaterial color="#718878" roughness={1} /></mesh>
      <mesh position={[0.48, 1.45, 0.12]} castShadow><icosahedronGeometry args={[0.56, 1]} /><meshStandardMaterial color="#819583" roughness={1} /></mesh>
    </group>
  )
}

// Static geometry: memoized so the road, markings, buildings and trees are not
// re-reconciled on every animation frame.
const RoadEnvironment = React.memo(function RoadEnvironment() {
  return (
    <group>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.12, 0]} receiveShadow>
        <planeGeometry args={[64, 76]} /><meshStandardMaterial color="#d9d7cd" roughness={1} />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.035, 0]} receiveShadow>
        <planeGeometry args={[15.5, 72]} /><meshStandardMaterial color="#50565a" roughness={0.96} />
      </mesh>
      {[-7.95, 7.95].map((x) => (
        <mesh key={x} position={[x, 0.02, 0]} receiveShadow><boxGeometry args={[1.3, 0.16, 72]} /><meshStandardMaterial color="#bcb9ad" /></mesh>
      ))}
      {[-5.5, -3.3, -1.1, 1.1, 3.3, 5.5].map((x) => (
        <group key={x}>
          {Array.from({ length: 16 }).map((_, i) => (
            <mesh key={i} position={[x, 0.012, -33 + i * 4.4]}><boxGeometry args={[0.075, 0.018, 2.1]} /><meshStandardMaterial color="#e7e1d2" /></mesh>
          ))}
        </group>
      ))}
      {[-7.35, 7.35].map((x) => (
        <mesh key={x} position={[x, 0.05, 0]}><boxGeometry args={[0.09, 0.02, 72]} /><meshStandardMaterial color="#e9e4d8" /></mesh>
      ))}
      {/* Zebra crossing: pedestrians use this marked crossing at the LOS corridor. */}
      {Array.from({ length: 9 }).map((_, i) => (
        <mesh key={`crosswalk-${i}`} position={[-0.05, 0.025, -3.2 + i * 0.8]} receiveShadow>
          <boxGeometry args={[13.7, 0.025, 0.42]} />
          <meshStandardMaterial color="#e8e5dc" roughness={1} />
        </mesh>
      ))}
      <Building position={[-13.5, 0, -12]} width={8} depth={9} height={11} tone="#c7c8c0" />
      <Building position={[-14, 0, 5]} width={7} depth={10} height={15} tone="#d2cec2" />
      <Building position={[14, 0, -18]} width={8} depth={10} height={14} tone="#c6cbc4" />
      <Building position={[14, 0, 3]} width={7} depth={9} height={10} tone="#d6d1c6" />
      {[-22, -11, 10, 22].map((z, i) => <Tree key={`l-${z}`} position={[-10.1, 0, z]} scale={i % 2 ? 0.9 : 1.1} />)}
      {[-18, -3, 15].map((z) => <Tree key={`r-${z}`} position={[10.2, 0, z]} scale={0.88} />)}
      <mesh position={[0, -0.04, 0]}><boxGeometry args={[13, 0.1, 72]} /><meshStandardMaterial color="#50565a" /></mesh>
    </group>
  )
})

function CameraRig({ view }) {
  const { camera } = useThree()
  const target = useRef(new THREE.Vector3())
  useEffect(() => {
    const destination = view === 'Camera'
      ? new THREE.Vector3(-11.5, 5.4, 10.5)
      : view === 'Signal' ? new THREE.Vector3(0, 13.5, 8.5) : new THREE.Vector3(17, 15, 20)
    target.current.copy(destination)
    camera.position.copy(destination)
    camera.lookAt(view === 'Camera' ? new THREE.Vector3(0, 1.2, 0) : new THREE.Vector3(0, 1, 0))
  }, [camera, view])
  return null
}

const CameraTower = React.memo(function CameraTower() {
  return (
    <group position={[-9.4, 0, 4.5]}>
      <mesh position={[0, 2.7, 0]} castShadow><cylinderGeometry args={[0.1, 0.14, 5.4, 8]} /><meshStandardMaterial color="#737e7c" /></mesh>
      <mesh position={[0.18, 5.25, 0]} rotation={[0, -0.3, 0]} castShadow><boxGeometry args={[0.9, 0.42, 0.65]} /><meshStandardMaterial color="#333f42" /></mesh>
      <mesh position={[0.18, 5.25, 0.34]} rotation={[0, -0.3, 0]}><circleGeometry args={[0.13, 24]} /><meshStandardMaterial color="#8ca6a3" emissive="#799d9a" emissiveIntensity={0.35} /></mesh>
      <Html position={[0.8, 5.85, 0]} center distanceFactor={15}>
        <div className="scene-tag">CAM 01</div>
      </Html>
    </group>
  )
})

function Endpoint({ position, label, color = '#668f88', mastHeight = 3.2 }) {
  // `position` is the ground anchor (x, 0, z), never the antenna height.
  return (
    <group position={[position[0], 0, position[2]]}>
      <mesh position={[0, mastHeight / 2, 0]} castShadow>
        <cylinderGeometry args={[0.12, 0.17, mastHeight, 12]} />
        <meshStandardMaterial color="#697875" metalness={0.45} roughness={0.55} />
      </mesh>
      <mesh position={[0, mastHeight, 0]} castShadow>
        <sphereGeometry args={[0.34, 20, 20]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.24} metalness={0.22} />
      </mesh>
      <mesh position={[0, mastHeight, 0]} rotation={[0, 0, Math.PI / 2]}>
        <torusGeometry args={[0.52, 0.025, 8, 48]} />
        <meshBasicMaterial color={color} transparent opacity={0.55} />
      </mesh>
      <mesh position={[0, 0.08, 0]} receiveShadow>
        <cylinderGeometry args={[0.36, 0.42, 0.16, 16]} />
        <meshStandardMaterial color="#a6aaa2" roughness={0.8} />
      </mesh>
      <Html position={[0, mastHeight + 0.78, 0]} center distanceFactor={14}>
        <div className="scene-tag scene-tag-dark">{label}</div>
      </Html>
    </group>
  )
}

function Vehicle({ actor, showDetection }) {
  const group = useRef()
  const large = actor.type === 'bus' || actor.type === 'truck'
  const width = actor.width ?? (actor.type === 'bus' ? 1.88 : actor.type === 'truck' ? 1.86 : 1.55)
  const length = actor.length ?? (actor.type === 'bus' ? 5.5 : actor.type === 'truck' ? 4.8 : 3.8)
  const height = actor.height ?? (actor.type === 'bus' ? 2.35 : actor.type === 'truck' ? 2.05 : actor.type === 'suv' ? 1.65 : 1.42)
  const desired = useRef(new THREE.Vector3())
  useFrame((_, delta) => {
    if (group.current) {
      desired.current.set(actor.x, 0.12, actor.z)
      group.current.rotation.y = actor.dir > 0 ? 0 : Math.PI
      if (Math.abs(desired.current.z - group.current.position.z) > 30) group.current.position.copy(desired.current)
      else group.current.position.lerp(desired.current, 1 - Math.exp(-delta * 10))
    }
  })
  return (
    <group ref={group}>
      <mesh position={[0, height * 0.38, 0]} castShadow receiveShadow>
        <boxGeometry args={[width, height * 0.65, length]} /><meshStandardMaterial color={actor.color} roughness={0.47} metalness={0.15} />
      </mesh>
      <mesh position={[0, height * 0.81, -length * 0.07]} castShadow>
        <boxGeometry args={[width * 0.82, height * 0.48, length * 0.48]} /><meshStandardMaterial color={large ? '#aab5b0' : '#4f6368'} roughness={0.42} metalness={0.18} />
      </mesh>
      {[-1, 1].map((side) => [-1, 1].map((end) => (
        <mesh key={`${side}-${end}`} position={[side * (width / 2 + 0.015), 0.38, end * length * 0.31]} rotation={[0, 0, Math.PI / 2]} castShadow>
          <cylinderGeometry args={[0.31, 0.31, 0.18, 16]} /><meshStandardMaterial color="#292f31" roughness={0.9} />
        </mesh>
      )))}
      <mesh position={[0, height * 0.48, length / 2 + 0.012]}><boxGeometry args={[width * 0.56, 0.12, 0.035]} /><meshStandardMaterial color="#f2d6a0" emissive="#9c6d38" emissiveIntensity={0.22} /></mesh>
      {showDetection && (
        <>
          <mesh position={[0, height / 2 + 0.1, 0]}>
            <boxGeometry args={[width + 0.32, height + 0.28, length + 0.32]} />
            <meshBasicMaterial color={actor.risk > 0.68 ? '#c77e54' : '#6a9b91'} wireframe transparent opacity={0.72} />
          </mesh>
          <Html position={[0, height + 0.65, 0]} center distanceFactor={12}>
            <div className={`detection-label ${actor.risk > 0.68 ? 'is-risk' : ''}`}>
              <b>{actor.id}</b><span>{actor.type.toUpperCase()} · SIM TRACK</span>
            </div>
          </Html>
        </>
      )}
    </group>
  )
}

function Pedestrian({ actor, showDetection }) {
  const group = useRef()
  const desired = useRef(new THREE.Vector3())
  useFrame((state, delta) => {
    if (group.current) {
      desired.current.set(actor.x, 0.02, actor.z)
      if (Math.abs(desired.current.x - group.current.position.x) > 12) group.current.position.copy(desired.current)
      else group.current.position.lerp(desired.current, 1 - Math.exp(-delta * 10))
      group.current.rotation.y = actor.dir > 0 ? Math.PI / 2 : -Math.PI / 2
      group.current.position.y = 0.02 + Math.abs(Math.sin(state.clock.elapsedTime * 6 + actor.start)) * 0.035
    }
  })
  return (
    <group ref={group}>
      <mesh position={[0, 0.72, 0]} castShadow><capsuleGeometry args={[0.23, 0.68, 4, 8]} /><meshStandardMaterial color="#7f8e83" roughness={0.8} /></mesh>
      <mesh position={[0, 1.32, 0]} castShadow><sphereGeometry args={[0.19, 16, 16]} /><meshStandardMaterial color="#c99e7b" roughness={0.8} /></mesh>
      <mesh position={[-0.11, 0.16, 0]} rotation={[0, 0, 0.08]}><capsuleGeometry args={[0.085, 0.3, 3, 6]} /><meshStandardMaterial color="#454c4b" /></mesh>
      <mesh position={[0.11, 0.16, 0]}><capsuleGeometry args={[0.085, 0.3, 3, 6]} /><meshStandardMaterial color="#454c4b" /></mesh>
      {showDetection && <>
        <mesh position={[0, 0.78, 0]}><boxGeometry args={[0.75, 1.65, 0.62]} /><meshBasicMaterial color={actor.risk > 0.68 ? '#c77e54' : '#6a9b91'} wireframe transparent opacity={0.8} /></mesh>
        <Html position={[0, 1.9, 0]} center distanceFactor={12}><div className={`detection-label ${actor.risk > 0.68 ? 'is-risk' : ''}`}><b>{actor.id}</b><span>PEDESTRIAN · SIM TRACK</span></div></Html>
      </>}
    </group>
  )
}

function LinkSystem({ telemetry, showLabels }) {
  const blocked = telemetry.blocked
  const alternate = telemetry.shouldSwitch
  const directColor = blocked ? '#c77e54' : '#6f9b91'
  // Antenna coordinates are above the ground-mounted masts.
  const tx = [-9.2, 2.6, 0]
  const rx = [9.2, 2.6, 0]
  const relay = [8.05, 5.4, -8.5]
  return (
    <group>
      <Endpoint position={[-9.2, 0, 0]} label="TX · NODE A" color="#73958b" mastHeight={2.6} />
      <Endpoint position={[9.2, 0, 0]} label="RX · NODE B" color="#73958b" mastHeight={2.6} />
      <Endpoint position={[8.05, 0, -8.5]} label="RELAY" color="#71899a" mastHeight={5.4} />
      <Line points={[tx, rx]} color={directColor} lineWidth={blocked ? 2.4 : 3.4} transparent opacity={blocked ? 0.52 : 0.9} dashed={blocked} dashScale={2} />
      {alternate && <>
        <Line points={[tx, relay, rx]} color="#72968e" lineWidth={3.5} />
        <mesh position={[8.05, 5.75, -8.5]}><sphereGeometry args={[0.13, 16, 16]} /><meshBasicMaterial color="#a6bcb4" /></mesh>
      </>}
      {!alternate && <Line points={[tx, rx]} color="#a8c4b8" lineWidth={1} transparent opacity={0.3} />}
      {showLabels && <Html position={[0, 3.15, 0]} center distanceFactor={18}>
        <div className={`link-pill ${blocked ? 'warning' : alternate ? 'preemptive' : ''}`}>
          <span className="link-pill-dot" />
          {telemetry.preemptive ? 'PRE-EMPTIVE REROUTE' : alternate ? (blocked ? 'ALTERNATE ROUTE · LOS BLOCKED' : 'ALTERNATE ROUTE ACTIVE') : blocked ? 'DIRECT PATH OBSTRUCTED' : 'DIRECT LINK ACTIVE'}
        </div>
      </Html>}
    </group>
  )
}

export default function World({ telemetry, cameraView = 'Overview', detections = true, showLabels = true }) {
  const { actors } = telemetry
  return (
    <>
      <color attach="background" args={['#e8e8df']} />
      <fog attach="fog" args={['#e8e8df', 28, 78]} />
      <ambientLight intensity={0.95} />
      <directionalLight position={[-10, 18, 12]} intensity={2.1} castShadow shadow-mapSize-width={1024} shadow-mapSize-height={1024} />
      <directionalLight position={[12, 8, -12]} intensity={0.55} color="#c3d5d1" />
      <RoadEnvironment />
      <CameraTower />
      <LinkSystem telemetry={telemetry} showLabels={showLabels} />
      {actors.filter((a) => a.kind === 'vehicle').map((actor) => <Vehicle key={actor.id} actor={actor} showDetection={detections} />)}
      {actors.filter((a) => a.kind === 'pedestrian').map((actor) => <Pedestrian key={actor.id} actor={actor} showDetection={detections} />)}
      <CameraRig view={cameraView} />
      <OrbitControls makeDefault enableDamping dampingFactor={0.08} minDistance={10} maxDistance={42} maxPolarAngle={Math.PI / 2.05} target={[0, 1, 0]} />
    </>
  )
}
