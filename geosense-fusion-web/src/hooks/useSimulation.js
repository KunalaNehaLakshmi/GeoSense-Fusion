import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

// Road coordinates: x = across lanes, z = traffic direction, y = height.
// The wireless link runs across the road along x at z = 0.
const LINK = {
  xMin: -9.2,
  xMax: 9.2,
  z: 0,
  beamHalfDepth: 0.95,
  beamHeight: 2.6,
  beamHalfHeight: 1.35,
}

const BASE_VEHICLES = [
  { id: 'V-014', type: 'sedan', lane: -6.6, start: -25, speed: 5.1, dir: 1, color: '#d2a46b', width: 1.55, length: 3.8, height: 1.42 },
  { id: 'V-021', type: 'suv', lane: -4.4, start: -8, speed: 4.3, dir: 1, color: '#687e8e', width: 1.65, length: 4.1, height: 1.65 },
  { id: 'V-032', type: 'bus', lane: -2.2, start: 18, speed: 3.3, dir: -1, color: '#c27e58', width: 1.88, length: 5.5, height: 2.35 },
  { id: 'V-044', type: 'sedan', lane: 0, start: 9, speed: 5.8, dir: -1, color: '#8a9b85', width: 1.55, length: 3.8, height: 1.42 },
  { id: 'V-052', type: 'truck', lane: 2.2, start: 27, speed: 3.8, dir: -1, color: '#a6a39a', width: 1.86, length: 4.8, height: 2.05 },
  { id: 'V-067', type: 'suv', lane: 4.4, start: -29, speed: 4.8, dir: 1, color: '#a0b0b7', width: 1.65, length: 4.1, height: 1.65 },
  { id: 'V-073', type: 'sedan', lane: 6.6, start: -12, speed: 4.2, dir: 1, color: '#c1a17d', width: 1.55, length: 3.8, height: 1.42 },
]

const BASE_PEDESTRIANS = [
  { id: 'P-003', start: -12, z: -0.78, speed: 1.25, dir: 1, width: 0.48, height: 1.72 },
  { id: 'P-008', start: 12, z: 0.78, speed: 1.05, dir: -1, width: 0.48, height: 1.72 },
]

const wrap = (value, min, max) => {
  const span = max - min
  return ((((value - min) % span) + span) % span) + min
}

// Distance a vehicle still needs to bring itself to a stop short of the crossing.
const vehicleBrakingDistance = (vehicle) => vehicle.length / 2 + 1.15

function makeActors(density, pedestriansEnabled) {
  return [
    ...BASE_VEHICLES.slice(0, density).map((vehicle) => ({
      ...vehicle,
      kind: 'vehicle',
      x: vehicle.lane,
      z: vehicle.start,
      waitingForPedestrian: false,
    })),
    ...(pedestriansEnabled ? BASE_PEDESTRIANS.map((person) => ({
      ...person,
      kind: 'pedestrian',
      x: person.start,
      waitingForPedestrian: false,
    })) : []),
  ]
}

function isInLinkVolume(actor) {
  const withinX = actor.x + (actor.width ?? 0.25) / 2 >= LINK.xMin && actor.x - (actor.width ?? 0.25) / 2 <= LINK.xMax
  const withinZ = Math.abs(actor.z - LINK.z) <= (actor.kind === 'vehicle' ? actor.length / 2 : 0.24) + LINK.beamHalfDepth
  const reachesBeamHeight = (actor.height ?? 1.7) >= LINK.beamHeight - LINK.beamHalfHeight
  return withinX && withinZ && reachesBeamHeight
}

function clearanceToLink(actor) {
  const halfWidth = (actor.width ?? 0.25) / 2
  const xClearance = actor.x < LINK.xMin - halfWidth
    ? LINK.xMin - (actor.x + halfWidth)
    : actor.x > LINK.xMax + halfWidth
      ? actor.x - (LINK.xMax + halfWidth)
      : 0
  const zExtent = actor.kind === 'vehicle' ? actor.length / 2 : 0.24
  const zClearance = Math.max(0, Math.abs(actor.z - LINK.z) - zExtent - LINK.beamHalfDepth)
  return Math.hypot(xClearance, zClearance)
}

function timeToLink(actor, speedMultiplier) {
  const velocity = actor.speed * speedMultiplier
  if (actor.kind === 'vehicle') {
    // A vehicle only approaches the crossing if its velocity points toward z=0.
    if (isInLinkVolume(actor)) return 0
    if (actor.z * actor.dir < 0) {
      const clearance = Math.max(0, Math.abs(actor.z) - actor.length / 2 - LINK.beamHalfDepth)
      return clearance / velocity
    }
    return Infinity
  }

  const halfWidth = actor.width / 2
  if (actor.dir > 0) {
    if (actor.x >= LINK.xMin - halfWidth) return actor.x <= LINK.xMax + halfWidth ? 0 : Infinity
    return (LINK.xMin - halfWidth - actor.x) / velocity
  }
  if (actor.x <= LINK.xMax + halfWidth) {
    return actor.x >= LINK.xMin - halfWidth ? 0 : Infinity
  }
  return (actor.x - LINK.xMax - halfWidth) / velocity
}

function predictedActor(actor, seconds, speedMultiplier) {
  if (actor.kind === 'vehicle') {
    return { ...actor, z: wrap(actor.z + actor.dir * actor.speed * speedMultiplier * seconds, -34, 34) }
  }
  let x = actor.x + actor.dir * actor.speed * speedMultiplier * seconds
  if (x > 12) x = 24 - x
  if (x < -12) x = -24 - x
  return { ...actor, x }
}

function proximityRisk(actor) {
  if (isInLinkVolume(actor)) return 1
  const distance = clearanceToLink(actor)
  return Math.exp(-(distance * distance) / (2 * 2.4 * 2.4)) * 0.92
}

function updateActors(previousActors, dt, speedMultiplier) {
  const pedestrians = previousActors.filter((actor) => actor.kind === 'pedestrian')
  const vehicles = previousActors.filter((actor) => actor.kind === 'vehicle')

  // Pedestrians yield only to a vehicle that is already inside its own braking
  // zone in the lane they are about to enter. Vehicles further out brake for the
  // pedestrian instead, so waiting for them too would deadlock both actors.
  const movedPedestrians = pedestrians.map((person) => {
    let proposedX = person.x + person.dir * person.speed * speedMultiplier * dt
    let dir = person.dir
    if (proposedX >= 12) { proposedX = 12; dir = -1 }
    if (proposedX <= -12) { proposedX = -12; dir = 1 }

    const blockedByImminentVehicle = vehicles.some((vehicle) => {
      const sameLane = Math.abs(proposedX - vehicle.x) <= vehicle.width / 2 + person.width / 2 + 0.22
      const approachDistance = (person.z - vehicle.z) * vehicle.dir
      const imminent = approachDistance >= 0 && approachDistance < vehicleBrakingDistance(vehicle)
      return sameLane && imminent
    })

    return {
      ...person,
      x: blockedByImminentVehicle ? person.x : proposedX,
      dir,
      waitingForVehicle: blockedByImminentVehicle,
    }
  })

  const movedVehicles = vehicles.map((vehicle) => {
    const proposedZ = wrap(vehicle.z + vehicle.dir * vehicle.speed * speedMultiplier * dt, -34, 34)
    const stopForPedestrian = movedPedestrians.some((person) => {
      const sameLane = Math.abs(person.x - vehicle.x) <= vehicle.width / 2 + person.width / 2 + 0.22
      const onCrossing = Math.abs(person.z) <= 1.15
      const approachDistance = (person.z - vehicle.z) * vehicle.dir
      const safeStoppingDistance = vehicleBrakingDistance(vehicle)
      const approaching = approachDistance >= safeStoppingDistance && approachDistance <= 8.5
      return sameLane && onCrossing && approaching
    })

    return {
      ...vehicle,
      z: stopForPedestrian ? vehicle.z : proposedZ,
      waitingForPedestrian: stopForPedestrian,
    }
  })

  // Safety guard: keep same-direction vehicles in a lane from overlapping.
  // Current presets use one actor per lane, but this also protects future denser presets.
  for (let i = 0; i < movedVehicles.length; i += 1) {
    const vehicle = movedVehicles[i]
    const leader = movedVehicles.find((candidate) => candidate.id !== vehicle.id && candidate.dir === vehicle.dir && Math.abs(candidate.lane - vehicle.lane) < 0.15 && (candidate.z - vehicle.z) * vehicle.dir > 0)
    if (leader) {
      const gap = (leader.z - vehicle.z) * vehicle.dir
      const safeGap = (leader.length + vehicle.length) / 2 + 1.8
      if (gap < safeGap) vehicle.z = wrap(leader.z - vehicle.dir * safeGap, -34, 34)
    }
  }

  return [...movedVehicles, ...movedPedestrians]
}

export function useSimulation() {
  const [clock, setClock] = useState(0)
  const clockRef = useRef(0)
  const [running, setRunning] = useState(true)
  const [density, setDensity] = useState(5)
  const [speed, setSpeed] = useState(1)
  const speedRef = useRef(1)
  const [pedestriansEnabled, setPedestriansEnabled] = useState(true)
  const [scenario, setScenario] = useState('Commute')
  const [cameraView, setCameraView] = useState('Overview')
  const [detections, setDetections] = useState(true)
  const [switching, setSwitching] = useState(true)
  const runtimeRef = useRef(makeActors(5, true))
  const [actors, setActors] = useState(runtimeRef.current)

  useEffect(() => { speedRef.current = speed }, [speed])

  useEffect(() => {
    runtimeRef.current = makeActors(density, pedestriansEnabled)
    setActors(runtimeRef.current)
  }, [density, pedestriansEnabled])

  useEffect(() => {
    let raf
    let previous = performance.now()
    const tick = (now) => {
      const dt = Math.min((now - previous) / 1000, 0.05)
      previous = now
      if (running && dt > 0) {
        // Advance by the real elapsed time every frame so actor positions move
        // smoothly instead of stepping in fixed increments.
        runtimeRef.current = updateActors(runtimeRef.current, dt, speedRef.current)
        clockRef.current += dt * speedRef.current
        setClock(clockRef.current)
        setActors(runtimeRef.current.map((actor) => ({ ...actor })))
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [running])

  const telemetry = useMemo(() => {
    const evaluated = actors.map((actor) => {
      const currentRisk = proximityRisk(actor)
      const eta = timeToLink(actor, speed)
      const future = [0.5, 1, 2].map((horizon) => {
        const futureActor = predictedActor(actor, horizon, speed)
        return Math.round(proximityRisk(futureActor) * 100)
      })
      return { ...actor, risk: currentRisk, future, eta }
    })

    const blockedActors = evaluated.filter(isInLinkVolume)
    const blocked = blockedActors.length > 0
    const forecast = [0.5, 1, 2].map((horizon, index) => ({
      horizon: `${horizon.toFixed(1)}s`,
      risk: Math.max(3, ...evaluated.map((actor) => actor.future[index])),
    }))
    const predictedActors = evaluated
      .filter((actor) => Number.isFinite(actor.eta) && actor.eta > 0.18 && actor.eta <= 2.4)
      .sort((a, b) => a.eta - b.eta)
    const nearestETA = predictedActors[0]?.eta ?? Infinity
    const peakForecast = Math.max(...forecast.map((item) => item.risk))
    const predictiveWarning = nearestETA <= 2.4 && peakForecast >= 42
    const shouldSwitch = switching && (blocked || predictiveWarning)
    const preemptive = shouldSwitch && !blocked
    const currentRisk = Math.round(Math.max(0.03, ...evaluated.map((actor) => actor.risk)) * 100)

    return {
      actors: evaluated,
      blocked,
      blockedActors,
      shouldSwitch,
      preemptive,
      nearestETA: Number.isFinite(nearestETA) ? nearestETA : null,
      currentRisk,
      forecast,
      activeObjects: evaluated.length,
      vehicles: evaluated.filter((actor) => actor.kind === 'vehicle').length,
      pedestrians: evaluated.filter((actor) => actor.kind === 'pedestrian').length,
      linkQuality: Math.max(18, Math.round(98 - currentRisk * 0.52 - (blocked ? 18 : 0))),
      mode: shouldSwitch ? (blocked ? 'Alternate path · LOS blocked' : 'Pre-emptive alternate') : 'Direct path',
      stage: blocked ? 'OBSTRUCTION CONFIRMED' : preemptive ? 'REROUTED BEFORE BLOCKAGE' : 'DIRECT LINK ACTIVE',
      predictionSource: 'Kinematic scene forecast',
    }
  }, [actors, speed, switching])

  const eventLog = useMemo(() => {
    if (telemetry.blocked) {
      return telemetry.blockedActors.slice(0, 3).map((actor, index) => ({
        id: `blocked-${actor.id}-${index}`,
        time: `${(clock % 60).toFixed(1)}s`,
        title: `${actor.id} · direct-path obstruction confirmed`,
        detail: 'Geometric intersection detected in the current scene',
        level: 'high',
      }))
    }
    return telemetry.actors
      .filter((actor) => Number.isFinite(actor.eta) && actor.eta > 0.18 && actor.eta <= 2.4)
      .sort((a, b) => a.eta - b.eta)
      .slice(0, 3)
      .map((actor, index) => ({
        id: `forecast-${actor.id}-${index}`,
        time: `${(clock % 60).toFixed(1)}s`,
        title: `${actor.id} · predicted to intersect LOS`,
        detail: `Estimated arrival ${actor.eta.toFixed(1)}s · route policy can switch before impact`,
        level: 'medium',
      }))
  }, [telemetry, clock])

  const setPreset = useCallback((name) => {
    setScenario(name)
    if (name === 'Rush hour') { setDensity(7); setPedestriansEnabled(true); setSpeed(1.18) }
    if (name === 'School crossing') { setDensity(3); setPedestriansEnabled(true); setSpeed(0.82) }
    if (name === 'Freight corridor') { setDensity(5); setPedestriansEnabled(false); setSpeed(0.9) }
    if (name === 'Commute') { setDensity(5); setPedestriansEnabled(true); setSpeed(1) }
  }, [])

  const resetSimulation = useCallback(() => {
    clockRef.current = 0
    setClock(0)
    runtimeRef.current = makeActors(density, pedestriansEnabled)
    setActors(runtimeRef.current)
    setRunning(true)
    setCameraView('Overview')
    setSpeed(1)
    setPreset('Commute')
  }, [density, pedestriansEnabled, setPreset])

  return {
    clock, running, setRunning, density, setDensity, speed, setSpeed,
    pedestriansEnabled, setPedestriansEnabled, scenario, setPreset,
    cameraView, setCameraView, detections, setDetections,
    switching, setSwitching, telemetry, eventLog, resetSimulation,
  }
}
