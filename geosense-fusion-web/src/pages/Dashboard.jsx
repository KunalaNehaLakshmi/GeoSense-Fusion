import React, { useMemo, useState } from 'react'
import { motion } from 'motion/react'
import { Activity, ArrowLeft, ArrowUpRight, AudioWaveform, Camera, CircleHelp, Clock3, Layers3, Pause, Play, RadioTower, RotateCcw, ScanLine, Settings2, ShieldCheck, SlidersHorizontal, Waypoints, Zap } from 'lucide-react'
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import RoadCanvas from '../components/RoadCanvas.jsx'

function Wordmark({ light = false }) {
  return <div className={`wordmark ${light ? 'wordmark-light' : ''}`}><span className="wordmark-symbol"><i /><i /><i /></span><span>geosense<span className="wordmark-thin">/fusion</span></span></div>
}

function Metric({ label, value, suffix, caption, icon: Icon, tone = 'default' }) {
  return <div className={`metric-card ${tone}`}><div className="metric-card-head"><span>{label}</span><Icon size={16} strokeWidth={1.7} /></div><div className="metric-value">{value}<small>{suffix}</small></div><div className="metric-caption">{caption}</div></div>
}

function ControlToggle({ checked, onChange, title, description }) {
  return <button className={`setting-row ${checked ? 'checked' : ''}`} onClick={() => onChange(!checked)} aria-pressed={checked}><span className="setting-copy"><b>{title}</b><small>{description}</small></span><span className="toggle-switch"><i /></span></button>
}

export default function Dashboard({ sim, onBack }) {
  const { telemetry } = sim
  const [activeSection, setActiveSection] = useState('overview')
  const sectionTitle = { overview: 'Simulation overview', camera: 'Camera perspective', signal: 'Signal geometry', detections: 'Object detections', route: 'Route policy' }[activeSection]

  const navigateTo = (section) => {
    setActiveSection(section)
    if (section === 'camera') sim.setCameraView('Camera')
    if (section === 'signal') sim.setCameraView('Signal')
    if (section === 'detections') sim.setDetections(true)
    if (section === 'route') sim.setSwitching(true)
    const destinations = { overview: 'dashboard-overview', camera: 'scene-panel', signal: 'signal-panel', detections: 'scene-panel', route: 'controls-panel' }
    const target = document.getElementById(destinations[section])
    target?.scrollIntoView({ behavior: 'smooth', block: section === 'overview' ? 'start' : 'center' })
  }
  const chartData = useMemo(() => {
    return [
      { label: 'Now', observed: telemetry.currentRisk, forecast: telemetry.currentRisk },
      { label: '0.5s', observed: null, forecast: telemetry.forecast[0].risk },
      { label: '1.0s', observed: null, forecast: telemetry.forecast[1].risk },
      { label: '1.5s', observed: null, forecast: Math.round((telemetry.forecast[1].risk + telemetry.forecast[2].risk) / 2) },
      { label: '2.0s', observed: null, forecast: telemetry.forecast[2].risk },
    ]
  }, [telemetry])

  return (
    <main className="dashboard-page">
      <aside className="app-sidebar">
        <a href="#dashboard-overview" className="sidebar-brand" onClick={(event) => { event.preventDefault(); navigateTo('overview') }}><Wordmark light /></a>
        <div className="sidebar-section-label">WORKSPACE</div>
        <button className={`sidebar-link ${activeSection === 'overview' ? 'active' : ''}`} onClick={() => navigateTo('overview')}><Layers3 size={17} /> Simulation overview</button>
        <button className={`sidebar-link ${activeSection === 'camera' ? 'active' : ''}`} onClick={() => navigateTo('camera')}><Camera size={17} /> Camera perspective</button>
        <button className={`sidebar-link ${activeSection === 'signal' ? 'active' : ''}`} onClick={() => navigateTo('signal')}><RadioTower size={17} /> Signal geometry</button>
        <div className="sidebar-section-label sidebar-label-spaced">INTELLIGENCE</div>
        <button className={`sidebar-link ${activeSection === 'detections' ? 'active' : ''}`} onClick={() => navigateTo('detections')}><ScanLine size={17} /> Object detections</button>
        <button className={`sidebar-link ${activeSection === 'route' ? 'active' : ''}`} onClick={() => navigateTo('route')}><Waypoints size={17} /> Route policy</button>
        <div className="sidebar-spacer" />
        <div className="sidebar-status"><span className="live-dot" /><div><b>Simulation engine</b><small>Running locally</small></div><span className="status-check">✓</span></div>
        <button className="sidebar-back" onClick={onBack}><ArrowLeft size={16} /> Back to website</button>
      </aside>

      <div className="dashboard-main">
        <header className="dashboard-topbar">
          <div className="breadcrumb"><span>Workspace</span><span>/</span><b>{sectionTitle}</b></div>
          <div className="topbar-actions"><span className="synthetic-chip"><span /> SYNTHETIC DATA</span><button className="icon-button" title="Help"><CircleHelp size={18} /></button><div className="profile-dot">GF</div></div>
        </header>

        <div className="dashboard-content" id="dashboard-overview">
          <div className="dashboard-heading">
            <div><div className="eyebrow">DIGITAL TWIN / URBAN CORRIDOR 01</div><h1>Simulation overview</h1><p>Monitor movement, predict link obstruction and inspect route decisions in real time.</p></div>
            <div className="dashboard-heading-actions"><span className="session-id"><Clock3 size={14} /> SESSION 00{Math.floor(sim.clock % 99).toString().padStart(2, '0')}</span><button className="soft-button" onClick={sim.resetSimulation}><RotateCcw size={15} /> Reset simulation</button></div>
          </div>

          <section className="metrics-grid">
            <Metric label="LINK QUALITY" value={telemetry.linkQuality} suffix="%" caption={telemetry.blocked ? 'Degraded direct path' : 'Direct path available'} icon={AudioWaveform} tone={telemetry.blocked ? 'metric-amber' : 'metric-green'} />
            <Metric label="OBJECTS TRACKED" value={telemetry.activeObjects.toString().padStart(2, '0')} caption={`${telemetry.vehicles} vehicles · ${telemetry.pedestrians} pedestrians`} icon={ScanLine} />
            <Metric label="BLOCKAGE RISK" value={telemetry.currentRisk} suffix="%" caption={telemetry.preemptive && telemetry.nearestETA !== null ? `Predicted LOS entry in ${telemetry.nearestETA.toFixed(1)}s` : telemetry.blocked ? 'Direct-path obstruction confirmed' : 'Current geometric risk estimate'} icon={Activity} tone={telemetry.currentRisk > 65 ? 'metric-amber' : ''} />
            <Metric label="ROUTING MODE" value={telemetry.preemptive ? 'PRE' : telemetry.shouldSwitch ? 'ALT' : 'DIRECT'} caption={telemetry.preemptive ? 'Switched before predicted impact' : telemetry.shouldSwitch ? 'Alternative path maintained' : 'Primary path selected'} icon={Waypoints} tone="metric-blue" />
          </section>

          <section className="dashboard-workspace">
            <div className="scene-panel panel-card" id="scene-panel">
              <div className="panel-header scene-panel-header"><div><div className="panel-title-row"><h2>Live road environment</h2><span className="live-status"><i /> LIVE</span></div><p>Procedural 3D scene · simulated detections and kinematic forecast</p></div><div className="scene-header-actions"><div className="segmented-control"><button className={sim.cameraView === 'Overview' ? 'selected' : ''} onClick={() => sim.setCameraView('Overview')}>Overview</button><button className={sim.cameraView === 'Camera' ? 'selected' : ''} onClick={() => sim.setCameraView('Camera')}>Camera</button><button className={sim.cameraView === 'Signal' ? 'selected' : ''} onClick={() => sim.setCameraView('Signal')}>Signal</button></div><button className="icon-button" title="Scene settings"><Settings2 size={17} /></button></div></div>
              <div className="scene-toolbar"><div className="scene-legend"><span><i className="legend-dot dot-green" /> Clear link</span><span><i className="legend-dot dot-amber" /> Potential blockage</span><span><i className="legend-line" /> Alternate path</span></div><span className="scene-frame-label">CAM 01 · 30 FPS TARGET</span></div>
              <RoadCanvas telemetry={telemetry} cameraView={sim.cameraView} detections={sim.detections} showLabels={true} className="dashboard-canvas" />
              <div className="scene-footer"><div className="play-controls"><button className="play-button" onClick={() => sim.setRunning(!sim.running)}>{sim.running ? <Pause size={15} fill="currentColor" /> : <Play size={15} fill="currentColor" />}</button><span>{sim.running ? 'Simulation running' : 'Simulation paused'}</span><span className="time-readout">{(sim.clock % 600).toFixed(1)}s</span></div><div className="scene-footer-actions"><button onClick={() => sim.setDetections((v) => !v)} className={sim.detections ? 'active' : ''}><ScanLine size={14} /> Detection boxes</button><button onClick={() => sim.setSwitching((v) => !v)} className={sim.switching ? 'active' : ''}><Waypoints size={14} /> Auto route</button></div></div>
            </div>

            <aside className="insight-column">
              <div className="panel-card signal-card" id="signal-panel">
                <div className="panel-header"><div><h2>Link monitor</h2><p>Current connection state</p></div><span className={`signal-state ${telemetry.shouldSwitch ? 'state-alt' : telemetry.blocked ? 'state-warning' : ''}`}><i /> {telemetry.preemptive ? 'PRE-EMPTIVE' : telemetry.shouldSwitch ? 'REROUTED' : telemetry.blocked ? 'OBSTRUCTED' : 'STABLE'}</span></div>
                <div className="signal-route-visual"><div className="route-node"><span className="route-node-icon"><RadioTower size={17} /></span><b>TX</b><small>Node A</small></div><div className={`route-path ${telemetry.blocked ? 'path-warning' : ''}`}><i /><span>{telemetry.preemptive ? 'PRE-EMPTIVE ALT' : telemetry.shouldSwitch ? 'ALT PATH' : 'DIRECT LOS'}</span><i /></div><div className="route-node"><span className="route-node-icon"><Zap size={17} /></span><b>RX</b><small>Node B</small></div></div>
                <div className="signal-quality"><div><span>Estimated signal quality</span><b>{telemetry.linkQuality}%</b></div><div className="quality-track"><i style={{ width: `${telemetry.linkQuality}%` }} /></div></div>
                <div className="signal-detail-row"><span>Current route</span><b>{telemetry.preemptive ? 'Relay / switched early' : telemetry.shouldSwitch ? 'Relay / alternate' : 'Direct / primary'}</b></div>
                <div className="signal-detail-row"><span>Switching policy</span><b>{sim.switching ? 'Automatic' : 'Manual'}</b></div>
              </div>

              <div className="panel-card forecast-card" id="forecast-panel">
                <div className="panel-header"><div><h2>Blockage forecast</h2><p>Predicted obstruction · synthetic trajectory model</p></div><span className="forecast-range">0–2 SEC</span></div>
                <div className="forecast-chart"><ResponsiveContainer width="100%" height="100%"><AreaChart data={chartData} margin={{ top: 10, right: 4, left: -24, bottom: 0 }}><defs><linearGradient id="riskFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#c98d61" stopOpacity={0.22} /><stop offset="100%" stopColor="#c98d61" stopOpacity={0.01} /></linearGradient></defs><CartesianGrid stroke="#e8e5dd" vertical={false} strokeDasharray="3 4" /><XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: '#8b918e', fontSize: 10 }} /><YAxis domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fill: '#9a9c96', fontSize: 10 }} /><Tooltip contentStyle={{ border: '1px solid #e6e2d8', borderRadius: 10, boxShadow: '0 8px 26px #292c2012', fontSize: 11 }} formatter={(value) => [`${value}%`, 'Risk']} /><Area type="monotone" dataKey="forecast" stroke="#b77d53" strokeWidth={2.1} fill="url(#riskFill)" activeDot={{ r: 4, fill: '#b77d53', stroke: '#fff', strokeWidth: 2 }} /></AreaChart></ResponsiveContainer></div>
                <div className="forecast-foot"><span><i /> {telemetry.predictionSource} · simulation only</span><b>{Math.max(...telemetry.forecast.map((f) => f.risk))}% peak</b></div>
              </div>
            </aside>
          </section>

          <section className="lower-grid">
            <div className="panel-card controls-card" id="controls-panel"><div className="panel-header"><div><h2>Scenario controls</h2><p>Shape the road in real time</p></div><SlidersHorizontal size={17} className="muted-icon" /></div><div className="scenario-picker">{['Commute', 'Rush hour', 'School crossing', 'Freight corridor'].map((s) => <button key={s} onClick={() => sim.setPreset(s)} className={sim.scenario === s ? 'selected' : ''}>{s}</button>)}</div><div className="slider-row"><div><label>Traffic density</label><b>{sim.density} <small>vehicles</small></b></div><input type="range" min="2" max="7" value={sim.density} onChange={(e) => sim.setDensity(Number(e.target.value))} /></div><div className="slider-row"><div><label>Traffic speed</label><b>{sim.speed.toFixed(2)}×</b></div><input type="range" min="0.55" max="1.6" step="0.05" value={sim.speed} onChange={(e) => sim.setSpeed(Number(e.target.value))} /></div><div className="settings-list"><ControlToggle checked={sim.pedestriansEnabled} onChange={sim.setPedestriansEnabled} title="Pedestrian movement" description="Enable crossing actors" /><ControlToggle checked={sim.detections} onChange={sim.setDetections} title="Detection overlays" description="Show IDs and bounding volumes" /><ControlToggle checked={sim.switching} onChange={sim.setSwitching} title="Proactive route switching" description="Select alternate path when risk rises" /></div></div>

            <div className="panel-card event-card"><div className="panel-header"><div><h2>Scene events</h2><p>Recent interaction signals</p></div><span className="event-count">{sim.eventLog.length} ACTIVE</span></div>{sim.eventLog.length ? <div className="event-list">{sim.eventLog.map((event) => <div className="event-item" key={event.id}><span className={`event-marker ${event.level}`}><i /></span><div className="event-text"><b>{event.title}</b><p>{event.detail}</p></div><span className="event-time">{event.time}</span></div>)}</div> : <div className="empty-events"><span className="empty-icon"><ShieldCheck size={22} /></span><b>No immediate obstruction</b><p>The scene is clear. Forecast events appear before an actor reaches the signal corridor.</p></div>}<div className="event-card-foot"><span>Events are generated by the synthetic scene</span><ArrowUpRight size={14} /></div></div>
          </section>

          <footer className="dashboard-foot"><span>GEOSENSE / FUSION <i>·</i> DIGITAL TWIN BUILD 0.1</span><span><span className="footer-status-dot" /> ALL SYSTEMS NOMINAL</span></footer>
        </div>
      </div>
    </main>
  )
}
