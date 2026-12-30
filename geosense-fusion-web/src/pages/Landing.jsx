import React from 'react'
import { motion, useScroll, useTransform } from 'motion/react'
import { Activity, ArrowDown, ArrowRight, ArrowUpRight, Camera, RadioTower, Route, ScanLine, ShieldCheck, Waves } from 'lucide-react'
import { useRef } from 'react'
import RoadCanvas from '../components/RoadCanvas.jsx'
import SectionReveal from '../components/SectionReveal.jsx'

function Wordmark({ light = false }) {
  return <div className={`wordmark ${light ? 'wordmark-light' : ''}`}><span className="wordmark-symbol"><i /><i /><i /></span><span>geosense<span className="wordmark-thin">/fusion</span></span></div>
}

function StoryCard({ number, icon: Icon, title, description, detail }) {
  return (
    <div className="story-card">
      <div className="story-card-top"><span className="eyebrow">{number} / 03</span><span className="story-icon"><Icon size={18} strokeWidth={1.6} /></span></div>
      <h3>{title}</h3>
      <p>{description}</p>
      <div className="story-card-foot"><span>{detail}</span><ArrowUpRight size={17} /></div>
    </div>
  )
}

export default function Landing({ telemetry, onLaunch }) {
  const heroRef = useRef(null)
  const { scrollYProgress } = useScroll({ target: heroRef, offset: ['start start', 'end start'] })
  const heroY = useTransform(scrollYProgress, [0, 1], [0, 110])
  const heroOpacity = useTransform(scrollYProgress, [0, 0.85], [1, 0.28])

  return (
    <main className="landing-page">
      <div className="scroll-progress"><motion.div style={{ scaleX: scrollYProgress }} /></div>
      <nav className="site-nav">
        <a href="#top" aria-label="GeoSense Fusion home"><Wordmark /></a>
        <div className="nav-links"><a href="#platform">Platform</a><a href="#how-it-works">How it works</a><a href="#simulation">Simulation</a></div>
        <button className="nav-cta" onClick={onLaunch}>Open digital twin <ArrowUpRight size={15} /></button>
      </nav>

      <section className="hero-section" id="top" ref={heroRef}>
        <div className="hero-grid" />
        <motion.div className="hero-copy" style={{ y: heroY, opacity: heroOpacity }}>
          <div className="eyebrow hero-eyebrow"><span className="eyebrow-dot" /> SPATIAL INTELLIGENCE FOR CONNECTED ROADS</div>
          <h1>See the blockage<br /><em>before it happens.</em></h1>
          <p className="hero-intro">A living road environment that understands movement, anticipates wireless obstruction, and makes the next connection happen sooner.</p>
          <div className="hero-actions">
            <button className="button-primary" onClick={onLaunch}>Explore the digital twin <ArrowRight size={17} /></button>
            <a className="text-link" href="#how-it-works">Discover the approach <ArrowDown size={15} /></a>
          </div>
          <div className="hero-meta"><span><i className="meta-line" /> PROCEDURAL 3D ENVIRONMENT</span><span>NO DATASET REQUIRED</span></div>
        </motion.div>
        <motion.div className="hero-visual" initial={{ opacity: 0, scale: 0.94, y: 22 }} animate={{ opacity: 1, scale: 1, y: 0 }} transition={{ duration: 1, delay: 0.18, ease: [0.2, 0.8, 0.2, 1] }}>
          <div className="hero-scene-frame">
            <div className="scene-topline"><span><span className="live-dot" /> LIVE SCENE</span><span>URBAN / 01</span></div>
            <RoadCanvas telemetry={telemetry} cameraView="Overview" detections={true} showLabels={true} className="hero-canvas" />
            <div className="hero-scene-bottom"><div><span className="scene-small-label">DIRECT LINK</span><strong className={telemetry.blocked ? 'tone-amber' : 'tone-green'}>{telemetry.blocked ? 'AT RISK' : 'CONNECTED'}</strong></div><div><span className="scene-small-label">OBJECTS IN VIEW</span><strong>{telemetry.activeObjects.toString().padStart(2, '0')}</strong></div><div><span className="scene-small-label">PREDICTION</span><strong>{telemetry.currentRisk}%</strong></div></div>
          </div>
          <div className="floating-note floating-note-one"><span className="note-icon"><ScanLine size={16} /></span><span><b>Scene awareness</b><small>Objects tracked in 3D</small></span></div>
          <div className="floating-note floating-note-two"><span className="note-pulse" /><span><b>Proactive routing</b><small>Signal path adapts to motion</small></span></div>
        </motion.div>
        <a href="#platform" className="scroll-cue"><span className="scroll-cue-line" /> SCROLL TO EXPLORE</a>
      </section>

      <section className="intro-strip" id="platform">
        <SectionReveal className="intro-lead"><span className="eyebrow">A DIFFERENT WAY TO CONNECT</span><h2>Networks should move<br />at the speed of the street.</h2></SectionReveal>
        <SectionReveal className="intro-body" delay={0.12}><p>Vehicles do not wait for network conditions to change. GeoSense Fusion brings the road and the radio link into one shared view — so a potential obstruction becomes an opportunity to act, not an outage to explain.</p><div className="intro-stat-row"><div><strong>3D</strong><span>spatial scene</span></div><div><strong>0.5–2s</strong><span>prediction window</span></div><div><strong>LIVE</strong><span>route response</span></div></div></SectionReveal>
      </section>

      <section className="story-section" id="how-it-works">
        <SectionReveal className="section-heading"><span className="eyebrow">THE SYSTEM, IN THREE MOVEMENTS</span><h2>From what is moving<br />to what happens next.</h2></SectionReveal>
        <div className="story-grid">
          <SectionReveal delay={0.02}><StoryCard number="01" icon={Camera} title="Observe the street" description="A roadside viewpoint sees cars, buses, trucks and pedestrians as they enter the scene. Each actor has a position, direction and motion history." detail="DETECTION & TRACKING" /></SectionReveal>
          <SectionReveal delay={0.12}><StoryCard number="02" icon={Waves} title="Understand the link" description="The scene is evaluated against the direct line of sight. Moving objects become spatial evidence for a possible signal obstruction." detail="GEOMETRY & RISK" /></SectionReveal>
          <SectionReveal delay={0.22}><StoryCard number="03" icon={Route} title="Act before impact" description="Short-horizon motion forecasts reveal what may intersect the link. When risk rises, the system can select an alternative path." detail="PREDICTION & SWITCHING" /></SectionReveal>
        </div>
      </section>

      <section className="feature-band">
        <div className="feature-band-copy"><SectionReveal><span className="eyebrow">BUILT TO BE EXPLORED</span><h2>A road that behaves<br />like a living system.</h2><p>Change traffic density. Send a pedestrian across the road. Switch viewpoints. Watch the direct signal path respond as the scene evolves.</p><button className="button-light" onClick={onLaunch}>Enter the simulation <ArrowRight size={16} /></button></SectionReveal></div>
        <SectionReveal className="feature-band-points" delay={0.15}>
          <div className="feature-point"><span>01</span><div><b>Procedural traffic</b><p>Vehicles and pedestrians generated in real time.</p></div></div>
          <div className="feature-point"><span>02</span><div><b>Spatial overlays</b><p>Object IDs, bounding volumes and the link corridor.</p></div></div>
          <div className="feature-point"><span>03</span><div><b>Adaptive connectivity</b><p>Direct and alternate signal paths in one scene.</p></div></div>
        </SectionReveal>
        <div className="feature-ornament" aria-hidden="true"><div /><div /><div /><div /></div>
      </section>

      <section className="simulation-section" id="simulation">
        <SectionReveal className="section-heading section-heading-row"><div><span className="eyebrow">A CONTROL ROOM FOR THE ROAD</span><h2>Every object tells<br />part of the story.</h2></div><p>Move from the street-level view to an operator dashboard with telemetry, forecast windows and event context.</p></SectionReveal>
        <SectionReveal className="dashboard-preview" delay={0.12}>
          <div className="preview-sidebar"><Wordmark light /><div className="preview-nav-item active"><Activity size={15} /> Overview</div><div className="preview-nav-item"><ScanLine size={15} /> Scene analysis</div><div className="preview-nav-item"><RadioTower size={15} /> Link monitor</div><div className="preview-nav-item"><ShieldCheck size={15} /> Event log</div><div className="preview-side-foot">SYNTHETIC ENVIRONMENT<br />SESSION 001</div></div>
          <div className="preview-main"><div className="preview-head"><div><span className="eyebrow">LIVE OVERVIEW / URBAN 01</span><h3>Simulation control room</h3></div><span className="preview-badge"><span className="live-dot" /> RUNNING</span></div><div className="preview-content"><div className="preview-scene"><div className="preview-scene-art"><div className="preview-road" /><div className="preview-beam" /><div className="preview-car car-a" /><div className="preview-car car-b" /><div className="preview-car car-c" /><div className="preview-person person-a" /><div className="preview-person person-b" /><div className="preview-box box-a" /><div className="preview-box box-b" /></div><div className="preview-scene-foot"><span>3D SCENE / CAMERA OVERLAY</span><span>DETECTIONS ON</span></div></div><div className="preview-aside"><div className="preview-metric"><span>LINK QUALITY</span><strong>94<span>%</span></strong><small>Stable connection</small></div><div className="preview-metric"><span>OBJECT TRACKS</span><strong>12</strong><small>Across 4 classes</small></div><div className="preview-metric"><span>BLOCKAGE RISK</span><strong className="metric-risk">18<span>%</span></strong><small>Next 2 seconds</small></div></div></div><div className="preview-bottom"><div><span>FORECAST WINDOW</span><strong>0.5s&nbsp;&nbsp; 1.0s&nbsp;&nbsp; 2.0s</strong></div><div><span>SCENARIO</span><strong>COMMUTE / NORMAL FLOW</strong></div><div><span>ROUTING POLICY</span><strong>PROACTIVE</strong></div></div></div>
        </SectionReveal>
        <SectionReveal className="simulation-cta-row"><div><span className="eyebrow">YOUR SCENE IS READY</span><h3>Start with an empty road.<br />See where the next moment leads.</h3></div><button className="button-primary" onClick={onLaunch}>Launch GeoSense Fusion <ArrowUpRight size={17} /></button></SectionReveal>
      </section>

      <footer className="site-footer"><div><Wordmark /><p>Spatial intelligence for proactive wireless connectivity.</p></div><div className="footer-right"><span>PROCEDURAL DIGITAL TWIN</span><span>BUILT FOR EXPLORATION · 2026</span></div></footer>
    </main>
  )
}
