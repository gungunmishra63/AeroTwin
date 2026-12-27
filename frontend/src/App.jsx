import { useEffect, useRef, useState } from "react";
import * as THREE from "three";

function BladeViewer({ time }) {
  const mountRef = useRef(null);
  useEffect(() => {
    const host = mountRef.current;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#08111f");
    const camera = new THREE.PerspectiveCamera(42, host.clientWidth / host.clientHeight, 0.1, 100);
    camera.position.set(3.2, 2.4, 4.5);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(host.clientWidth, host.clientHeight);
    host.appendChild(renderer.domElement);
    scene.add(new THREE.HemisphereLight(0xc8e6ff, 0x172338, 2.0));
    const key = new THREE.DirectionalLight(0xffffff, 2.5);
    key.position.set(3, 5, 4);
    scene.add(key);

    const lengthSegments = 48, chordSegments = 24;
    const positions = [], colors = [], indices = [];
    const color = new THREE.Color();
    for (let i = 0; i <= lengthSegments; i++) {
      const u = i / lengthSegments, chord = 0.58 * (1 - 0.55 * u) + 0.08, twist = 0.35 * u;
      for (let j = 0; j <= chordSegments; j++) {
        const v = j / chordSegments, localX = (v - 0.5) * chord;
        const thickness = 0.12 * Math.sin(Math.PI * v) * (1 - 0.35 * u);
        const x = localX * Math.cos(twist) - (u - 0.5) * 0.12 * Math.sin(twist);
        const z = localX * Math.sin(twist) + (u - 0.5) * 1.8;
        const y = thickness * Math.sin(Math.PI * v) + 0.04 * Math.sin(u * Math.PI);
        positions.push(x, y, z);
        const temperature = 300 + 45 * Math.sin(Math.PI * v) * Math.exp(-time * 0.7) * (0.5 + 0.5 * u);
        const normalized = THREE.MathUtils.clamp((temperature - 300) / 45, 0, 1);
        color.setHSL(0.62 - 0.62 * normalized, 0.9, 0.52);
        colors.push(color.r, color.g, color.b);
      }
    }
    for (let i = 0; i < lengthSegments; i++) for (let j = 0; j < chordSegments; j++) {
      const a = i * (chordSegments + 1) + j, b = a + chordSegments + 1;
      indices.push(a, b, a + 1, b, b + 1, a + 1);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const blade = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
      vertexColors: true, side: THREE.DoubleSide, roughness: 0.42, metalness: 0.25
    }));
    scene.add(blade);
    const grid = new THREE.GridHelper(4, 16, 0x29415d, 0x1b2b40);
    grid.position.y = -0.22;
    scene.add(grid);
    let frame;
    const animate = () => {
      frame = requestAnimationFrame(animate);
      blade.rotation.y = Math.sin(time * 0.04) * 0.04;
      renderer.render(scene, camera);
    };
    animate();
    const resize = () => {
      camera.aspect = host.clientWidth / host.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(host.clientWidth, host.clientHeight);
    };
    window.addEventListener("resize", resize);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", resize);
      geometry.dispose();
      blade.material.dispose();
      renderer.dispose();
      host.removeChild(renderer.domElement);
    };
  }, [time]);
  return <div className="viewer" ref={mountRef} />;
}

export default function App() {
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return undefined;
    const timer = window.setInterval(() => {
      setTime(current => {
        if (current >= 10) { setPlaying(false); return 0; }
        return Math.min(10, Number((current + 0.1).toFixed(1)));
      });
    }, 100);
    return () => window.clearInterval(timer);
  }, [playing]);
  return (
    <main className="shell">
      <header className="topbar">
        <div><div className="eyebrow">SCIENTIFIC MACHINE LEARNING</div><h1>AeroTwin</h1></div>
        <div className="status"><span /> PROTOTYPE VIEW</div>
      </header>
      <section className="intro">
        <div><p className="eyebrow">THERMAL DIGITAL TWIN</p><h2>Turbine blade temperature field</h2>
          <p className="muted">3D visualization scaffold for the upcoming Physics-Informed Neural Network output.</p></div>
        <div className="legend"><span className="cold" /> 300 K <span className="hot" /> 345 K</div>
      </section>
      <section className="panel">
        <div className="panel-head"><div><strong>Blade geometry</strong><p className="muted">Parametric demo mesh · illustrative scalar colors</p></div><span className="tag">3D VIEW</span></div>
        <BladeViewer time={time / 10} />
        <div className="controls">
          <label htmlFor="time">Time (seconds)</label>
          <input id="time" type="range" min="0" max="10" step="0.1" value={time} onChange={e => setTime(Number(e.target.value))} />
          <output>{time.toFixed(1)} s</output>
          <button type="button" onClick={() => setPlaying(value => !value)}>{playing ? "Pause" : "Play"}</button>
          <button type="button" onClick={() => { setTime(0); setPlaying(false); }}>Reset</button>
        </div>
      </section>
      <footer>Prototype only — displayed colors are illustrative, not measured or PINN-predicted turbine temperatures.</footer>
    </main>
  );
}
