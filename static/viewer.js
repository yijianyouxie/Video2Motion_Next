import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const THEME = {
  light: { bg: 0xe8ecf1, gridMinor: 0x97a1af, gridMajor: 0x6f7a8a, axisX: 0xb46874, axisZ: 0x6c93bd, ground: 0xdfe4ea },
  dark:  { bg: 0x1e232b, gridMinor: 0x6b7688, gridMajor: 0x9aa7ba, axisX: 0x99515b, axisZ: 0x4c759c, ground: 0x21262e },
};
// 网格参数（参考 toyxyz_RGBMocap/mocap/viewport.py）：20m 跨度 / 0.25m 单元格 / 每 1m 主线
const GRID_HALF = 10;
const GRID_SPACING = 0.25;
const GRID_MAJOR_EVERY = 4;
const isDark = () => document.documentElement.dataset.theme === 'dark';

function disposeObject(obj) {
  obj.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (!o.material) return;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    for (const m of mats) {
      for (const k in m) {
        const v = m[k];
        if (v && v.isTexture) v.dispose();
      }
      if (m.map) m.map.dispose();
      m.dispose();
    }
  });
}

export class ModelViewer {
  constructor(canvas, { onStateChange } = {}) {
    this.canvas = canvas;
    this.onStateChange = onStateChange || (() => {});
    this.state = {
      loading: false, ready: false, error: null, playing: false,
      frame: 0, frameCount: 0, fps: 30, loop: true, speed: 1, follow: false,
    };
    this.scene = null;
    this.camera = null;
    this.controls = null;
    this.renderer = null;
    this.mixer = null;
    this.action = null;
    this.clip = null;
    this.model = null;
    this._skinned = null;
    this._rootBone = null;
    this._lastRoot = null;
    this._fixedTarget = new THREE.Vector3();
    this._fitDistance = 0;
    this._raf = null;
    this._observer = null;

    try {
      this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    } catch (e) {
      this.state.error = 'WebGL 不可用: ' + e;
      this._emit();
      return;
    }
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    const palette = isDark() ? THEME.dark : THEME.light;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(palette.bg);
    this.scene = scene;

    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 200);
    this.camera.position.set(2.5, 2.0, 3.5);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.target.set(0, 1.1, 0);
    this.controls.update();
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    this.hemiLight = new THREE.HemisphereLight(0xffffff, 0x666677, 1.4);
    scene.add(this.hemiLight);
    const key = new THREE.DirectionalLight(0xffffff, 2.2);
    key.position.set(3, 6, 4);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.near = 0.1;
    key.shadow.camera.far = 30;
    this.keyLight = key;
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xffffff, 0.8);
    fill.position.set(-4, 3, -2);
    this.fillLight = fill;
    scene.add(fill);
    const rim = new THREE.DirectionalLight(0xffffff, 0);
    rim.position.set(0, 4, -5);
    this.rimLight = rim;
    scene.add(rim);

    this.ground = new THREE.Mesh(
      new THREE.PlaneGeometry(20, 20),
      new THREE.MeshStandardMaterial({ color: palette.ground, roughness: 1, metalness: 0 })
    );
    this.ground.rotation.x = -Math.PI / 2;
    this.ground.receiveShadow = true;
    scene.add(this.ground);
    // 网格：20m 跨度、0.25m 单元格、每 1m 一条主线（参考 toyxyz_RGBMocap viewport）
    const minorPts = [], majorPts = [];
    const steps = Math.round(GRID_HALF / GRID_SPACING);
    for (let tick = -steps; tick <= steps; tick++) {
      const v = tick * GRID_SPACING;
      const batch = tick % GRID_MAJOR_EVERY === 0 ? majorPts : minorPts;
      batch.push(v, 0, -GRID_HALF, v, 0, GRID_HALF);   // 沿 Z 的线（x 固定）
      batch.push(-GRID_HALF, 0, v, GRID_HALF, 0, v);   // 沿 X 的线（z 固定）
    }
    const makeLines = (data, color, opacity) => {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(data, 3));
      return new THREE.LineSegments(geo, new THREE.LineBasicMaterial({
        color, transparent: true, opacity, depthWrite: false,
      }));
    };
    this.gridMinor = makeLines(minorPts, palette.gridMinor, 0.42);
    this.gridMajor = makeLines(majorPts, palette.gridMajor, 0.7);
    this.gridMinor.position.y = 0.001;
    this.gridMajor.position.y = 0.001;
    scene.add(this.gridMinor, this.gridMajor);

    // 红蓝主线：X（红）、Z（蓝）。Plane 宽度 0.008（约参考 1.1px 的视觉宽度）
    const axisGeo = new THREE.PlaneGeometry(GRID_HALF * 2, 0.008);
    const axisMatX = new THREE.MeshBasicMaterial({
      color: palette.axisX, transparent: true, opacity: 0.9,
      side: THREE.DoubleSide, depthWrite: false,
    });
    this.axisX = new THREE.Mesh(axisGeo, axisMatX);
    this.axisX.rotation.x = -Math.PI / 2;
    this.axisX.position.y = 0.006;

    const axisMatZ = axisMatX.clone();
    axisMatZ.color.setHex(palette.axisZ);
    this.axisZ = new THREE.Mesh(axisGeo, axisMatZ);
    this.axisZ.rotation.x = -Math.PI / 2;
    this.axisZ.rotation.z = Math.PI / 2;
    this.axisZ.position.y = 0.006;
    scene.add(this.axisX, this.axisZ);

    this.clock = new THREE.Clock();
    this._resize();
    if (typeof ResizeObserver !== 'undefined') {
      this._observer = new ResizeObserver(() => this._resize());
      this._observer.observe(canvas);
    }
    this._tick = () => {
      this._raf = requestAnimationFrame(this._tick);
      this._animate();
    };
    this._raf = requestAnimationFrame(this._tick);
  }

  setTheme(dark) {
    if (!this.scene || !this.renderer) return;
    const p = dark ? THEME.dark : THEME.light;
    this.scene.background.setHex(p.bg);
    this.ground.material.color.setHex(p.ground);
    if (!this.gridMinor) return;
    // 只改颜色，保留模型加载后设置的网格高度（minY + 0.001）
    this.gridMinor.material.color.setHex(p.gridMinor);
    this.gridMajor.material.color.setHex(p.gridMajor);
    this.axisX.material.color.setHex(p.axisX);
    this.axisZ.material.color.setHex(p.axisZ);
  }

  _emit() {
    this.onStateChange({ ...this.state });
  }

  _resize() {
    if (!this.renderer) return;
    const w = this.canvas.clientWidth || 900;
    const h = this.canvas.clientHeight || 700;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  _animate() {
    if (!this.renderer) return;
    const dt = Math.min(this.clock.getDelta(), 0.1);
    if (this.mixer && this.state.playing) this.mixer.update(dt);
    if (this.action && this.state.playing) {
      let f = Math.round(this.action.time * this.state.fps);
      if (this.state.loop) {
        f = ((f % this.state.frameCount) + this.state.frameCount) % this.state.frameCount;
      } else {
        f = Math.max(0, Math.min(this.state.frameCount - 1, f));
      }
      if (f !== this.state.frame) {
        this.state.frame = f;
        this._emit();
      }
    }
    if (this.state.follow && this._rootBone) {
      const p = this._rootBone.getWorldPosition(new THREE.Vector3());
      const delta = p.clone().sub(this._lastRoot);
      this.camera.position.add(delta);
      this.controls.target.add(delta);
      this._lastRoot.copy(p);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  // 男 / 女（3ds Max）模型材质偏暗，参照视频渲染的三点布光提亮；
  // 默认 Blender 模型保持原有亮度，避免过曝。
  setModelLighting(model) {
    if (!this.hemiLight) return;
    const bright = model === 'yingwei' || model === 'azi';
    this.hemiLight.intensity = bright ? 1.6 : 1.4;
    this.keyLight.intensity = bright ? 3.0 : 2.2;
    this.fillLight.intensity = bright ? 1.5 : 0.8;
    this.rimLight.intensity = bright ? 2.2 : 0;
  }

  async load(url, { fps = 30, frameCount = 0, model = 'default' } = {}) {
    if (!this.renderer) throw new Error(this.state.error || 'WebGL 不可用');
    this.setModelLighting(model);
    this.reset();
    this.state.loading = true;
    this.state.error = null;
    this.state.fps = +fps || 30;
    this._emit();
    return new Promise((resolve, reject) => {
      new GLTFLoader().load(url, (gltf) => {
        try {
          this._onLoaded(gltf, +fps || 30, +frameCount || 0);
          resolve();
        } catch (e) {
          this._fail(e);
          reject(e);
        }
      }, undefined, (err) => {
        this._fail(err);
        reject(err);
      });
    });
  }

  _fail(err) {
    this.state.loading = false;
    this.state.ready = false;
    this.state.playing = false;
    this.state.error = String(err && err.message ? err.message : err);
    this._emit();
  }

  _onLoaded(gltf, fps, frameCount) {
    const model = gltf.scene;
    this.model = model;
    this.scene.add(model);

    this._skinned = null;
    model.traverse((o) => {
      if (o.isSkinnedMesh && !this._skinned) this._skinned = o;
      if (o.isMesh || o.isSkinnedMesh) {
        o.castShadow = true;
        o.frustumCulled = false;
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        for (const m of mats) {
          if (!m) continue;
          if ('metalness' in m) m.metalness = 0.05;
          if ('roughness' in m) m.roughness = 0.9;
          m.side = THREE.DoubleSide;
          m.needsUpdate = true;
        }
      }
    });

    const clips = gltf.animations || [];
    if (!clips.length) throw new Error('GLB 没有动画片段');
    const clip = clips.reduce((a, b) => (b.tracks.length > a.tracks.length ? b : a));
    this.clip = clip;
    this.state.fps = fps;
    this.state.frameCount = frameCount > 0
      ? frameCount
      : Math.round(clip.duration * fps) + 1;

    this.mixer = new THREE.AnimationMixer(model);
    this.action = this.mixer.clipAction(clip);
    this.action.play();
    this.action.setLoop(THREE.LoopRepeat, Infinity);
    this.action.timeScale = this.state.speed;
    this.mixer.addEventListener('finished', () => {
      this.state.playing = false;
      if (this.action) this.action.paused = true;
      this._emit();
    });

    model.updateMatrixWorld(true);
    const box = new THREE.Box3();
    const v = new THREE.Vector3();
    if (this._skinned && this._skinned.skeleton) {
      this._skinned.skeleton.bones.forEach((b) => box.expandByPoint(b.getWorldPosition(v)));
    } else {
      box.setFromObject(model);
    }
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    this._fitDistance = Math.max(1, Math.max(size.x, size.y, size.z) * 2.2);
    this._fixedTarget = center.clone();
    this.controls.target.copy(center);
    this.camera.position.copy(center)
      .add(new THREE.Vector3(0.6, 0.35, -0.8).multiplyScalar(this._fitDistance));
    this.camera.near = Math.max(0.01, this._fitDistance / 1000);
    this.camera.far = this._fitDistance * 20;
    this.camera.updateProjectionMatrix();
    this.controls.update();

    // Ground height: lowest joint across ~30 sampled times. SMPL root motion
    // can float above/below the origin.
    const savedTime = this.action.time;
    let minY = Infinity;
    this.action.paused = false;
    for (let s = 0; s < 30; s++) {
      const t = clip.duration * s / 29;
      this.mixer.setTime(Math.min(t, clip.duration));
      model.updateMatrixWorld(true);
      if (this._skinned && this._skinned.skeleton) {
        this._skinned.skeleton.bones.forEach((b) => {
          b.getWorldPosition(v);
          if (v.y < minY) minY = v.y;
        });
      }
    }
    this.action.paused = true;
    this.mixer.setTime(Math.min(savedTime, clip.duration));
    if (!Number.isFinite(minY)) minY = box.min.y;
    this.ground.position.y = minY;
    this.gridMinor.position.y = minY + 0.001;
    this.gridMajor.position.y = minY + 0.001;
    if (this.axisX) this.axisX.position.y = minY + 0.006;
    if (this.axisZ) this.axisZ.position.y = minY + 0.006;

    if (this._skinned && this._skinned.skeleton) {
      const bones = this._skinned.skeleton.bones;
      this._rootBone = bones.find((b) => /Pelvis/i.test(b.name)) || bones[0];
      this._lastRoot = this._rootBone.getWorldPosition(new THREE.Vector3());
    }

    this.state.loading = false;
    this.state.ready = true;
    this.state.playing = true;
    this.state.frame = 0;
    this.action.paused = false;
    this.mixer.setTime(0);
    this._emit();
  }

  reset() {
    if (this.mixer) {
      this.mixer.stopAllAction();
      this.mixer = null;
    }
    if (this.model) {
      this.scene.remove(this.model);
      disposeObject(this.model);
      this.model = null;
    }
    this.action = null;
    this.clip = null;
    this._skinned = null;
    this._rootBone = null;
    this._lastRoot = null;
    this._fitDistance = 0;
    const { loop, speed, fps } = this.state;
    this.state = {
      loading: false, ready: false, error: null, playing: false,
      frame: 0, frameCount: 0, fps, loop, speed, follow: false,
    };
    this._emit();
  }

  play() {
    if (!this.action) return;
    if (!this.state.loop && this.action.time >= this.clip.duration - 1e-6) {
      this.action.time = 0;
      this.mixer.setTime(0);
    }
    this.action.paused = false;
    this.state.playing = true;
    this._emit();
  }

  pause() {
    if (!this.action) return;
    this.action.paused = true;
    this.state.playing = false;
    this._emit();
  }

  seekFrame(index) {
    if (!this.action) return;
    const i = Math.max(0, Math.min(this.state.frameCount - 1, Math.round(index)));
    const t = Math.min(this.clip.duration, i / this.state.fps);
    this.state.playing = false;
    this.action.paused = false;
    this.mixer.setTime(t);
    this.action.paused = true;
    this.state.frame = i;
    if (this.model) this.model.updateMatrixWorld(true);
    this._emit();
  }

  step(deltaFrames) {
    this.seekFrame(this.state.frame + deltaFrames);
  }

  first() { this.seekFrame(0); }
  last() { this.seekFrame(this.state.frameCount - 1); }

  setView(name) {
    if (!this.model) return;
    const target = (this.state.follow && this._rootBone)
      ? this._rootBone.getWorldPosition(new THREE.Vector3())
      : this._fixedTarget.clone();
    const dirs = {
      front: [0, 0, -1], back: [0, 0, 1], left: [-1, 0, 0],
      right: [1, 0, 0], top: [0, 1, 0.001], reset: [0.6, 0.35, -0.8],
    };
    const dir = new THREE.Vector3(...(dirs[name] || dirs.reset)).normalize();
    this.camera.position.copy(target).add(dir.multiplyScalar(this._fitDistance));
    this.controls.target.copy(target);
    this.controls.update();
  }

  setFollow(enabled) {
    const on = !!enabled;
    if (!this._rootBone) return;
    const p = this._rootBone.getWorldPosition(new THREE.Vector3());
    if (on) {
      if (!this.state.follow) {
        const delta = p.clone().sub(this.controls.target);
        this.camera.position.add(delta);
        this.controls.target.add(delta);
      }
      this._lastRoot = p.clone();
    } else if (this.state.follow) {
      const delta = this._fixedTarget.clone().sub(this.controls.target);
      this.camera.position.add(delta);
      this.controls.target.copy(this._fixedTarget);
    }
    this.state.follow = on;
  }

  setLoop(enabled) {
    this.state.loop = !!enabled;
    if (this.action) {
      this.action.setLoop(enabled ? THREE.LoopRepeat : THREE.LoopOnce,
                          enabled ? Infinity : 1);
      this.action.clampWhenFinished = !enabled;
    }
    this._emit();
  }

  setSpeed(speed) {
    const s = +speed || 1;
    this.state.speed = s;
    if (this.action) this.action.timeScale = s;
    this._emit();
  }

  debug() {
    const mats = [];
    if (this.model) {
      this.model.traverse((o) => {
        if (!o.material) return;
        const ms = Array.isArray(o.material) ? o.material : [o.material];
        for (const m of ms) if (m && typeof m.metalness === 'number') mats.push(m.metalness);
      });
    }
    const bones = [];
    if (this._skinned && this._skinned.skeleton) {
      const v = new THREE.Vector3();
      this._skinned.skeleton.bones.forEach((b) => bones.push(b.getWorldPosition(v).toArray()));
    }
    return {
      cameraPosition: this.camera.position.toArray(),
      target: this.controls.target.toArray(),
      materialMetalness: mats.length ? Math.max(...mats) : 0,
      fitDistance: this._fitDistance,
      bonePositions: bones,
    };
  }

  dispose() {
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = null;
    if (this._observer) this._observer.disconnect();
    this._observer = null;
    this.reset();
    if (this.renderer) this.renderer.dispose();
    this.renderer = null;
  }
}
