/* GNM realtime face-driving demo front-end. */
(function () {
  'use strict';

  const statusEl = document.getElementById('status');
  const readoutEl = document.getElementById('readout');
  const hintEl = document.getElementById('stageHint');
  const video = document.getElementById('video');
  const sourceImg = document.getElementById('sourceImg');
  const canvas = document.getElementById('frameCanvas');
  const canvasWrap = document.getElementById('canvasWrap');
  const btnCamera = document.getElementById('btnCamera');
  const btnStop = document.getElementById('btnStop');
  const btnReset = document.getElementById('btnReset');
  const viewerEl = document.getElementById('viewer');

  const state = {
    info: null,
    ws: null,
    stream: null,
    running: false,
    pending: false,
    frameTimes: [],
    sourceTimer: null,
    sourceInFlight: false,
    viewer: null,
    verticesLength: 0,
    lastMeta: null,
  };

  function setStatus(html) {
    statusEl.innerHTML = html;
  }

  function decodeB64ToBytes(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  function decodeFloat32(b64) {
    const bytes = decodeB64ToBytes(b64);
    return new Float32Array(bytes.buffer, 0, bytes.byteLength / 4);
  }

  function decodeUint32(b64) {
    const bytes = decodeB64ToBytes(b64);
    return new Uint32Array(bytes.buffer, 0, bytes.byteLength / 4);
  }

  // ---------------------------------------------------------------- three.js
  function initViewer() {
    const cam = state.info.camera;
    const width = viewerEl.clientWidth || cam.width;
    const height = viewerEl.clientHeight || cam.height;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(window.devicePixelRatio || 1);
    renderer.setSize(width, height);
    renderer.setClearColor(0xEFEFEF);
    renderer.shadowMapEnabled = true;
    viewerEl.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.Fog(0xEFEFEF, cam.distance + 2.0, cam.distance + 12.0);

    const camera = new THREE.PerspectiveCamera(cam.fov, width / height, 0.01, 100.0);
    const target = new THREE.Vector3(cam.target[0], cam.target[1], cam.target[2]);
    camera.position.set(target.x, target.y, target.z + cam.distance);
    scene.add(camera);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.screenSpacePanning = true;
    controls.enableZoom = true;
    controls.target.copy(target);
    controls.update();

    const frustum = 0.5;
    const light1 = new THREE.DirectionalLight(0xEEEEFF, 1.1);
    light1.position.set(1, 0.5, 2);
    const light2 = new THREE.DirectionalLight(0xFFEEEE, 0.5);
    light2.position.set(-20.0, 0, -40.0);
    [light1, light2].forEach(function (light) {
      light.castShadow = true;
      light.shadow.camera.left = light.shadow.camera.bottom = -frustum;
      light.shadow.camera.right = light.shadow.camera.top = frustum;
      light.shadowMapWidth = light.shadowMapHeight = 2048;
      camera.add(light);
    });

    const geometry = new THREE.BufferGeometry();
    const vertices = decodeFloat32(state.info.vertices);
    const faces = decodeUint32(state.info.faces);
    const colors = decodeFloat32(state.info.colors);
    state.verticesLength = vertices.length;
    geometry.addAttribute('position', new THREE.BufferAttribute(vertices, 3));
    geometry.setIndex(new THREE.BufferAttribute(faces, 1));
    geometry.addAttribute('color', new THREE.BufferAttribute(colors, 3));
    geometry.computeVertexNormals();

    const material = new THREE.MeshStandardMaterial({
      metalness: 0.0,
      roughness: 0.6,
      vertexColors: THREE.VertexColors,
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);

    const grid = new THREE.GridHelper(10, 100, 0xAAAAAA, 0xDDDDDD);
    scene.add(grid);
    const axes = new THREE.AxesHelper(0.05);
    axes.position.y = 1e-4;
    scene.add(axes);

    function animate() {
      requestAnimationFrame(animate);
      renderer.render(scene, camera);
    }
    animate();

    if (window.ResizeObserver) {
      let lastW = width;
      let lastH = height;
      new ResizeObserver(function () {
        const w = viewerEl.clientWidth;
        const h = viewerEl.clientHeight;
        if (!w || !h || (w === lastW && h === lastH)) return;
        lastW = w;
        lastH = h;
        renderer.setSize(w, h);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
      }).observe(viewerEl);
    }

    state.viewer = {
      geometry: geometry,
      positionAttribute: geometry.getAttribute('position'),
      scene: scene,
      camera: camera,
      renderer: renderer,
    };
  }

  function updateVertices(buffer) {
    if (!state.viewer) return;
    const arr = new Float32Array(buffer);
    if (arr.length !== state.verticesLength) {
      console.warn('Vertex payload size mismatch:', arr.length, state.verticesLength);
      return;
    }
    const attr = state.viewer.positionAttribute;
    attr.array.set(arr);
    attr.needsUpdate = true;
    state.viewer.geometry.computeVertexNormals();
  }

  // ---------------------------------------------------------------- readout
  function updateReadout(meta, fps) {
    state.lastMeta = meta;
    const lines = [];
    lines.push('fps: ' + (fps ? fps.toFixed(1) : '-') + '    server: ' + (meta.ms || 0).toFixed(1) + ' ms');
    if (!meta.face) {
      lines.push('未检测到人脸（保持上一帧姿态）');
      readoutEl.textContent = lines.join('\n');
      return;
    }
    lines.push('表情位移: ' + meta.displacement_m.toFixed(4) + ' m');
    lines.push('头部旋转: ' + meta.rotvec_deg.map(function (v) { return v.toFixed(1); }).join(', ') + ' deg');
    lines.push('头部平移: ' + meta.translation.map(function (v) { return v.toFixed(3); }).join(', ') + ' m');
    lines.push('活跃表情:');
    (meta.top || []).forEach(function (item) {
      const name = item[0];
      const score = item[1];
      const bars = Math.round(score * 20);
      lines.push('  ' + name.padEnd(20, ' ') + ' ' + score.toFixed(2) + ' ' + '█'.repeat(bars));
    });
    readoutEl.textContent = lines.join('\n');
  }

  function recordFrameAndFps() {
    const now = performance.now();
    state.frameTimes.push(now);
    while (state.frameTimes.length && now - state.frameTimes[0] > 1000) {
      state.frameTimes.shift();
    }
    return state.frameTimes.length;
  }

  // ---------------------------------------------------------------- WS
  function connectWs() {
    return new Promise(function (resolve, reject) {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(proto + '://' + location.host + '/ws');
      ws.binaryType = 'arraybuffer';
      ws.onopen = function () { resolve(ws); };
      ws.onerror = function (ev) { reject(new Error('WebSocket error')); };
      ws.onclose = function () {
        if (state.running) {
          state.running = false;
          setStatus('连接已断开');
          stopCamera(false);
        }
      };
      ws.onmessage = function (ev) {
        if (typeof ev.data === 'string') {
          try {
            const msg = JSON.parse(ev.data);
            if (msg.type === 'meta') {
              state.pending = false;
              const fps = recordFrameAndFps();
              updateReadout(msg.meta, fps);
              setStatus('运行中 · <b>' + fps.toFixed(1) + ' fps</b> · 服务端 <b>' + msg.meta.ms.toFixed(1) + ' ms</b>');
            }
          } catch (err) {
            console.error(err);
          }
        } else {
          updateVertices(ev.data);
        }
      };
      state.ws = ws;
    });
  }

  function captureCameraFrame() {
    if (!state.running || !state.ws || state.ws.readyState !== 1 || state.pending) return;
    if (video.readyState < 2) return;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    state.pending = true;
    canvas.toBlob(function (blob) {
      if (!blob || !state.ws || state.ws.readyState !== 1) { state.pending = false; return; }
      state.ws.send(blob);
    }, 'image/jpeg', 0.82);
  }

  async function startCamera() {
    if (state.running) return;
    if (!state.ws || state.ws.readyState !== 1) await connectWs();
    if (!state.stream) {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        hintEl.textContent = '当前浏览器不支持摄像头（需要 localhost 或 https 环境）';
        return;
      }
      try {
        state.stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
          audio: false,
        });
      } catch (err) {
        hintEl.style.display = 'flex';
        hintEl.textContent = '无法打开摄像头: ' + err.message + '\n（可改用 --source 示例图片模式）';
        setStatus('摄像头不可用');
        return;
      }
      video.srcObject = state.stream;
      await video.play().catch(function () {});
    }
    // Show mirrored preview (sent frames stay un-mirrored so head pose stays physical).
    hintEl.style.display = 'none';
    canvasWrap.style.display = 'block';
    sourceImg.style.display = 'none';
    video.style.display = 'block';
    state.running = true;
    state.pending = false;
    state.frameTimes = [];
    btnCamera.disabled = true;
    btnStop.disabled = false;
    setStatus('摄像头运行中…');
    const pump = function () {
      if (!state.running) return;
      captureCameraFrame();
      requestAnimationFrame(pump);
    };
    requestAnimationFrame(pump);
  }

  function stopCamera(userAction) {
    if (userAction) state.running = false;
    if (state.stream) {
      state.stream.getTracks().forEach(function (t) { t.stop(); });
      state.stream = null;
    }
    if (state.sourceTimer) {
      clearInterval(state.sourceTimer);
      state.sourceTimer = null;
    }
    video.style.display = 'none';
    video.srcObject = null;
    sourceImg.style.display = 'none';
    canvasWrap.style.display = 'none';
    btnCamera.disabled = false;
    btnStop.disabled = true;
    if (userAction) {
      setStatus('已停止');
    }
  }

  // ---------------------------------------------------------------- source (image) mode
  async function pumpSource() {
    if (state.sourceInFlight || !state.running) return;
    state.sourceInFlight = true;
    try {
      const resp = await fetch('/api/next_source', { cache: 'no-store' });
      if (!resp.ok) return;
      const blob = await resp.blob();
      const name = decodeURIComponent(resp.headers.get('X-Source-Name') || '');
      const url = URL.createObjectURL(blob);
      await new Promise(function (resolve) {
        sourceImg.onload = resolve;
        sourceImg.onerror = resolve;
        sourceImg.src = url;
      });
      sourceImg.style.display = 'block';
      video.style.display = 'none';
      canvasWrap.style.display = 'none';
      hintEl.style.display = 'none';
      const ctx = canvas.getContext('2d');
      ctx.drawImage(sourceImg, 0, 0, canvas.width, canvas.height);
      if (!state.ws || state.ws.readyState !== 1) {
        stopCamera(true);
        return;
      }
      state.pending = true;
      const jpeg = await new Promise(function (resolve) {
        canvas.toBlob(resolve, 'image/jpeg', 0.9);
      });
      state.ws.send(jpeg);
      setStatus('示例图片: <b>' + name + '</b>');
      URL.revokeObjectURL(url);
    } catch (err) {
      console.error(err);
    } finally {
      state.sourceInFlight = false;
    }
  }

  async function startSource() {
    if (state.running) return;
    if (!state.ws || state.ws.readyState !== 1) await connectWs();
    state.running = true;
    state.pending = false;
    state.frameTimes = [];
    btnCamera.disabled = true;
    btnStop.disabled = false;
    await pumpSource();
    state.sourceTimer = setInterval(pumpSource, state.info.sourceIntervalMs);
  }

  // ---------------------------------------------------------------- buttons
  btnCamera.addEventListener('click', function () {
    if (state.info && state.info.mode === 'source') {
      startSource();
    } else {
      startCamera();
    }
  });

  btnStop.addEventListener('click', function () {
    stopCamera(true);
  });

  btnReset.addEventListener('click', function () {
    if (state.ws && state.ws.readyState === 1) state.ws.send('reset');
  });

  // ---------------------------------------------------------------- boot
  async function boot() {
    try {
      const resp = await fetch('/api/info', { cache: 'no-store' });
      state.info = await resp.json();
      initViewer();
      if (state.info.mode === 'source') {
        btnCamera.textContent = '开始示例图片演示';
        setStatus('示例模式 · ' + state.info.sourceNames.length + ' 张图片循环 · 点击按钮开始');
        hintEl.style.display = 'flex';
        hintEl.textContent = '示例图片模式：点击左上角按钮，服务器会依次用内置示例照片驱动 3D 头模。';
      } else {
        hintEl.style.display = 'flex';
        hintEl.textContent = '点击「开启摄像头」授权调用本机摄像头，实时驱动右侧 GNM 头模。\n（浏览器需在 localhost 或 https 下运行）';
        setStatus('就绪 · 等待摄像头');
      }
    } catch (err) {
      console.error(err);
      setStatus('加载失败: ' + err.message);
    }
  }

  boot();
})();
