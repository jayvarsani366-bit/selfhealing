/**
 * ShieldSCADA — High-Security Biometric Login System
 * Client-side face recognition using face-api.js
 * Supports: enrollment mode (first time) + verification mode
 */
(function () {
    'use strict';

    const FACE_API_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.12/dist/face-api.min.js';
    const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.12/model';
    const MATCH_THRESHOLD = 0.55;
    const SCAN_TIMEOUT_MS = 20000;
    const ENROLLMENT_COUNT = 5;
    const STORAGE_KEY = 'shieldscada_face_profile';
    const REF_IMAGES = [
        '/assets/ref_face_1.jpg', '/assets/ref_face_2.jpg',
        '/assets/ref_face_3.jpg', '/assets/ref_face_4.jpg',
        '/assets/ref_face_5.jpg'
    ];

    let modelsReady = false;
    let refDescriptors = [];
    let scanning = false;
    let stream = null;
    let enrollBuf = [];
    let enrollMode = false;

    // ── Helpers ──────────────────────────────────────────────
    function $(id) { return document.getElementById(id); }

    function setStatus(msg) {
        var el = $('face-status-text');
        if (el) el.textContent = msg;
    }

    function setProgress(pct) {
        var el = $('scan-progress-bar');
        if (el) el.style.width = Math.min(100, pct) + '%';
    }

    function showFaceBox(box, video) {
        var fb = $('face-detect-box');
        if (!fb || !video) return;
        var vw = video.videoWidth, vh = video.videoHeight;
        var cw = video.clientWidth, ch = video.clientHeight;
        if (!vw || !vh) return;
        var sx = cw / vw, sy = ch / vh;
        fb.style.display = 'block';
        fb.style.left = (box.x * sx) + 'px';
        fb.style.top = (box.y * sy) + 'px';
        fb.style.width = (box.width * sx) + 'px';
        fb.style.height = (box.height * sy) + 'px';
    }

    function hideFaceBox() {
        var fb = $('face-detect-box');
        if (fb) fb.style.display = 'none';
    }

    // ── Load face-api.js from CDN ───────────────────────────
    function loadScript() {
        return new Promise(function (res, rej) {
            if (window.faceapi) { res(); return; }
            var s = document.createElement('script');
            s.src = FACE_API_URL;
            s.onload = res;
            s.onerror = rej;
            document.head.appendChild(s);
        });
    }

    async function loadModels() {
        if (modelsReady) return;
        setStatus('Loading neural network models...');
        await faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL);
        await faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL);
        await faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL);
        modelsReady = true;
        setStatus('AI models online.');
    }

    // ── Load reference face descriptors ─────────────────────
    async function loadDescriptors() {
        refDescriptors = [];
        // 1. Try localStorage
        try {
            var stored = localStorage.getItem(STORAGE_KEY);
            if (stored) {
                var parsed = JSON.parse(stored);
                refDescriptors = parsed.map(function (a) { return new Float32Array(a); });
                if (refDescriptors.length > 0) {
                    setStatus('Face profile loaded (' + refDescriptors.length + ' ref points).');
                    return true;
                }
            }
        } catch (e) { /* ignore */ }

        // 2. Try reference images in assets/
        var loaded = 0;
        for (var i = 0; i < REF_IMAGES.length; i++) {
            try {
                var img = await faceapi.fetchImage(REF_IMAGES[i]);
                var det = await faceapi.detectSingleFace(img).withFaceLandmarks().withFaceDescriptor();
                if (det) { refDescriptors.push(det.descriptor); loaded++; }
                setStatus('Processing reference face ' + (i + 1) + '/' + REF_IMAGES.length + '...');
            } catch (e) { /* image not available */ }
        }
        if (loaded > 0) {
            var toStore = refDescriptors.map(function (d) { return Array.from(d); });
            localStorage.setItem(STORAGE_KEY, JSON.stringify(toStore));
            setStatus('Reference faces loaded (' + loaded + ' images).');
            return true;
        }

        // 3. No references — enrollment mode
        enrollMode = true;
        setStatus('No face profile found — ENROLLMENT mode active. Look at camera.');
        return false;
    }

    // ── Camera management ───────────────────────────────────
    function buildViewport() {
        var vp = $('camera-viewport');
        if (!vp) return null;
        vp.innerHTML = '';

        var video = document.createElement('video');
        video.id = 'login-cam';
        video.autoplay = true; video.muted = true; video.playsInline = true;
        video.className = 'camera-feed';

        var scanLine = document.createElement('div');
        scanLine.className = 'camera-scan-line';

        var faceBox = document.createElement('div');
        faceBox.id = 'face-detect-box';
        faceBox.className = 'face-detect-box';

        var liveTag = document.createElement('div');
        liveTag.className = 'camera-live-tag';
        liveTag.innerHTML = '<span class="live-rec-dot"></span> LIVE DETECTION ACTIVE';

        vp.appendChild(video);
        vp.appendChild(scanLine);
        vp.appendChild(faceBox);
        vp.appendChild(liveTag);
        return video;
    }

    async function openCamera(video) {
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }
            });
            video.srcObject = stream;
            await video.play();
            return true;
        } catch (e) {
            setStatus('CAMERA DENIED — grant permission and retry.');
            return false;
        }
    }

    function closeCamera() {
        scanning = false;
        if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
        hideFaceBox();
    }

    // ── Scan loop ───────────────────────────────────────────
    async function runScanLoop(video) {
        scanning = true;
        var t0 = Date.now();
        enrollBuf = [];

        async function tick() {
            if (!scanning) return;

            var elapsed = Date.now() - t0;
            if (elapsed > SCAN_TIMEOUT_MS) {
                setStatus('SCAN TIMEOUT — Face not recognized.');
                closeCamera();
                clickBtn('face-fail-btn');
                return;
            }
            setProgress((elapsed / SCAN_TIMEOUT_MS) * 100);

            try {
                var det = await faceapi.detectSingleFace(video).withFaceLandmarks().withFaceDescriptor();
                if (det) {
                    showFaceBox(det.detection.box, video);

                    if (enrollMode) {
                        enrollBuf.push(det.descriptor);
                        setStatus('Capturing biometric data... ' + enrollBuf.length + '/' + ENROLLMENT_COUNT);
                        if (enrollBuf.length >= ENROLLMENT_COUNT) {
                            var toStore = enrollBuf.map(function (d) { return Array.from(d); });
                            localStorage.setItem(STORAGE_KEY, JSON.stringify(toStore));
                            refDescriptors = enrollBuf;
                            setStatus('✓ FACE PROFILE CREATED — Identity locked.');
                            setProgress(100);
                            scanning = false;
                            closeCamera();
                            setTimeout(function () { clickBtn('face-match-btn'); }, 1200);
                            return;
                        }
                        await sleep(700);
                    } else {
                        var minDist = Infinity;
                        for (var i = 0; i < refDescriptors.length; i++) {
                            var d = faceapi.euclideanDistance(det.descriptor, refDescriptors[i]);
                            if (d < minDist) minDist = d;
                        }
                        var conf = Math.max(0, Math.round((1 - minDist / MATCH_THRESHOLD) * 100));
                        setStatus('Comparing... confidence: ' + conf + '%');

                        if (minDist < MATCH_THRESHOLD) {
                            setStatus('✓ IDENTITY CONFIRMED — Confidence ' + conf + '%');
                            setProgress(100);
                            scanning = false;
                            closeCamera();
                            setTimeout(function () { clickBtn('face-match-btn'); }, 1200);
                            return;
                        }
                    }
                } else {
                    hideFaceBox();
                    setStatus('Scanning... Position face in frame.');
                }
            } catch (e) {
                console.warn('Scan error:', e);
            }

            if (scanning) requestAnimationFrame(tick);
        }
        tick();
    }

    function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

    function clickBtn(id) {
        var btn = $(id);
        if (btn) btn.click();
    }

    // ── Main trigger watcher ────────────────────────────────
    // Watches the hidden #face-scan-trigger div. When Dash sets it to "START",
    // we kick off the full face verification pipeline.
    var lastTrigger = '';
    function watchTrigger() {
        var el = $('face-scan-trigger');
        if (!el) { setTimeout(watchTrigger, 500); return; }

        var val = (el.textContent || '').trim();
        if (val === 'START' && lastTrigger !== 'START') {
            lastTrigger = 'START';
            beginPipeline();
        } else if (val !== 'START') {
            lastTrigger = val;
        }
        setTimeout(watchTrigger, 300);
    }

    async function beginPipeline() {
        try {
            setStatus('Initializing secure biometric engine...');
            await loadScript();
            await loadModels();
            await loadDescriptors();

            var video = buildViewport();
            if (!video) { setStatus('ERROR: Camera viewport missing.'); return; }

            var ok = await openCamera(video);
            if (!ok) { clickBtn('face-fail-btn'); return; }

            await sleep(800);
            await runScanLoop(video);
        } catch (e) {
            console.error('Face pipeline error:', e);
            setStatus('ERROR: ' + e.message);
            clickBtn('face-fail-btn');
        }
    }

    // ── Boot ─────────────────────────────────────────────────
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', function () { setTimeout(watchTrigger, 1000); });
    } else {
        setTimeout(watchTrigger, 1000);
    }
})();
