"use strict";
// One live call with the server: sound in, sound out, interruptions and reconnecting.
// The rehearsal uses it with your microphone, the meeting tab with the sound of another browser tab.
const WHY = { 4401: "The access token was rejected.", 4403: "Open the page from localhost.", 4404: "This meeting no longer exists.", 4409: "This meeting is already live in another tab.",
  4410: "This meeting has already taken place. Create a new one to rehearse, so the record stays clean.", 4411: "You took her out of this meeting.", 4412: "Nobody had spoken for a long time, so she left. The draft minutes are on the main page in a moment.", 4429: "Every server is busy. Try again when another call ends." };

class Call {
  // hooks: onevent(message), onlost(), onend(reason or undefined)
  constructor(options) {
    Object.assign(this, { mode: "direct", real: false }, options);
    this.id = crypto.randomUUID(); this.tries = 0; this.guest = 0; this.sources = new Set(); this.next = 0; this.over = this.ready = this.started = this.away = false;
    this.out = new AudioContext({ sampleRate: 24000 });
    this.meter = this.out.createAnalyser(); this.meter.fftSize = 512; this.meter.connect(this.out.destination);
    this.connect();
  }
  connect() {
    const ws = this.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => ws.send(JSON.stringify({ token: this.token, meeting: this.meeting, mode: this.mode, real: this.real, call: this.id, resume: this.started, away: this.away }));
    ws.onclose = (e) => {
      if (this.over) return;
      this.ready = false; this.clear();
      if (WHY[e.code] || this.tries >= 8) return this.end(WHY[e.code] || "The connection could not be restored. Everything said so far is saved.");
      this.onlost(); setTimeout(() => this.over || this.connect(), Math.min(4000, 250 * 2 ** this.tries++));
    };
    ws.onmessage = (e) => {
      if (typeof e.data !== "string") return this.play(e.data);
      const d = JSON.parse(e.data);
      if (d.type === "ready") { this.ready = this.started = true; this.tries = 0; }
      if (d.type === "clear") this.clear();
      this.onevent(d);
    };
  }
  async listen(stream) {
    this.stream = stream;
    this.inp = new AudioContext({ sampleRate: 16000 });
    await this.inp.audioWorklet.addModule("/static/mic.js");
    const node = new AudioWorkletNode(this.inp, "mic");
    node.port.onmessage = (e) => {
      const x = new Int16Array(e.data); let s = 0; for (const v of x) s += v * v;
      this.guest = Math.sqrt(s / x.length) / 32768;
      if (this.ready && this.ws.readyState === 1) this.ws.send(e.data);
    };
    this.inp.createMediaStreamSource(stream).connect(node);
  }
  play(buf) {
    const x = new Int16Array(buf), b = this.out.createBuffer(1, x.length, 24000), d = b.getChannelData(0);
    for (let i = 0; i < x.length; i++) d[i] = x[i] / 32768;
    const n = this.out.createBufferSource(); n.buffer = b; n.connect(this.meter);
    this.next = Math.max(this.out.currentTime + 0.02, this.next); n.start(this.next); this.next += b.duration;
    this.sources.add(n); n.onended = () => this.sources.delete(n);
  }
  clear() { this.sources.forEach((n) => n.stop()); this.sources.clear(); this.next = 0; }
  say(text) { if (this.ready) this.ws.send(JSON.stringify({ type: "say", text })); }
  alone(on) { this.away = on; if (this.ready) this.ws.send(JSON.stringify({ type: "away", on })); }
  end(why) {
    if (this.over) return;
    this.over = true;
    if (this.ws.readyState === 1) this.ws.send(JSON.stringify({ type: "stop" }));
    this.ws.close(); this.stream?.getTracks().forEach((t) => t.stop()); this.inp?.close(); this.out.close();
    this.onend(why);
  }
}

// Two lanes, guest above and stand-in below, so overlaps and interruptions are visible.
// `fps` is for the tab shown in a meeting: the meeting compresses every change on it, on the same processor that has to listen and think.
function lanes(cv, current, names, fps) {
  const trail = [];
  const draw = () => {
    const call = current(), g = cv.getContext("2d"), dpr = devicePixelRatio || 1, w = cv.clientWidth, h = 132, css = getComputedStyle(document.documentElement);
    if (cv.width !== w * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
    if (call) {
      const b = new Float32Array(512); call.meter.getFloatTimeDomainData(b);
      trail.push([performance.now(), call.guest, Math.sqrt(b.reduce((a, v) => a + v * v, 0) / 512)]);
    }
    const now = performance.now(); while (trail.length && now - trail[0][0] > 20000) trail.shift();
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    [[1, 33, "--guest"], [2, 99, "--agent"]].forEach(([k, y, col], i) => {
      g.fillStyle = css.getPropertyValue("--line"); g.fillRect(0, y, w, 1);
      g.fillStyle = css.getPropertyValue(col);
      for (const p of trail) { const a = Math.min(28, Math.sqrt(p[k]) * 62); if (p[k] > 0.004) g.fillRect(w - ((now - p[0]) / 20000) * w, y - a, 2.4, a * 2); }
      g.font = "600 13px 'Segoe UI',system-ui"; g.fillText(names()[i], 0, y - 20 < 12 ? 12 : y - 20);
    });
    if (call) fps ? setTimeout(draw, 1000 / fps) : requestAnimationFrame(draw);
  };
  return draw;
}
