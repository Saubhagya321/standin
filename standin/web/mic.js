// Runs on the audio thread: turns microphone samples into 16-bit chunks of 32 ms.
class Mic extends AudioWorkletProcessor {
  constructor() { super(); this.b = new Int16Array(512); this.n = 0; }
  process(inputs) {
    const x = inputs[0][0];
    if (!x) return true;
    for (let i = 0; i < x.length; i++) {
      const v = Math.max(-1, Math.min(1, x[i]));
      this.b[this.n++] = v * 32767;
      if (this.n === 512) { this.port.postMessage(this.b.slice().buffer); this.n = 0; }
    }
    return true;
  }
}
registerProcessor("mic", Mic);
