// 只在瞬态峰值超出余量时限幅。各声道共用增益，不缓存后续音频帧。
class PeakGuard extends AudioWorkletProcessor {
    constructor() {
        super();
        this.gain = 1;
        this.release = 1 - Math.exp(-1 / (0.08 * sampleRate));
        this.frames = 0;
        this.peak = 0;
        this.limited = false;
    }

    process(inputs, outputs) {
        const input = inputs[0], output = outputs[0];
        if (!input.length) return true;
        for (let i = 0; i < input[0].length; i++) {
            let magnitude = 0;
            for (let c = 0; c < input.length; c++) {
                magnitude = Math.max(magnitude, Math.abs(input[c][i]));
            }
            this.gain += (1 - this.gain) * this.release;
            if (magnitude * this.gain > 0.98) {
                this.gain = 0.98 / magnitude;
                this.limited = true;
            }
            this.peak = Math.max(this.peak, magnitude * this.gain);
            for (let c = 0; c < output.length; c++) {
                output[c][i] = (input[c] || input[0])[i] * this.gain;
            }
        }
        this.frames += input[0].length;
        if (this.frames >= sampleRate / 5) {
            this.port.postMessage({ peak: this.peak, limited: this.limited });
            this.frames = this.peak = 0;
            this.limited = false;
        }
        return true;
    }
}
registerProcessor('peak-guard', PeakGuard);
