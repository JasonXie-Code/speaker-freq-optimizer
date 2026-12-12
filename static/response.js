// 预测、试听、导出都使用这套频点。采样率来自当前浏览器的播放上下文。
const EQ_BANDS = {
    15: [25, 40, 63, 100, 160, 250, 400, 630, 1000, 1600, 2500, 4000, 6300, 10000, 16000],
    31: [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
        630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300,
        8000, 10000, 12500, 16000, 20000]
};
const EQ_Q = { 15: 2.15, 31: 4.31 };

function calculateBiquadPeakingResponse(frequency, centerFreq, q, gainDb) {
    const k = 2 * Math.PI / audioContext.sampleRate;
    const x = (Math.cos(k * frequency) - Math.cos(k * centerFreq)) ** 2;
    const y = (Math.sin(k * frequency) * Math.sin(k * centerFreq) / (2 * q)) ** 2;
    const amplitude = 10 ** (gainDb / 20);
    return 10 * Math.log10((x + y * amplitude) / (x + y / amplitude));
}

// 预计算与增益无关的系数，拖动时只需更新改变的那一段。
const tables = new WeakMap();
function applyEQToCurve(frequencies, original, settings, type) {
    if (!tables.has(frequencies)) tables.set(frequencies, {});
    const table = tables.get(frequencies);
    const k = 2 * Math.PI / audioContext.sampleRate;
    if (!table[type]) {
        table[type] = EQ_BANDS[type].map(center => {
            const cos = Math.cos(k * center);
            const alpha = Math.sin(k * center) / (2 * EQ_Q[type]);
            return {
                x: frequencies.map(f => (Math.cos(k * f) - cos) ** 2),
                y: frequencies.map(f => (Math.sin(k * f) * alpha) ** 2),
                db: new Float64Array(frequencies.length), gain: 0
            };
        });
    }
    const result = original.slice();
    table[type].forEach((band, index) => {
        const gain = settings[index];
        if (!gain) return;
        if (band.gain !== gain) {
            const amplitude = 10 ** (gain / 20);
            for (let i = 0; i < result.length; i++) {
                const x = band.x[i], y = band.y[i];
                band.db[i] = 10 * Math.log10((x + y * amplitude) / (x + y / amplitude));
            }
            band.gain = gain;
        }
        for (let i = 0; i < result.length; i++) result[i] += band.db[i];
    });
    return result;
}

const sensitivity = [0.0063, 0.0079, 0.0100, 0.0141, 0.0200, 0.0316, 0.0501, 0.0794,
    0.1259, 0.1995, 0.3162, 0.3981, 0.5012, 0.6310, 0.7943, 0.8913, 0.9441, 1,
    1, 0.9441, 0.8913, 0.7943, 0.7079, 0.6310, 0.5623, 0.4467, 0.3548, 0.2818,
    0.1995, 0.0794, 0.0200];
let peakGrid;

function measureChain(type, gains) {
    // 扫描整条串联响应，包含中心点、对数间隔采样以及通向奈奎斯特频率的高频尾部。
    if (!peakGrid) {
        peakGrid = [...EQ_BANDS[31], ...Array.from({ length: 2049 },
            (_, i) => 10 * (audioContext.sampleRate / 20) ** (i / 2048))];
    }
    const db = applyEQToCurve(peakGrid, new Float64Array(peakGrid.length), gains, type);
    const weight = sensitivity.reduce((sum, v) => sum + v, 0);
    const power = sensitivity.reduce((sum, w, i) => sum + w * 10 ** (db[i] / 10), 0);
    return { peak: Math.max(0, ...db), loudness: 10 * Math.log10(power / weight) };
}

function gainPlan() {
    const modes = {
        none: { peak: 0, loudness: 0 },
        eq15: measureChain(15, eq15Settings),
        eq31: measureChain(31, eq31Settings)
    };
    // 三个模式共用同一电平基准，预计最响的频点仍保留 3 dB 余量。
    const chains = Object.values(modes);
    const baseline = Math.min(...chains.map(chain => chain.loudness));
    for (const chain of chains) chain.compensation = baseline - chain.loudness;
    const preGain = -3 - Math.max(...chains.map(chain => chain.peak + chain.compensation));
    return { modes, preGain };
}
