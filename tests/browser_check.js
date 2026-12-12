const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const [, , url, folder, mode] = process.argv;
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

async function run() {
    const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || 'chrome',
        headless: true, args: ['--mute-audio', '--autoplay-policy=no-user-gesture-required'] });
    try {
        const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
        page.setDefaultTimeout(10000);
        const errors = [];
        const requests = [];
        page.on('pageerror', e => errors.push(e.message));
        page.on('request', r => {
            if (r.url().endsWith('/reoptimize')) requests.push(r.postDataJSON());
        });
        page.on('response', r => {
            if (r.status() >= 400) errors.push(r.status() + ' ' + r.url());
        });
        await page.goto(url);
        const version = await (await page.request.get(url + 'api/version')).json();
        assert.equal(version.portable, mode === 'portable');
        if (version.portable) {
            const licenses = await page.request.get(url + 'static/licenses.txt');
            assert.match(await licenses.text(), /libsndfile/i);
        }
        const file = name => path.join(folder, name + '.wav');
        async function upload(files) {
            await page.setInputFiles('#audioFiles', files.map(file));
            const start = performance.now();
            await page.click('#analyzeBtn');
            await page.waitForSelector('#eqConsole');
            console.log('Analysis to visible results (ms)', Math.round(performance.now() - start));
            assert.equal(await page.locator('#frequencyChart path').count(), 3);
        }
        async function optimize(button) {
            const [response] = await Promise.all([
                page.waitForResponse(r => r.url().endsWith('/reoptimize')), page.click(button)
            ]);
            await page.waitForFunction(() => !analyzing);
            assert.equal((await response.json()).algorithm_used, 'precise');
            assert.equal(requests.at(-1).enable_smoothing, false);
            assert.match(await page.innerText('#currentAlgorithmStatus'), /精确/);
            return page.evaluate(() => eq31Settings);
        }
        await upload(['peak', 'silent']);
        assert.match(await page.innerText('#measurementNotes'), /静音/);
        await page.locator('label:has(#algorithmPrecise)').click();
        const precise = await optimize('.btn-algorithm');
        assert.deepEqual(await optimize('#rangeApply'), precise);
        await page.fill('#targetLowFreq', '80');
        await page.fill('#targetHighFreq', '12000');
        const limited = await optimize('#rangeApply');
        assert.ok([...limited.slice(0, 6), ...limited.slice(-3)].every(x => x === 0));
        await page.evaluate(() => { zeroAllEQ('31'); resetEQ('31'); });
        assert.deepEqual(await page.evaluate(() => eq31Settings), limited);
        const [download] = await Promise.all([page.waitForEvent('download'),
            page.locator('[onclick="exportBothEQData()"]').click()]);
        const csv = fs.readFileSync(await download.path(), 'utf8').trim().split(/\r?\n/);
        assert.equal(csv.length, 47);
        assert.equal(csv[16], '31-Band,20,0.0');
        await page.fill('#targetLowFreq', '1000');
        await page.fill('#targetHighFreq', '1000');
        await page.click('#rangeApply');
        assert.equal(requests.length, 3);
        assert.match(await page.innerText('#error'), /小于/);
        await page.click('.reupload-btn');
        await upload(['cut']);
        assert.equal(await page.locator('#frequencyRangeContent').count(), 1);
        assert.ok(await page.isChecked('#algorithmSmoothed'));
        assert.equal(await page.inputValue('#targetLowFreq'), '20');
        assert.equal(await page.inputValue('#targetHighFreq'), '20000');

        async function peak() {
            await delay(450);
            return page.evaluate(() => {
                const buffer = new Float32Array(analyzerNode.fftSize);
                analyzerNode.getFloatTimeDomainData(buffer);
                return 20 * Math.log10(Math.max(...buffer.map(Math.abs)));
            });
        }
        await page.setInputFiles('#testAudioFile', file('bass'));
        await page.click('#playPauseBtn');
        await page.click('[data-eq-type=eq31]');
        await page.focus('#volumeSlider');
        await page.keyboard.press('End');
        assert.ok(await page.evaluate(() => Boolean(guardNode)));
        const automatic = await peak();
        assert.ok(automatic < -2.8 && automatic > -24);
        await page.evaluate(() => {
            zeroAllEQ('15'); zeroAllEQ('31');
            for (let i = 0; i < 6; i++) setEQValue('31', i, 12);
        });
        const boosted = await peak();
        assert.ok(boosted < -2.8 && boosted > -5);
        console.log('40 Hz peak dBFS, automatic / six boosts', automatic, boosted);
        await page.evaluate(() => {
            zeroAllEQ('31');
            volumeSlider.value = 50;
            volumeSlider.dispatchEvent(new Event('input'));
        });
        await page.setInputFiles('#testAudioFile', file('tone'));
        await page.waitForFunction(() => isPlaying && audioInfo.textContent === 'tone.wav');
        const before = await peak();
        await page.focus('#volumeSlider');
        await page.keyboard.press('ArrowRight');
        await delay(150);
        await page.keyboard.press('ArrowLeft');
        const after = await peak();
        assert.ok(Math.abs(before - after) < 0.02);
        const result = await page.evaluate(async () => {
            const t0 = performance.now();
            setEQValue('31', 30, 12);
            const edit = performance.now() - t0;
            while (eq31FilterNodes[30].gain.value < 11.88) {
                await new Promise(resolve => requestAnimationFrame(resolve));
            }
            const response = performance.now() - t0;
            await new Promise(resolve => setTimeout(resolve, 200));
            const m = new Float32Array(1);
            eq31FilterNodes[30].getFrequencyResponse(new Float32Array([19500]), m, new Float32Array(1));
            return { rate: audioContext.sampleRate, edit, response,
                preview: calculateBiquadPeakingResponse(19500, 20000, 4.31, 12),
                actual: 20 * Math.log10(m[0]) };
        });
        assert.equal(requests[0].sample_rate, result.rate);
        assert.ok(Math.abs(result.preview - result.actual) < 0.02);
        assert.ok(result.response < 500);
        console.log('50% level delta in dB', after - before, 'EQ response to 99% (ms)', result);
        await page.click('#stopBtn');
        assert.deepEqual(await page.evaluate(() => [isPlaying, currentAudio.currentTime]), [false, 0]);
        assert.deepEqual(errors, []);
        console.log(version, 'browser checks passed');
    } finally {
        await browser.close();
    }
}
run().catch(err => { console.error(err); process.exitCode = 1; });
