/**
 * 显示EQ切换反馈
 */
function showEQSwitchFeedback(eqType) {
    const messages = {
        'none': '已切换到原始音频（无EQ效果）',
        'eq15': '已应用15段EQ效果',
        'eq31': '已应用31段EQ效果'
    };

    const message = messages[eqType] || '已切换EQ';

    // 创建临时提示
    const feedback = document.createElement('div');
    feedback.style.cssText = `
        position: fixed;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        background: rgba(0, 0, 0, 0.8);
        color: white;
        padding: 15px 25px;
        border-radius: 6px;
        font-weight: 500;
        z-index: 2000;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    `;
    feedback.textContent = message;

    document.body.appendChild(feedback);

    // 1.5秒后移除
    setTimeout(() => {
        if (feedback.parentNode) {
            feedback.parentNode.removeChild(feedback);
        }
    }, 1500);
}

/**
 * 处理音频文件上传
 */
function handleAudioFileUpload(event) {
    const file = event.target.files[0];
    if (file) {
        loadAudioFile(file);
    }
}

/**
 * 重新实现加载音频文件函数，支持EQ处理
 */
function loadAudioFile(file) {
    if (!isAudio(file)) {
        showError('请选择有效的音频文件');
        return;
    }

    const url = URL.createObjectURL(file);

    const wasPlaying = isPlaying;
    // 清理旧的音频资源
    if (currentAudio) {
        currentAudio.pause();
        URL.revokeObjectURL(currentAudio.src);
        disconnectAudioProcessing();
    }

    // 重置播放状态
    isPlaying = false;
    currentTime = 0;
    totalDuration = 0;

    // 创建新的音频对象
    currentAudio = new Audio(url);
    currentAudio.crossOrigin = 'anonymous';
    currentAudio.volume = 1;
    document.getElementById('audioControlsPanel').style.display = 'none';

    currentAudio.addEventListener('loadedmetadata', async function () {
        if (this !== currentAudio) return;
        try {
            const hasGuard = await guardReady;
            if (this !== currentAudio) return;
            setupAudioProcessing(hasGuard);
        } catch (error) {
            showError('试听初始化失败，' + error.message);
            return;
        }
        totalDuration = this.duration;
        document.getElementById('totalTime').textContent = formatTime(totalDuration);
        document.getElementById('audioInfo').textContent = file.name;
        document.getElementById('audioControlsPanel').style.display = 'block';

        updateProgress();

        // ✅ 如果之前正在播放，自动开始播放新文件
        if (wasPlaying) {
            console.log('自动播放新文件...');
            autoPlayNewFile();
        } else {
            // 确保按钮状态正确
            document.getElementById('playPauseBtn').textContent = '播放';
        }
    });

    currentAudio.addEventListener('timeupdate', updateProgress);
    currentAudio.addEventListener('ended', function () {
        if (this !== currentAudio) return;
        isPlaying = false;
        document.getElementById('playPauseBtn').textContent = '播放';
    });

    currentAudio.addEventListener('error', function () {
        if (this !== currentAudio) return;
        showError('音频文件加载失败');
        isPlaying = false;
        document.getElementById('playPauseBtn').textContent = '播放';
    });
}

/**
 * 自动播放新文件 - 新增函数
 */
function autoPlayNewFile() {
    if (!currentAudio) return;

    // 确保AudioContext处于激活状态
    if (audioContext && audioContext.state === 'suspended') {
        audioContext.resume().then(() => {
            performAutoPlay();
        }).catch(error => {
            console.error('恢复AudioContext失败:', error);
            performAutoPlay(); // 仍然尝试播放
        });
    } else {
        performAutoPlay();
    }
}

/**
 * 执行自动播放 - 新增函数
 */
function performAutoPlay() {
    const playPromise = currentAudio.play();

    if (playPromise !== undefined) {
        playPromise.then(() => {
            isPlaying = true;
            document.getElementById('playPauseBtn').textContent = '暂停';
            console.log('新文件自动播放成功');

            // 显示文件切换提示
            showFileChangeFeedback();
        }).catch(error => {
            console.error('自动播放失败:', error);
            isPlaying = false;
            document.getElementById('playPauseBtn').textContent = '播放';

            // 如果自动播放失败，提示用户手动播放
            showError('新文件已加载，请手动点击播放');
        });
    }
}

/**
 * 显示文件切换反馈 - 新增函数
 */
function showFileChangeFeedback() {
    const feedback = document.createElement('div');
    feedback.style.cssText = `
        position: fixed;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        background: rgba(23, 162, 184, 0.9);
        color: white;
        padding: 12px 20px;
        border-radius: 6px;
        font-weight: 500;
        z-index: 2000;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        font-size: 14px;
    `;
    feedback.textContent = '新音频文件已加载并开始播放';

    document.body.appendChild(feedback);

    // 2秒后移除
    setTimeout(() => {
        if (feedback.parentNode) {
            feedback.parentNode.removeChild(feedback);
        }
    }, 2000);
}
/**
 * 初始化改进的音频控制
 */
function initializeImprovedAudioControls() {
    const testAudioFile = document.getElementById('testAudioFile');
    const audioUploadArea = document.getElementById('audioUploadArea');
    const eqToggleButtons = document.querySelectorAll('.eq-toggle-button');

    // 音频文件上传
    testAudioFile.addEventListener('change', handleAudioFileUpload);
    audioUploadArea.addEventListener('click', () => testAudioFile.click());

    // 拖拽上传音频
    audioUploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        audioUploadArea.classList.add('dragover');
    });

    audioUploadArea.addEventListener('dragleave', () => {
        audioUploadArea.classList.remove('dragover');
    });

    audioUploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        audioUploadArea.classList.remove('dragover');
        const files = Array.from(e.dataTransfer.files);
        const audioFile = files.find(isAudio);
        if (audioFile) {
            loadAudioFile(audioFile);
        }
    });

    // EQ类型切换
    eqToggleButtons.forEach(button => {
        button.addEventListener('click', function () {
            eqToggleButtons.forEach(btn => btn.classList.remove('active'));
            this.classList.add('active');

            const newEQType = this.dataset.eqType;
            console.log(`切换EQ类型: ${currentEQType} -> ${newEQType}`);

            currentEQType = newEQType;
            updateAudioEQ();
            showEQSwitchFeedback(newEQType);
        });
    });

    // 改进的音量控制
    document.getElementById('volumeSlider').addEventListener('input', function () {
        document.getElementById('volumeValue').textContent = this.value + '%';
        if (gainNode) gainNode.gain.setTargetAtTime(this.value / 100, audioContext.currentTime, 0.01);
    });

    // 设置初始音量
    const volumeSlider = document.getElementById('volumeSlider');
    if (volumeSlider) {
        volumeSlider.value = 50; // 提高默认音量到50%
        document.getElementById('volumeValue').textContent = '50%';
    }

    console.log('改进的音频控制初始化完成');
}
/**
 * 改进的播放/暂停控制
 */
function togglePlayPause() {
    if (!currentAudio) return;

    // 确保AudioContext处于激活状态
    if (audioContext && audioContext.state === 'suspended') {
        audioContext.resume().then(() => {
            performPlayPause();
        }).catch(error => {
            console.error('恢复AudioContext失败:', error);
            performPlayPause(); // 仍然尝试播放
        });
    } else {
        performPlayPause();
    }
}

function performPlayPause() {
    if (isPlaying) {
        currentAudio.pause();
        isPlaying = false;
        document.getElementById('playPauseBtn').textContent = '播放';
    } else {
        const playPromise = currentAudio.play();

        if (playPromise !== undefined) {
            playPromise.then(() => {
                isPlaying = true;
                document.getElementById('playPauseBtn').textContent = '暂停';
            }).catch(error => {
                console.error('播放失败:', error);
                showError('音频播放失败: ' + error.message);
            });
        }
    }
}

/**
 * 停止播放
 */
function stopAudio() {
    if (!currentAudio) return;

    currentAudio.pause();
    currentAudio.currentTime = 0;
    isPlaying = false;
    document.getElementById('playPauseBtn').textContent = '播放';
}

/**
 * 重置播放位置
 */
function rewindAudio() {
    if (!currentAudio) return;

    currentAudio.currentTime = 0;
}

/**
 * 跳转播放位置
 */
function seekAudio(event) {
    if (!currentAudio) return;

    const progressContainer = event.currentTarget;
    const rect = progressContainer.getBoundingClientRect();
    const clickX = event.clientX - rect.left;
    const percentage = clickX / rect.width;
    const newTime = percentage * totalDuration;

    currentAudio.currentTime = newTime;
}

/**
 * 更新播放进度
 */
function updateProgress() {
    if (!currentAudio) return;

    currentTime = currentAudio.currentTime;
    const percentage = (currentTime / totalDuration) * 100;

    document.getElementById('progressBar').style.width = percentage + '%';
    document.getElementById('currentTime').textContent = formatTime(currentTime);
}

/**
 * 格式化时间
 */
function formatTime(seconds) {
    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = Math.floor(seconds % 60);
    return `${minutes}:${remainingSeconds.toString().padStart(2, '0')}`;
}

let guardReady;
let guardNode;
let mixNodes = {};

function initializeAudioContext() {
    if (audioContext) return;
    const Context = window.AudioContext || window.webkitAudioContext;
    audioContext = new Context();
    if (audioContext.sampleRate < 44100) {
        audioContext.close();
        audioContext = new Context({ sampleRate: 48000 });
    }
    guardReady = audioContext.audioWorklet
        ? audioContext.audioWorklet.addModule('/static/peak-guard.js').then(() => true).catch(() => false)
        : Promise.resolve(false);
}

function createFilterChain(type) {
    return EQ_BANDS[type].map(hz => {
        const filter = audioContext.createBiquadFilter();
        filter.type = 'peaking';
        filter.frequency.value = hz;
        filter.Q.value = EQ_Q[type];
        return filter;
    });
}

function setupAudioProcessing(hasGuard) {
    if (!currentAudio) return;
    audioSource = audioContext.createMediaElementSource(currentAudio);
    preGainNode = audioContext.createGain();
    gainNode = audioContext.createGain();
    gainNode.gain.value = document.getElementById('volumeSlider').value / 100;
    analyzerNode = audioContext.createAnalyser();
    audioSource.connect(preGainNode);

    // 保持三条路径的连接，切换时交叉淡化，避免断开音频图导致卡顿。
    eq15FilterNodes = createFilterChain(15);
    eq31FilterNodes = createFilterChain(31);
    for (const [mode, filters] of Object.entries({ none: [], eq15: eq15FilterNodes, eq31: eq31FilterNodes })) {
        let node = preGainNode;
        for (const filter of filters) node = node.connect(filter);
        mixNodes[mode] = audioContext.createGain();
        node.connect(mixNodes[mode]).connect(gainNode);
    }

    if (hasGuard) {
        guardNode = new AudioWorkletNode(audioContext, 'peak-guard');
        guardNode.port.onmessage = ({ data }) => {
            const meter = document.getElementById('peakMeter');
            if (!meter) return;
            const level = data.peak ? (20 * Math.log10(data.peak)).toFixed(1) : '−∞';
            meter.textContent = '输出峰值 ' + level + ' dBFS' + (data.limited ? ' · 已限幅' : '');
        };
        gainNode.connect(guardNode).connect(analyzerNode);
    } else {
        gainNode.connect(analyzerNode);
    }
    analyzerNode.connect(audioContext.destination);
    updateAudioEQ(true);
}

function disconnectAudioProcessing() {
    if (guardNode) guardNode.port.close();
    for (const node of [audioSource, preGainNode, ...eq15FilterNodes, ...eq31FilterNodes,
        ...Object.values(mixNodes), gainNode, guardNode, analyzerNode]) {
        if (node) node.disconnect();
    }
    audioSource = preGainNode = gainNode = guardNode = analyzerNode = null;
    mixNodes = {};
    eq15FilterNodes = [];
    eq31FilterNodes = [];
}

function updateAudioEQ(initial = false) {
    if (!audioSource) return;
    const plan = gainPlan();
    const now = audioContext.currentTime;
    function set(param, value, transition = 0.012) {
        if (initial) param.value = value;
        else param.setTargetAtTime(value, now, transition);
    }
    const attenuation = 10 ** (plan.preGain / 20);
    // 增益提升前快速留出余量，恢复音量时稍慢。
    set(preGainNode.gain, attenuation, attenuation < preGainNode.gain.value ? 0.002 : 0.04);
    eq15FilterNodes.forEach((node, i) => set(node.gain, eq15Settings[i]));
    eq31FilterNodes.forEach((node, i) => set(node.gain, eq31Settings[i]));
    for (const [mode, node] of Object.entries(mixNodes)) {
        set(node.gain, mode === currentEQType ? 10 ** (plan.modes[mode].compensation / 20) : 0);
    }
    const active = plan.modes[currentEQType];
    document.getElementById('loudnessIndicator').innerHTML = [
        '试听采样率 ' + audioContext.sampleRate + ' Hz',
        '串联峰值增益 ' + active.peak.toFixed(1) + ' dB',
        '动态预衰减 ' + plan.preGain.toFixed(1) + ' dB',
        '响度补偿 ' + active.compensation.toFixed(1) + ' dB',
        guardNode ? '<span id="peakMeter">峰值保护已启用</span>' : '浏览器不支持瞬态限幅，请降低音量'
    ].join('<br>');
}
