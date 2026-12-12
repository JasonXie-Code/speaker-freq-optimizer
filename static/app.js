/**
 * 粉红噪声EQ分析工具 - 前端JavaScript实现
 * 功能：音频文件上传、频响分析、EQ调节、实时预览、音频试听
 */

// 全局变量
let selectedFiles = [];
let analysisResults = null;
let currentChart = null;
let currentAudio = null;
let audioContext = null;
let currentEQType = 'none';
let isPlaying = false;
let currentTime = 0;
let totalDuration = 0;

// EQ设置
let eq15Settings = new Array(15).fill(0);
let eq31Settings = new Array(31).fill(0);
let eq15PageIndex = 0;
let eq31PageIndex = 0;
const eq15PerPage = 8;
const eq31PerPage = 8;

// 频率范围设置
let targetLowFreq = 20;
let targetHighFreq = 20000;

// 曲线显示控制
let curveVisibility = {
    original: true,
    eq15: true,
    eq31: true
};

let audioSource = null;
let gainNode = null;
let eq15FilterNodes = [];
let eq31FilterNodes = [];
let analyzerNode = null;


let preGainNode = null;

let speakerIssuesCollapsed = false;

// 在现有全局变量后添加
let algorithmSectionCollapsed = false;
let frequencyRangeSectionCollapsed = false;

// 初始化
document.addEventListener('DOMContentLoaded', function () {
    fetch('/api/version').then(response => response.json()).then(info => {
        document.getElementById('licenses').hidden = !info.portable;
    });
    initializeUploadArea();
    initializeEQControls();
    initializeImprovedAudioControls();
    initializeCurveControls();
    addSmoothingControlToEQAreaWithCollapse();
    document.getElementById('frequencyRangeContent').parentElement.classList.add('collapsible-section', 'frequency-range-section');
    initializeCollapsibleSections();

    console.log('音箱校准工具初始化完成');
});

/**
 * 初始化文件上传区域
 */
function initializeUploadArea() {
    const fileInput = document.getElementById('audioFiles');
    const dropArea = document.getElementById('fileDropArea');

    // 文件选择
    fileInput.addEventListener('change', handleFileSelection);

    // 拖拽上传
    dropArea.addEventListener('dragover', handleDragOver);
    dropArea.addEventListener('dragleave', handleDragLeave);
    dropArea.addEventListener('drop', handleFileDrop);
    dropArea.addEventListener('click', () => fileInput.click());

    function handleFileSelection(e) {
        const files = Array.from(e.target.files);
        addFiles(files);
        fileInput.value = "";
    }

    function handleDragOver(e) {
        e.preventDefault();
        dropArea.classList.add('dragover');
    }

    function handleDragLeave(e) {
        e.preventDefault();
        dropArea.classList.remove('dragover');
    }

    function handleFileDrop(e) {
        e.preventDefault();
        dropArea.classList.remove('dragover');
        const files = Array.from(e.dataTransfer.files);
        addFiles(files);
        fileInput.value = "";
    }

    function addFiles(files) {
        // 过滤音频文件
        const audioFiles = files.filter(file => isAudio(file));

        if (audioFiles.length === 0) {
            showError('请选择有效的音频文件');
            return;
        }

        // 限制最多10个文件
        const remainingSlots = 10 - selectedFiles.length;
        const filesToAdd = audioFiles.slice(0, remainingSlots);

        selectedFiles.push(...filesToAdd);
        updateFileList();

        if (filesToAdd.length < audioFiles.length) {
            showError(`最多支持10个文件，已添加${filesToAdd.length}个文件`);
        }


    }

}

function isAudio(file) {
    return file.type.startsWith('audio/') || /\.(wav|flac|mp3|ogg|aiff)$/i.test(file.name);
}

function updateFileList() {
    const fileList = document.getElementById('fileList');
    fileList.replaceChildren();
    selectedFiles.forEach((file, index) => {
        const item = document.createElement('div');
        item.className = 'file-item';
        const name = document.createElement('span');
        name.textContent = file.name + ' (' + formatFileSize(file.size) + ')';
        const remove = document.createElement('button');
        remove.className = 'file-remove';
        remove.textContent = '×';
        remove.onclick = () => { selectedFiles.splice(index, 1); updateFileList(); };
        item.append(name, remove);
        fileList.appendChild(item);
    });
    document.getElementById('analyzeBtn').disabled = !selectedFiles.length || analyzing;
}

/**
 * 格式化文件大小
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

function initializeAlgorithmSelector() {
    const radioButtons = document.querySelectorAll('input[name="eqAlgorithm"]');

    radioButtons.forEach(radio => {
        radio.addEventListener('change', function () {
            const selectedAlgorithm = this.value;
            const statusText = selectedAlgorithm === 'smoothed' ? '平滑优化算法' : '精确校正算法';

            // 更新状态显示（但不立即应用）
            const statusElement = document.getElementById('currentAlgorithmStatus');
            statusElement.innerHTML = `选择：${statusText} <span style="color: #ffc107;">（点击"应用"生效）</span>`;
            statusElement.className = 'algorithm-status pending';
        });
    });
}
/**
 * 显示成功消息
 */
function showSuccessMessage(message) {
    // 创建成功提示元素
    const successDiv = document.createElement('div');
    successDiv.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        background: #d4edda;
        color: #155724;
        padding: 15px 20px;
        border: 1px solid #c3e6cb;
        border-radius: 6px;
        font-weight: 500;
        z-index: 1000;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        max-width: 400px;
    `;
    successDiv.textContent = message;

    document.body.appendChild(successDiv);

    // 3秒后自动移除
    setTimeout(() => {
        if (successDiv.parentNode) {
            successDiv.parentNode.removeChild(successDiv);
        }
    }, 3000);
}
/**
 * 显示加载状态
 */
function showLoading() {
    document.getElementById('loading').style.display = 'block';
    document.getElementById('error').style.display = 'none';
}

/**
 * 隐藏加载状态
 */
function hideLoading() {
    document.getElementById('loading').style.display = 'none';
}

/**
 * 显示错误信息
 */
function showError(message) {
    const errorDiv = document.getElementById('error');
    errorDiv.textContent = message;
    errorDiv.style.display = 'block';

    errorDiv.scrollIntoView({ block: 'nearest' });
}

/**
 * 隐藏错误信息
 */
function hideError() {
    document.getElementById('error').style.display = 'none';
}

/**
 * 显示重新上传卡片
 */
function showReuploadCard() {
    document.getElementById('reuploadCard').style.display = 'block';
}

/**
 * 重置时也要断开音频处理
 */
function resetToUpload() {
    // 停止并断开音频
    if (currentAudio) {
        currentAudio.pause();
        URL.revokeObjectURL(currentAudio.src);
        currentAudio = null;
    }

    // 断开音频处理
    disconnectAudioProcessing();

    // 重置所有状态
    selectedFiles = [];
    analysisResults = null;
    currentChart = null;
    currentEQType = 'none';
    isPlaying = false;
    eq15Settings = new Array(15).fill(0);
    eq31Settings = new Array(31).fill(0);
    eq15PageIndex = 0;
    eq31PageIndex = 0;

    targetLowFreq = 20;
    targetHighFreq = 20000;
    document.getElementById('targetLowFreq').value = targetLowFreq;
    document.getElementById('targetHighFreq').value = targetHighFreq;
    document.getElementById('algorithmSmoothed').checked = true;
    document.getElementById('measurementNotes').hidden = true;
    document.querySelectorAll('.curve-toggle').forEach(button => {
        curveVisibility[button.dataset.curve] = true;
        button.classList.add('active');
    });

    // 重置界面
    document.getElementById('uploadCard').style.display = 'block';
    document.getElementById('instructionsCard').style.display = 'block';
    document.getElementById('results').style.display = 'none';
    document.getElementById('eqConsole').style.display = 'none';
    document.getElementById('eqPlaceholder').style.display = 'block';
    document.getElementById('reuploadCard').style.display = 'none';
    document.getElementById('speakerIssues').style.display = 'none';
    document.getElementById('audioControlsPanel').style.display = 'none';

    // 清空文件列表
    document.getElementById('fileList').innerHTML = '';
    document.getElementById('audioFiles').value = '';
    document.getElementById('testAudioFile').value = '';
    document.getElementById('analyzeBtn').disabled = true;

    // 重置音频信息
    document.getElementById('audioInfo').textContent = '未选择文件';

    // 清空图表
    document.getElementById('frequencyChart').innerHTML = '';

    // 重置EQ按钮状态
    const eqToggleButtons = document.querySelectorAll('.eq-toggle-button');
    eqToggleButtons.forEach(btn => btn.classList.remove('active'));
    document.querySelector('.eq-toggle-button[data-eq-type="none"]').classList.add('active');

    hideError();
    hideLoading();
}

let analyzing = false;

async function requestResults(endpoint, options) {
    const response = await fetch('/api/' + endpoint, { method: 'POST', ...options });
    const result = await response.json();
    if (!response.ok || !result.success) throw new Error(result.error || '分析失败');
    if (result.sample_rate !== audioContext.sampleRate) throw new Error('试听采样率已改变，请重新分析');
    return result;
}

function applyResults(result) {
    analysisResults = result;
    eq15Settings = result.eq_15_settings.slice();
    eq31Settings = result.eq_31_settings.slice();
    targetLowFreq = result.target_frequency_range.low;
    targetHighFreq = result.target_frequency_range.high;
    document.getElementById('targetLowFreq').value = targetLowFreq;
    document.getElementById('targetHighFreq').value = targetHighFreq;
    const smooth = result.algorithm_used === 'smoothed';
    document.getElementById(smooth ? 'algorithmSmoothed' : 'algorithmPrecise').checked = true;
    const status = document.getElementById('currentAlgorithmStatus');
    status.textContent = smooth ? '当前：平滑优化算法' : '当前：精确校正算法';
    status.className = 'algorithm-status applied';
    drawFrequencyChart(result.chart_data);
    updateEQDisplays();
    updateFrequencyLimits(result.frequency_limits);
    updateAudioEQ();
}

async function analyzeAudio() {
    if (analyzing || !selectedFiles.length) return;
    analyzing = true;
    showLoading();
    document.getElementById('analyzeBtn').disabled = true;
    document.getElementById('uploadCard').inert = true;
    try {
        initializeAudioContext();
        const form = new FormData();
        selectedFiles.forEach(file => form.append('audio_files', file));
        form.append('sample_rate', audioContext.sampleRate);
        form.append('enable_smoothing', 'true');
        const result = await requestResults('analyze', { body: form });
        for (const id of ['uploadCard', 'instructionsCard', 'eqPlaceholder']) {
            document.getElementById(id).style.display = 'none';
        }
        document.getElementById('results').style.display = 'block';
        document.getElementById('eqConsole').style.display = 'block';
        const notes = document.getElementById('measurementNotes');
        notes.textContent = ['已分析 ' + result.files_processed + ' / ' + selectedFiles.length +
            ' 个文件 · 试听采样率 ' + result.sample_rate + ' Hz', ...result.warnings].join('\n');
        notes.hidden = false;
        applyResults(result);
        displaySpeakerIssues(result.speaker_issues);
        showReuploadCard();
    } catch (error) {
        showError(error.message);
    } finally {
        analyzing = false;
        hideLoading();
        document.getElementById('analyzeBtn').disabled = !selectedFiles.length;
        document.getElementById('uploadCard').inert = false;
    }
}

// 两个按钮使用同一组参数和结果。只有请求成功才替换重置基准。
function applySelectedAlgorithm() {
    return reoptimizeEQ();
}

async function reoptimizeEQ() {
    if (!analysisResults || analyzing) return;
    hideError();
    const low = document.getElementById('targetLowFreq');
    const high = document.getElementById('targetHighFreq');
    if (!low.reportValidity() || !high.reportValidity()) return;
    if (low.valueAsNumber >= high.valueAsNumber) {
        showError('低频极限必须小于高频极限');
        return;
    }
    const controls = document.querySelectorAll(
        '#eqConsole input[name=eqAlgorithm], .btn-algorithm, #rangeApply, #reuploadCard button, .range-input'
    );
    analyzing = true;
    controls.forEach(control => control.disabled = true);
    try {
        const chart = analysisResults.chart_data;
        const result = await requestResults('reoptimize', {
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                frequencies: chart.frequencies,
                measured_spectrum_diff: chart.measured_spectrum_diff,
                target_low_freq: low.valueAsNumber,
                target_high_freq: high.valueAsNumber,
                sample_rate: audioContext.sampleRate,
                enable_smoothing: document.getElementById('algorithmSmoothed').checked
            })
        });
        applyResults({ ...analysisResults, ...result });
        showSuccessMessage('已重新优化 EQ · ' + targetLowFreq + '–' + targetHighFreq + ' Hz');
    } catch (error) {
        showError(error.message);
    } finally {
        analyzing = false;
        controls.forEach(control => control.disabled = false);
    }
}
