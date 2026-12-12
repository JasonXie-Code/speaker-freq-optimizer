/**
 * 初始化EQ控制器
 */
function initializeEQControls() {
    updateEQDisplays();
}

/**
 * 更新EQ显示
 */
function updateEQDisplays() {
    updateEQDisplay('15', eq15Settings, eq15PageIndex);
    updateEQDisplay('31', eq31Settings, eq31PageIndex);
    updatePageInfo();
}

/**
 * 更新单个EQ显示
 */
function updateEQDisplay(eqType, settings, pageIndex) {
    const container = document.getElementById(`eq${eqType}Channels`);
    const perPage = eqType === '15' ? eq15PerPage : eq31PerPage;
    const freqs = EQ_BANDS[eqType];

    container.innerHTML = '';

    const startIndex = pageIndex * perPage;
    const endIndex = Math.min(startIndex + perPage, settings.length);

    for (let i = startIndex; i < endIndex; i++) {
        const freq = freqs[i];
        const value = settings[i];

        const channel = document.createElement('div');
        channel.className = 'eq-channel';

        channel.innerHTML = `
            <div class="eq-frequency-label">${formatFrequency(freq)}</div>
            <div class="eq-slider-container" onclick="handleEQClick(event, '${eqType}', ${i})">
                <div class="eq-slider-track"></div>
                <div class="eq-slider-center"></div>
                <div class="eq-slider-handle ${value > 0 ? 'positive' : value < 0 ? 'negative' : ''}"
                    style="top: ${(12 - value) / 24 * 156 / 180 * 100}%"
                    onmousedown="startEQDrag(event, '${eqType}', ${i})"></div>
            </div>
            <div class="eq-value-label ${value > 0 ? 'positive' : value < 0 ? 'negative' : ''}"
                 ondblclick="editEQValue('${eqType}', ${i})">${value.toFixed(1)}dB</div>
        `;

        container.appendChild(channel);
    }
}

/**
 * 格式化频率显示
 */
function formatFrequency(freq) {
    if (freq >= 1000) {
        return (freq / 1000).toString().replace('.', '.') + 'k';
    }
    return freq.toString();
}

/**
 * 处理EQ点击
 */
function handleEQClick(event, eqType, index) {
    event.preventDefault();
    const container = event.currentTarget;
    const rect = container.getBoundingClientRect();
    const y = event.clientY - rect.top;
    const percentage = Math.max(0, Math.min(100, (y / rect.height) * 100));
    const value = Math.max(-12, Math.min(12, (50 - percentage) * 12 / 40));

    setEQValue(eqType, index, value);
}

/**
 * 开始EQ拖拽
 */
function startEQDrag(event, eqType, index) {
    event.preventDefault();
    event.stopPropagation();

    const startY = event.clientY;
    const container = event.currentTarget.parentElement;
    const rect = container.getBoundingClientRect();
    const startValue = eqType === '15' ? eq15Settings[index] : eq31Settings[index];

    function onMouseMove(e) {
        const deltaY = e.clientY - startY;
        const valueChange = -(deltaY / rect.height) * 24; // 24dB 总范围
        const newValue = Math.max(-12, Math.min(12, startValue + valueChange));
        setEQValue(eqType, index, newValue);
    }

    function onMouseUp() {
        document.removeEventListener('mousemove', onMouseMove);
        document.removeEventListener('mouseup', onMouseUp);
    }

    document.addEventListener('mousemove', onMouseMove);
    document.addEventListener('mouseup', onMouseUp);
}

/**
 * 当EQ设置更改时，也要更新音频EQ
 */
function setEQValue(eqType, index, value) {
    value = Math.round(value * 10) / 10; // 保留1位小数

    if (eqType === '15') {
        eq15Settings[index] = value;
    } else {
        eq31Settings[index] = value;
    }

    updateEQDisplays();
    updatePredictedCurves();

    updateAudioEQ();
}

/**
 * 编辑EQ值
 */
function editEQValue(eqType, index) {
    const currentValue = eqType === '15' ? eq15Settings[index] : eq31Settings[index];
    const newValue = prompt('输入EQ值 (-12到+12):', currentValue.toFixed(1));

    if (newValue !== null) {
        const value = parseFloat(newValue);
        if (!isNaN(value)) {
            setEQValue(eqType, index, Math.max(-12, Math.min(12, value)));
        }
    }
}
/**
 * 翻页控制
 */
function changePage(eqType, direction) {
    const totalPages = eqType === '15' ?
        Math.ceil(15 / eq15PerPage) :
        Math.ceil(31 / eq31PerPage);

    if (eqType === '15') {
        eq15PageIndex = Math.max(0, Math.min(totalPages - 1, eq15PageIndex + direction));
    } else {
        eq31PageIndex = Math.max(0, Math.min(totalPages - 1, eq31PageIndex + direction));
    }

    updateEQDisplays();
}

/**
 * 更新分页信息
 */
function updatePageInfo() {
    const eq15TotalPages = Math.ceil(15 / eq15PerPage);
    const eq31TotalPages = Math.ceil(31 / eq31PerPage);

    document.getElementById('eq15PageInfo').textContent =
        `第${eq15PageIndex + 1}页/共${eq15TotalPages}页`;
    document.getElementById('eq31PageInfo').textContent =
        `第${eq31PageIndex + 1}页/共${eq31TotalPages}页`;

    // 更新按钮状态
    document.getElementById('eq15PrevBtn').disabled = eq15PageIndex === 0;
    document.getElementById('eq15NextBtn').disabled = eq15PageIndex === eq15TotalPages - 1;
    document.getElementById('eq31PrevBtn').disabled = eq31PageIndex === 0;
    document.getElementById('eq31NextBtn').disabled = eq31PageIndex === eq31TotalPages - 1;
}

/**
 * 重置EQ
 */
function resetEQ(eqType) {
    if (!analysisResults) return;

    if (eqType === '15') eq15Settings = analysisResults.eq_15_settings.slice();
    else eq31Settings = analysisResults.eq_31_settings.slice();

    updateEQDisplays();
    updatePredictedCurves();

    updateAudioEQ();
}

/**
 * 归零EQ
 */
function zeroAllEQ(eqType) {
    if (eqType === '15') {
        eq15Settings.fill(0);
    } else {
        eq31Settings.fill(0);
    }

    updateEQDisplays();
    updatePredictedCurves();

    updateAudioEQ();
}
/**
 * 导出EQ数据
 */
function exportEQData(eqType) {
    const settings = eqType === '15' ? eq15Settings : eq31Settings;
    const freqs = EQ_BANDS[eqType];

    let csvContent = 'Frequency (Hz),Gain (dB)\n';
    freqs.forEach((freq, index) => {
        csvContent += `${freq},${settings[index].toFixed(1)}\n`;
    });

    downloadCSV(csvContent, `EQ_${eqType}段_设置.csv`);
}

/**
 * 导出全部EQ数据
 */
function exportBothEQData() {
    const eq15Freqs = EQ_BANDS[15], eq31Freqs = EQ_BANDS[31];

    let csvContent = 'EQ Type,Frequency (Hz),Gain (dB)\n';

    eq15Freqs.forEach((freq, index) => {
        csvContent += `15-Band,${freq},${eq15Settings[index].toFixed(1)}\n`;
    });

    eq31Freqs.forEach((freq, index) => {
        csvContent += `31-Band,${freq},${eq31Settings[index].toFixed(1)}\n`;
    });

    downloadCSV(csvContent, 'EQ_全部设置.csv');
}

/**
 * 下载CSV文件
 */
function downloadCSV(content, filename) {
    const blob = new Blob([content], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement('a');

    if (link.download !== undefined) {
        const url = URL.createObjectURL(blob);
        link.setAttribute('href', url);
        link.setAttribute('download', filename);
        link.style.visibility = 'hidden';
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
}
