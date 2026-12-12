/**
 * 绘制频响曲线图表
 */
function drawFrequencyChart(chartData) {
    const svg = document.getElementById('frequencyChart');
    const width = 800;
    const height = 400;
    const margin = { top: 20, right: 40, bottom: 60, left: 60 };
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = height - margin.top - margin.bottom;

    // 清空现有内容
    svg.innerHTML = '';

    // 频率和幅度范围
    // 频率和幅度范围 - 自适应纵坐标缩放
    const freqs = chartData.frequencies;
    const minFreq = Math.min(...freqs);
    const maxFreq = Math.max(...freqs);

    // 收集所有需要显示的曲线数据
    const allData = [];
    if (curveVisibility.original && chartData.measured_spectrum_diff) {
        allData.push(...chartData.measured_spectrum_diff.filter(val => !isNaN(val) && isFinite(val)));
    }
    if (curveVisibility.eq15 && chartData.eq_15_applied_diff) {
        allData.push(...chartData.eq_15_applied_diff.filter(val => !isNaN(val) && isFinite(val)));
    }
    if (curveVisibility.eq31 && chartData.eq_31_applied_diff) {
        allData.push(...chartData.eq_31_applied_diff.filter(val => !isNaN(val) && isFinite(val)));
    }

    // 自适应计算Y轴范围 - 改进算法
    let minDb, maxDb;
    if (allData.length > 0) {
        // 过滤异常值（超过±100dB的值通常是错误数据）
        const validData = allData.filter(val => val >= -100 && val <= 100);

        if (validData.length > 0) {
            const dataMin = Math.min(...validData);
            const dataMax = Math.max(...validData);

            // 计算合理的边距，至少3dB
            const range = dataMax - dataMin;
            const padding = Math.max(3, range * 0.15); // 15%边距，最少3dB

            // 扩展范围并对齐到3dB网格
            const expandedMin = dataMin - padding;
            const expandedMax = dataMax + padding;

            minDb = Math.floor(expandedMin / 3) * 3;
            maxDb = Math.ceil(expandedMax / 3) * 3;

            // 确保最小显示范围为18dB
            if (maxDb - minDb < 18) {
                const center = (maxDb + minDb) / 2;
                minDb = center - 9;
                maxDb = center + 9;
                // 重新对齐到3dB网格
                minDb = Math.floor(minDb / 3) * 3;
                maxDb = Math.ceil(maxDb / 3) * 3;
            }

            // console.log(`数据范围: ${dataMin.toFixed(1)}dB 到 ${dataMax.toFixed(1)}dB`);
            // console.log(`显示范围: ${minDb}dB 到 ${maxDb}dB`);
        } else {
            // 没有有效数据时使用默认范围
            minDb = -15;
            maxDb = 15;
        }
    } else {
        // 没有数据时使用默认范围
        minDb = -15;
        maxDb = 15;
    }

    // 创建比例尺
    const xScale = (freq) => margin.left + chartWidth * Math.log10(freq / minFreq) / Math.log10(maxFreq / minFreq);
    const yScale = (db) => margin.top + chartHeight * (maxDb - db) / (maxDb - minDb);

    // 绘制网格
    drawGrid();

    // 绘制坐标轴
    drawAxes();

    // 绘制曲线
    drawCurves();

    function drawGrid() {
        const gridGroup = document.createElementNS('http://www.w3.org/2000/svg', 'g');
        gridGroup.setAttribute('class', 'grid');

        // 频率网格线
        const freqLines = [20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000, 15000, 20000];
        freqLines.forEach(freq => {
            if (freq >= minFreq && freq <= maxFreq) {
                const x = xScale(freq);
                const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
                line.setAttribute('x1', x);
                line.setAttribute('y1', margin.top);
                line.setAttribute('x2', x);
                line.setAttribute('y2', height - margin.bottom);
                line.setAttribute('stroke', '#e0e0e0');
                line.setAttribute('stroke-width', '1');
                gridGroup.appendChild(line);
            }
        });

        // 分贝网格线 - 自适应间隔
        const dbRange = maxDb - minDb;
        let dbStep = 1.5; // 默认1.5dB间隔

        // 根据范围调整网格密度
        if (dbRange > 40) {
            dbStep = 6; // 大范围时使用6dB间隔
        } else if (dbRange > 15) {
            dbStep = 3;  // 中等范围时使用3dB间隔
        }

        // 计算起始点，确保包含0dB线
        const startDb = Math.floor(minDb / dbStep) * dbStep;
        const endDb = Math.ceil(maxDb / dbStep) * dbStep;

        for (let db = startDb; db <= endDb; db += dbStep) {
            if (db >= minDb && db <= maxDb) {
                const y = yScale(db);
                const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
                line.setAttribute('x1', margin.left);
                line.setAttribute('y1', y);
                line.setAttribute('x2', width - margin.right);
                line.setAttribute('y2', y);
                line.setAttribute('stroke', db === 0 ? '#999' : '#e0e0e0');
                line.setAttribute('stroke-width', db === 0 ? '2' : '1');
                gridGroup.appendChild(line);
            }
        }

        svg.appendChild(gridGroup);
    }

    function drawAxes() {
        // X轴
        const xAxis = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        xAxis.setAttribute('x1', margin.left);
        xAxis.setAttribute('y1', height - margin.bottom);
        xAxis.setAttribute('x2', width - margin.right);
        xAxis.setAttribute('y2', height - margin.bottom);
        xAxis.setAttribute('stroke', '#333');
        xAxis.setAttribute('stroke-width', '2');
        svg.appendChild(xAxis);

        // Y轴
        const yAxis = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        yAxis.setAttribute('x1', margin.left);
        yAxis.setAttribute('y1', margin.top);
        yAxis.setAttribute('x2', margin.left);
        yAxis.setAttribute('y2', height - margin.bottom);
        yAxis.setAttribute('stroke', '#333');
        yAxis.setAttribute('stroke-width', '2');
        svg.appendChild(yAxis);

        // 频率标签
        const freqLabels = [20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000, 15000, 20000];
        freqLabels.forEach(freq => {
            if (freq >= Math.min(minFreq, 20) && freq <= maxFreq) {
                const x = xScale(freq);
                const text = document.createElementNS('http://www.w3.org/2000/svg', 'text');
                text.setAttribute('x', x);
                text.setAttribute('y', height - margin.bottom + 20);
                text.setAttribute('text-anchor', 'middle');
                text.setAttribute('font-size', '12');
                text.setAttribute('fill', '#666');
                text.textContent = freq >= 1000 ? (freq / 1000) + 'k' : freq;
                svg.appendChild(text);
            }
        });

        // 分贝标签 - 自适应标签间隔
        const dbRange = maxDb - minDb;
        let labelStep = 3; // 默认3dB间隔

        // 根据范围调整标签密度
        if (dbRange > 40) {
            labelStep = 6; // 大范围时使用6dB间隔
        } else if (dbRange > 15) {
            labelStep = 3;  // 中等范围时使用3dB间隔
        } else if (dbRange < 15) {
            labelStep = 1.5;  // 小范围时使用1.5dB间隔
        }

        const startLabelDb = Math.floor(minDb / labelStep) * labelStep;
        const endLabelDb = Math.ceil(maxDb / labelStep) * labelStep;

        for (let db = startLabelDb; db <= endLabelDb; db += labelStep) {
            if (db >= minDb && db <= maxDb) {
                const y = yScale(db);
                const text = document.createElementNS('http://www.w3.org/2000/svg', 'text');
                text.setAttribute('x', margin.left - 10);
                text.setAttribute('y', y + 4);
                text.setAttribute('text-anchor', 'end');
                text.setAttribute('font-size', '12');
                text.setAttribute('fill', '#666');
                text.textContent = db + 'dB';
                svg.appendChild(text);
            }
        }

        // 轴标签
        const xLabel = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        xLabel.setAttribute('x', width / 2);
        xLabel.setAttribute('y', height - 10);
        xLabel.setAttribute('text-anchor', 'middle');
        xLabel.setAttribute('font-size', '14');
        xLabel.setAttribute('fill', '#333');
        xLabel.textContent = '频率 (Hz)';
        svg.appendChild(xLabel);

        const yLabel = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        yLabel.setAttribute('x', 20);
        yLabel.setAttribute('y', height / 2 - 10);
        yLabel.setAttribute('text-anchor', 'middle');
        yLabel.setAttribute('font-size', '14');
        yLabel.setAttribute('fill', '#333');
        yLabel.setAttribute('transform', `rotate(-90, 20, ${height / 2})`);
        yLabel.textContent = '频响偏差 (dB)';
        svg.appendChild(yLabel);

        // 原点标注
        const originX = margin.left;
        const originY = height - margin.bottom;

        // // 频率原点标注 (20Hz)
        // const freqOriginText = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        // freqOriginText.setAttribute('x', originX - 5);
        // freqOriginText.setAttribute('y', originY + 35);
        // freqOriginText.setAttribute('text-anchor', 'end');
        // freqOriginText.setAttribute('font-size', '11');
        // freqOriginText.setAttribute('fill', '#333');
        // freqOriginText.setAttribute('font-weight', 'bold');
        // freqOriginText.textContent = '20Hz';
        // svg.appendChild(freqOriginText);

        // // 分贝原点标注 (0dB参考线位置)
        // const zeroDbY = yScale(0);
        // const dbOriginText = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        // dbOriginText.setAttribute('x', originX - 15);
        // dbOriginText.setAttribute('y', zeroDbY + 4);
        // dbOriginText.setAttribute('text-anchor', 'end');
        // dbOriginText.setAttribute('font-size', '11');
        // dbOriginText.setAttribute('fill', '#333');
        // dbOriginText.setAttribute('font-weight', 'bold');
        // dbOriginText.textContent = '0dB';
        // svg.appendChild(dbOriginText);
    }

    function drawCurves() {
        const curves = [
            {
                id: 'original',
                data: chartData.measured_spectrum_diff,
                color: '#e57373',
                label: '原始测量',
                visible: curveVisibility.original
            },
            {
                id: 'eq15',
                data: chartData.eq_15_applied_diff,
                color: '#81c784',
                label: '15段EQ后预测',
                visible: curveVisibility.eq15
            },
            {
                id: 'eq31',
                data: chartData.eq_31_applied_diff,
                color: '#64b5f6',
                label: '31段EQ后预测',
                visible: curveVisibility.eq31
            }
        ];

        curves.forEach(curve => {
            if (!curve.visible || !curve.data) return;

            const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
            let pathData = '';
            let validPointsCount = 0;

            // 验证数据并构建路径
            curve.data.forEach((db, i) => {
                // 添加数据验证
                if (!isFinite(db) || !isFinite(freqs[i]) || freqs[i] <= 0) {
                    console.warn(`跳过无效数据点: freq=${freqs[i]}, db=${db}`);
                    return;
                }

                const x = xScale(freqs[i]);
                const y = yScale(db);

                // 验证计算结果
                if (!isFinite(x) || !isFinite(y)) {
                    console.warn(`跳过无效坐标: x=${x}, y=${y}`);
                    return;
                }

                if (validPointsCount === 0) {
                    pathData += `M ${x} ${y}`;
                } else {
                    pathData += ` L ${x} ${y}`;
                }
                validPointsCount++;
            });

            // 只有在有有效数据点时才绘制路径
            if (validPointsCount > 0 && pathData) {
                path.setAttribute('d', pathData);
                path.setAttribute('stroke', curve.color);
                path.setAttribute('stroke-width', '2');
                path.setAttribute('fill', 'none');
                path.setAttribute('data-curve', curve.id);
                svg.appendChild(path);
            } else {
                console.warn(`曲线 ${curve.id} 没有有效数据点`);
            }
        });
    }

    // 保存图表引用
    currentChart = { chartData, xScale, yScale };
}
/**
 * 更新预测曲线
 */
function updatePredictedCurves() {
    if (!analysisResults || !currentChart) return;

    // 重新计算EQ应用后的曲线
    const originalData = analysisResults.chart_data.measured_spectrum_diff;
    const frequencies = analysisResults.chart_data.frequencies;

    // 计算15段EQ效果
    const eq15Applied = applyEQToCurve(frequencies, originalData, eq15Settings, '15');

    // 计算31段EQ效果
    const eq31Applied = applyEQToCurve(frequencies, originalData, eq31Settings, '31');

    // 更新图表数据
    const updatedChartData = {
        ...analysisResults.chart_data,
        eq_15_applied_diff: eq15Applied,
        eq_31_applied_diff: eq31Applied
    };

    // 重新绘制图表
    drawFrequencyChart(updatedChartData);

    // 更新频率极限
    updatePredictedFrequencyLimits(frequencies, eq15Applied, eq31Applied);
}
/**
 * 更新预测频率极限
 */
function updatePredictedFrequencyLimits(frequencies, eq15Applied, eq31Applied) {
    const eq15Limits = calculateFrequencyLimits(frequencies, eq15Applied);
    const eq31Limits = calculateFrequencyLimits(frequencies, eq31Applied);

    const limits = {
        eq_15: eq15Limits,
        eq_31: eq31Limits
    };

    updateFrequencyLimits(limits);
}

function calculateFrequencyLimits(frequencies, spectrum) {
    // 基础调试：函数调用与输入验证
    // console.log("[频率极限计算] 开始执行");

    // 输入验证
    if (!frequencies || !spectrum || frequencies.length !== spectrum.length) {
        // console.error("[频率极限计算] 错误：输入数组无效或长度不匹配");
        return { low: null, high: null };
    }

    // 1. 确定1kHz参考点和阈值
    const refFrequency = 1000;
    const refIndex = frequencies.findIndex(f => f >= refFrequency);
    if (refIndex === -1) {
        // console.error("[频率极限计算] 错误：未找到1kHz及以上参考点");
        return { low: null, high: null };
    }

    const refLevel = spectrum[refIndex];
    const threshold = refLevel - 6;
    // console.log(`[频率极限计算] 参考点：${frequencies[refIndex]}Hz（${refLevel.toFixed(2)}dB），-6dB阈值：${threshold.toFixed(2)}dB`);

    // 2. 计算低频极限（简化日志）
    let lowLimit = null;
    for (let i = 0; i < frequencies.length; i++) {
        const currentFreq = frequencies[i];
        if (currentFreq >= refFrequency) break; // 只处理1kHz以下

        const currentLevel = spectrum[i];
        // 条件1：高于阈值
        if (currentLevel < threshold) continue;

        // 条件2：左侧所有点均更低
        let isLeftAllLower = true;
        for (let j = 0; j < i; j++) {
            if (spectrum[j] >= currentLevel) {
                isLeftAllLower = false;
                break;
            }
        }

        if (isLeftAllLower) {
            lowLimit = currentFreq;
            // console.log(`[频率极限计算] 低频极限确定：${lowLimit}Hz（满足左侧全低且高于阈值）`);
            break;
        }
    }

    if (!lowLimit) {
        // console.log("[频率极限计算] 未找到符合条件的低频极限点");
    }

    // 3. 计算高频极限（简化日志）
    let highLimit = null;
    for (let i = refIndex; i < frequencies.length; i++) {
        if (spectrum[i] < threshold) {
            highLimit = i > 0 ? frequencies[i - 1] : null;
            // console.log(`[频率极限计算] 高频极限确定：${highLimit}Hz（前一点点高于阈值）`);
            break;
        }
    }

    if (!highLimit) {
        const maxFreq = frequencies[frequencies.length - 1];
        highLimit = maxFreq;
        // console.log(`[频率极限计算] 高频极限确定：${highLimit}Hz（所有点均高于阈值）`);
    }

    // 最终结果
    // console.log(`[频率极限计算] 完成：低频=${lowLimit}Hz，高频=${highLimit}Hz`);
    return { low: lowLimit, high: highLimit };
}
/**
 * 初始化曲线控制
 */
function initializeCurveControls() {
    const controls = document.querySelectorAll('.curve-toggle');
    controls.forEach(control => {
        control.addEventListener('click', function () {
            const curve = this.dataset.curve;
            curveVisibility[curve] = !curveVisibility[curve];
            this.classList.toggle('active', curveVisibility[curve]);

            if (currentChart) {
                drawFrequencyChart(currentChart.chartData);
            }
        });
    });
}
/**
 * 更新频率极限显示
 */
function updateFrequencyLimits(limits) {
    if (!limits) return;

    const eq15LowLimit = document.getElementById('eq15LowLimit');
    const eq15HighLimit = document.getElementById('eq15HighLimit');
    const eq31LowLimit = document.getElementById('eq31LowLimit');
    const eq31HighLimit = document.getElementById('eq31HighLimit');

    if (eq15LowLimit && eq15HighLimit) {
        eq15LowLimit.textContent = limits.eq_15?.low ?
            Math.round(limits.eq_15.low) + ' Hz' : '-- Hz';
        eq15HighLimit.textContent = limits.eq_15?.high ?
            Math.round(limits.eq_15.high) + ' Hz' : '-- Hz';
    }

    if (eq31LowLimit && eq31HighLimit) {
        eq31LowLimit.textContent = limits.eq_31?.low ?
            Math.round(limits.eq_31.low) + ' Hz' : '-- Hz';
        eq31HighLimit.textContent = limits.eq_31?.high ?
            Math.round(limits.eq_31.high) + ' Hz' : '-- Hz';
    }
}
