function displaySpeakerIssues(issues) {
    const container = document.getElementById('speakerIssues');
    const content = document.getElementById('issuesContent');

    if (!issues || issues.length === 0) {
        container.style.display = 'none';
        return;
    }

    content.innerHTML = '';

    issues.forEach(issue => {
        const issueItem = document.createElement('div');
        issueItem.className = `issue-item ${issue.severity}`;
        issueItem.innerHTML = `
            <div class="issue-title ${issue.severity}">${issue.issue}</div>
            <div class="issue-description">${issue.description}</div>
            <div class="issue-suggestion"><strong>建议:</strong> ${issue.suggestion}</div>
        `;
        content.appendChild(issueItem);
    });

    container.style.display = 'block';

    // 初始化折叠状态
    initializeSpeakerIssuesState();
}


/**
 * 切换音箱问题诊断卡片的展开/收起状态
 */
function toggleSpeakerIssues() {
    const content = document.getElementById('issuesContent');
    const icon = document.getElementById('speakerIssuesIcon');

    speakerIssuesCollapsed = !speakerIssuesCollapsed;

    if (speakerIssuesCollapsed) {
        content.classList.add('collapsed');
        icon.classList.add('collapsed');
        icon.textContent = '▶';
    } else {
        content.classList.remove('collapsed');
        icon.classList.remove('collapsed');
        icon.textContent = '▼';
    }

    // 保存状态到localStorage（可选）
    try {
        localStorage.setItem('speakerIssuesCollapsed', speakerIssuesCollapsed.toString());
    } catch (e) {
        // 忽略localStorage错误
    }
}

/**
 * 初始化音箱问题诊断卡片状态
 */
function initializeSpeakerIssuesState() {
    // 从localStorage恢复状态（可选）
    try {
        const savedState = localStorage.getItem('speakerIssuesCollapsed');
        if (savedState === 'true') {
            speakerIssuesCollapsed = false; // 先设为false，然后调用toggle
            toggleSpeakerIssues();
        }
    } catch (e) {
        // 忽略localStorage错误
    }
}
/**
 * 切换频率范围区域的折叠状态
 */
function toggleFrequencyRangeSection() {
    const content = document.getElementById('frequencyRangeContent');
    const icon = document.getElementById('frequencyRangeIcon');

    if (!content || !icon) {
        console.warn('未找到频率范围折叠元素');
        return;
    }

    frequencyRangeSectionCollapsed = !frequencyRangeSectionCollapsed;

    if (frequencyRangeSectionCollapsed) {
        content.classList.add('collapsed');
        icon.classList.add('collapsed');
        icon.textContent = '▶';
    } else {
        content.classList.remove('collapsed');
        icon.classList.remove('collapsed');
        icon.textContent = '▼';
    }

    // 保存状态到localStorage（可选）
    try {
        localStorage.setItem('frequencyRangeSectionCollapsed', frequencyRangeSectionCollapsed.toString());
    } catch (e) {
        // 忽略localStorage错误
    }

    console.log(`频率范围区域折叠状态: ${frequencyRangeSectionCollapsed ? '折叠' : '展开'}`);
}



/**
 * 切换算法选择区域的折叠状态
 */
function toggleAlgorithmSection() {
    const content = document.querySelector('.algorithm-selector-section .collapsible-content');
    const icon = document.getElementById('algorithmSectionIcon');

    if (!content || !icon) {
        console.warn('未找到算法选择折叠元素');
        return;
    }

    algorithmSectionCollapsed = !algorithmSectionCollapsed;

    if (algorithmSectionCollapsed) {
        content.classList.add('collapsed');
        icon.classList.add('collapsed');
        icon.textContent = '▶';
    } else {
        content.classList.remove('collapsed');
        icon.classList.remove('collapsed');
        icon.textContent = '▼';
    }

    // 保存状态到localStorage（可选）
    try {
        localStorage.setItem('algorithmSectionCollapsed', algorithmSectionCollapsed.toString());
    } catch (e) {
        // 忽略localStorage错误
    }

    console.log(`算法选择区域折叠状态: ${algorithmSectionCollapsed ? '折叠' : '展开'}`);
}


/**
 * 初始化所有折叠区域的状态
 */
function initializeCollapsibleSections() {
    // 恢复算法选择区域的状态
    try {
        const algorithmState = localStorage.getItem('algorithmSectionCollapsed');
        if (algorithmState === 'true') {
            algorithmSectionCollapsed = false; // 先设为false，然后调用toggle
            setTimeout(() => {
                toggleAlgorithmSection();
            }, 100);
        }
    } catch (e) {
        console.warn('恢复算法选择区域状态失败:', e);
    }

    // 恢复频率范围区域的状态
    try {
        const frequencyState = localStorage.getItem('frequencyRangeSectionCollapsed');
        if (frequencyState === 'true') {
            frequencyRangeSectionCollapsed = false; // 先设为false，然后调用toggle
            setTimeout(() => {
                toggleFrequencyRangeSection();
            }, 150);
        }
    } catch (e) {
        console.warn('恢复频率范围区域状态失败:', e);
    }

    console.log('折叠区域状态初始化完成');
}

/**
 * 改进的算法选择器添加函数 - 添加折叠功能
 */
function addSmoothingControlToEQAreaWithCollapse() {
    const eqConsole = document.getElementById('eqConsole');

    // 检查是否已经添加过控件
    if (document.getElementById('algorithmSelector')) {
        return;
    }

    // 创建算法选择器区域 - 可折叠版本
    const algorithmSelectorSection = document.createElement('div');
    algorithmSelectorSection.className = 'eq-section algorithm-selector-section collapsible-section';
    algorithmSelectorSection.style.cssText = 'border-bottom: 2px solid #e9ecef; padding-bottom: 20px; margin-bottom: 25px;';

    algorithmSelectorSection.innerHTML = `
        <div class="collapsible-header" onclick="toggleAlgorithmSection()">
            <h4>EQ算法选择</h4>
            <span class="collapse-icon" id="algorithmSectionIcon">▼</span>
        </div>
        <div class="collapsible-content" id="algorithmSectionContent">
            <div id="algorithmSelector" class="algorithm-selector">
                <div class="algorithm-option">
                    <label class="algorithm-label">
                        <input type="radio" name="eqAlgorithm" value="smoothed" id="algorithmSmoothed" checked>
                        <span class="radio-checkmark"></span>
                        <div class="algorithm-info">
                            <span class="algorithm-title">平滑优化算法</span>
                            <span class="algorithm-desc">减少400Hz以上频段共鸣，听感更自然（推荐）</span>
                        </div>
                    </label>
                </div>
                <div class="algorithm-option">
                    <label class="algorithm-label">
                        <input type="radio" name="eqAlgorithm" value="precise" id="algorithmPrecise">
                        <span class="radio-checkmark"></span>
                        <div class="algorithm-info">
                            <span class="algorithm-title">精确校正算法</span>
                            <span class="algorithm-desc">严格按测量数据校正，适合专业监听</span>
                        </div>
                    </label>
                </div>
            </div>
            <div class="algorithm-actions">
                <button class="btn btn-algorithm" onclick="applySelectedAlgorithm()">应用选择的算法</button>
                <div class="algorithm-status" id="currentAlgorithmStatus">
                    当前：平滑优化算法
                </div>
            </div>
        </div>
    `;

    // 插入到合适位置 - 需要更精确的选择器
    // 找到"数据导出"之后的第一个eq-section
    const allSections = eqConsole.querySelectorAll('.eq-section');
    let targetSection = null;

    // 寻找"目标频率范围"区域作为插入点
    for (let section of allSections) {
        const h4 = section.querySelector('h4');
        if (h4 && h4.textContent.trim() === '目标频率范围') {
            targetSection = section;
            break;
        }
    }

    if (targetSection) {
        // 在"目标频率范围"之前插入
        eqConsole.insertBefore(algorithmSelectorSection, targetSection);
    } else {
        // 如果没找到，插入到第二个位置（数据导出之后）
        const firstEQSection = eqConsole.querySelector('.eq-section:nth-child(2)');
        if (firstEQSection) {
            eqConsole.insertBefore(algorithmSelectorSection, firstEQSection);
        } else {
            eqConsole.appendChild(algorithmSelectorSection);
        }
    }

    // 添加事件监听器
    initializeAlgorithmSelector();

    console.log('算法选择器（可折叠版本）添加完成');
}
