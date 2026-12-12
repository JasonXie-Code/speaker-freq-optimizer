"""音箱五频段诊断及频率延伸评估。"""

import numpy as np


class SpeakerDiagnostics:
    def analyze_speaker_issues_5_bands(self, freqs, spectrum_diff):
        """
        5频段音箱问题分析 - 优化版
        分析超低频、低频、中频、高频、超高频的具体问题
        """
        issues = []

        try:
            # 计算各频段的平均偏差和变化特征
            band_analysis = {}

            for band_key, band_info in self.frequency_bands.items():
                freq_min, freq_max = band_info['range']
                band_mask = (freqs >= freq_min) & (freqs <= freq_max)

                if np.any(band_mask):
                    band_spectrum = spectrum_diff[band_mask]
                    band_freqs = freqs[band_mask]

                    # 基础统计
                    avg_level = np.mean(band_spectrum)
                    std_level = np.std(band_spectrum)
                    min_level = np.min(band_spectrum)
                    max_level = np.max(band_spectrum)

                    # 计算频段内的斜率（趋势）
                    if len(band_freqs) > 3:
                        # 线性拟合计算斜率
                        log_freqs = np.log10(band_freqs)
                        slope, _ = np.polyfit(log_freqs, band_spectrum, 1)
                    else:
                        slope = 0

                    band_analysis[band_key] = {
                        'name': band_info['name'],
                        'avg_level': avg_level,
                        'std_level': std_level,
                        'min_level': min_level,
                        'max_level': max_level,
                        'slope': slope,
                        'range_span': max_level - min_level
                    }
                else:
                    # 频段无数据
                    band_analysis[band_key] = {
                        'name': band_info['name'],
                        'avg_level': 0,
                        'std_level': 0,
                        'min_level': 0,
                        'max_level': 0,
                        'slope': 0,
                        'range_span': 0
                    }

            # 分析各频段的具体问题
            self._analyze_sub_bass_issues(band_analysis['sub_bass'], issues)
            self._analyze_bass_issues(band_analysis['bass'], issues)
            self._analyze_midrange_issues(band_analysis['midrange'], issues)
            self._analyze_treble_issues(band_analysis['treble'], issues)
            self._analyze_air_issues(band_analysis['air'], issues)

            # 分析整体平衡性
            self._analyze_overall_balance(band_analysis, issues)

            # 分析驻波和共振问题
            overall_variation = np.std(spectrum_diff)
            if overall_variation > 5:
                issues.append({
                    'severity': 'high',
                    'band': '全频段',
                    'issue': '严重频响波动',
                    'description': f'整体频响波动过大（标准差: {overall_variation:.1f}dB），存在明显驻波或房间声学问题',
                    'suggestion': '检查音箱摆位，调整听音位置，考虑添加低频陷阱和扩散板',
                    'technical_details': f'频响标准差超过5dB阈值，建议声学处理'
                })
            elif overall_variation > 3:
                issues.append({
                    'severity': 'medium',
                    'band': '全频段',
                    'issue': '中等频响不均',
                    'description': f'频响曲线有一定波动（标准差: {overall_variation:.1f}dB）',
                    'suggestion': '尝试调整音箱摆位或听音位置，可考虑轻微声学处理',
                    'technical_details': f'频响标准差{overall_variation:.1f}dB，在可接受范围内但可优化'
                })

            # 如果没有发现明显问题
            if not issues:
                issues.append({
                    'severity': 'good',
                    'band': '全频段',
                    'issue': '音箱表现良好',
                    'description': '各频段表现相对均衡，无明显频响缺陷',
                    'suggestion': '音箱频响特性良好，可根据个人喜好进行微调',
                    'technical_details': '所有频段均在正常范围内'
                })

        except Exception as e:
            print(f"分析音箱问题时出错: {str(e)}")
            issues.append({
                'severity': 'error',
                'band': '系统',
                'issue': '分析失败',
                'description': '无法完成5频段音箱问题分析',
                'suggestion': '请检查音频文件质量或重新录制',
                'technical_details': f'错误信息: {str(e)}'
            })

        return issues

    def _analyze_sub_bass_issues(self, band_data, issues):
        """分析超低频问题 (20-60Hz)"""
        avg = band_data['avg_level']
        std = band_data['std_level']

        if avg < -8:
            issues.append({
                'severity': 'high',
                'band': '超低频',
                'issue': '超低频严重缺失',
                'description': f'超低频段（20-60Hz）平均衰减 {abs(avg):.1f}dB，低频延伸不足',
                'suggestion': '考虑添加低音炮，或检查音箱是否支持超低频输出',
                'technical_details': f'平均电平: {avg:.1f}dB'
            })
        elif avg < -4:
            issues.append({
                'severity': 'medium',
                'band': '超低频',
                'issue': '超低频不足',
                'description': f'超低频段（20-60Hz）平均衰减 {abs(avg):.1f}dB',
                'suggestion': '适当提升低频EQ，或调整音箱与墙面距离',
                'technical_details': f'平均电平: {avg:.1f}dB，可通过EQ适度补偿'
            })

        if std > 4:
            issues.append({
                'severity': 'medium',
                'band': '超低频',
                'issue': '超低频不均匀',
                'description': f'超低频段波动较大（标准差: {std:.1f}dB），可能存在房间模态',
                'suggestion': '调整音箱摆位，避开房间驻波点',
                'technical_details': f'频响标准差: {std:.1f}dB，建议位置调整'
            })

    def _analyze_bass_issues(self, band_data, issues):
        """分析低频问题 (60-250Hz)"""
        avg = band_data['avg_level']
        std = band_data['std_level']
        range_span = band_data['range_span']

        if avg < -6:
            issues.append({
                'severity': 'high',
                'band': '低频',
                'issue': '低频严重不足',
                'description': f'低频段（60-250Hz）平均衰减 {abs(avg):.1f}dB，影响音乐厚度',
                'suggestion': '检查低频扬声器状态，提升低频EQ或增强低频驱动',
                'technical_details': f'平均电平: {avg:.1f}dB，需要显著补偿'
            })
        elif avg < -3:
            issues.append({
                'severity': 'medium',
                'band': '低频',
                'issue': '低频偏弱',
                'description': f'低频段（60-250Hz）平均衰减 {abs(avg):.1f}dB',
                'suggestion': '适当提升低频EQ，增强音乐的力度感',
                'technical_details': f'平均电平: {avg:.1f}dB，建议+2到+4dB补偿'
            })
        elif avg > 4:
            issues.append({
                'severity': 'medium',
                'band': '低频',
                'issue': '低频过量',
                'description': f'低频段（60-250Hz）平均提升 {avg:.1f}dB，声音可能浑浊',
                'suggestion': '适当衰减低频EQ，检查是否靠墙太近造成低频增强',
                'technical_details': f'平均电平: {avg:.1f}dB，建议-2到-3dB衰减'
            })

        if range_span > 8:
            issues.append({
                'severity': 'medium',
                'band': '低频',
                'issue': '低频起伏过大',
                'description': f'低频段内变化幅度达 {range_span:.1f}dB，频响不够平直',
                'suggestion': '使用多点EQ调节平滑低频响应，或改善房间声学',
                'technical_details': f'频段内最大变化: {range_span:.1f}dB'
            })

    def _analyze_midrange_issues(self, band_data, issues):
        """分析中频问题 (250-2000Hz) - 最关键频段"""
        avg = band_data['avg_level']
        std = band_data['std_level']

        if avg < -4:
            issues.append({
                'severity': 'high',
                'band': '中频',
                'issue': '中频明显凹陷',
                'description': f'中频段（250-2000Hz）平均衰减 {abs(avg):.1f}dB，严重影响人声清晰度',
                'suggestion': '检查中频扬声器状态，重点提升中频EQ',
                'technical_details': f'平均电平: {avg:.1f}dB，中频是最关键的听音频段'
            })
        elif avg < -2:
            issues.append({
                'severity': 'medium',
                'band': '中频',
                'issue': '中频偏弱',
                'description': f'中频段（250-2000Hz）平均衰减 {abs(avg):.1f}dB',
                'suggestion': '适当提升中频EQ，改善人声表现',
                'technical_details': f'平均电平: {avg:.1f}dB，建议+1到+3dB补偿'
            })
        elif avg > 4:
            issues.append({
                'severity': 'medium',
                'band': '中频',
                'issue': '中频过于突出',
                'description': f'中频段（250-2000Hz）平均提升 {avg:.1f}dB，可能导致听觉疲劳',
                'suggestion': '适当衰减中频EQ，避免声音过于尖锐',
                'technical_details': f'平均电平: {avg:.1f}dB，建议-2到-3dB衰减'
            })

        if std > 3:
            issues.append({
                'severity': 'medium',
                'band': '中频',
                'issue': '中频不够平滑',
                'description': f'中频段波动较大（标准差: {std:.1f}dB），影响音色一致性',
                'suggestion': '使用多段EQ精细调节中频响应曲线',
                'technical_details': f'频响标准差: {std:.1f}dB，中频需要更平滑的响应'
            })

    def _analyze_treble_issues(self, band_data, issues):
        """分析高频问题 (2000-8000Hz)"""
        avg = band_data['avg_level']
        std = band_data['std_level']
        slope = band_data['slope']

        if avg < -6:
            issues.append({
                'severity': 'high',
                'band': '高频',
                'issue': '高频严重衰减',
                'description': f'高频段（2-8kHz）平均衰减 {abs(avg):.1f}dB，声音缺乏明亮度',
                'suggestion': '检查高音扬声器状态，可能存在老化或损坏',
                'technical_details': f'平均电平: {avg:.1f}dB，高频衰减过多'
            })
        elif avg < -3:
            issues.append({
                'severity': 'medium',
                'band': '高频',
                'issue': '高频偏暗',
                'description': f'高频段（2-8kHz）平均衰减 {abs(avg):.1f}dB',
                'suggestion': '适当提升高频EQ，增加声音明亮度和细节',
                'technical_details': f'平均电平: {avg:.1f}dB，建议+2到+4dB补偿'
            })
        elif avg > 4:
            issues.append({
                'severity': 'medium',
                'band': '高频',
                'issue': '高频过亮',
                'description': f'高频段（2-8kHz）平均提升 {avg:.1f}dB，可能导致刺耳感',
                'suggestion': '适当衰减高频EQ，避免听觉疲劳',
                'technical_details': f'平均电平: {avg:.1f}dB，建议-2到-3dB衰减'
            })

        # 分析高频斜率
        if slope < -15:
            issues.append({
                'severity': 'medium',
                'band': '高频',
                'issue': '高频过度下降',
                'description': f'高频段下降过于陡峭（{slope:.1f}dB/decade）',
                'suggestion': '检查高音扬声器频响特性，考虑使用高频提升EQ',
                'technical_details': f'频率斜率: {slope:.1f}dB/decade'
            })

    def _analyze_air_issues(self, band_data, issues):
        """分析超高频问题 (8000-20000Hz)"""
        avg = band_data['avg_level']

        if avg < -10:
            issues.append({
                'severity': 'low',
                'band': '超高频',
                'issue': '超高频大幅衰减',
                'description': f'超高频段（8-20kHz）平均衰减 {abs(avg):.1f}dB',
                'suggestion': '超高频自然衰减是正常现象，可适度提升增加空气感',
                'technical_details': f'平均电平: {avg:.1f}dB，大部分音箱在此频段都会衰减'
            })
        elif avg > 2:
            issues.append({
                'severity': 'low',
                'band': '超高频',
                'issue': '超高频偏亮',
                'description': f'超高频段（8-20kHz）平均提升 {avg:.1f}dB',
                'suggestion': '超高频过多可能产生噪音感，可适度衰减',
                'technical_details': f'平均电平: {avg:.1f}dB，建议保持自然衰减'
            })

    def _analyze_overall_balance(self, band_analysis, issues):
        """分析整体频段平衡性"""
        # 计算频段间的平衡性
        bass_level = band_analysis['bass']['avg_level']
        mid_level = band_analysis['midrange']['avg_level']
        treble_level = band_analysis['treble']['avg_level']

        # 低频-中频平衡
        bass_mid_diff = bass_level - mid_level
        if bass_mid_diff > 4:
            issues.append({
                'severity': 'medium',
                'band': '整体平衡',
                'issue': '低频过于突出',
                'description': f'低频相对中频高出 {bass_mid_diff:.1f}dB，声音偏厚重',
                'suggestion': '适当衰减低频或提升中频，改善整体平衡',
                'technical_details': f'低频-中频差值: {bass_mid_diff:.1f}dB'
            })
        elif bass_mid_diff < -4:
            issues.append({
                'severity': 'medium',
                'band': '整体平衡',
                'issue': '低频相对不足',
                'description': f'低频相对中频低了 {abs(bass_mid_diff):.1f}dB，声音偏薄',
                'suggestion': '适当提升低频或衰减中频，增加声音厚度',
                'technical_details': f'低频-中频差值: {bass_mid_diff:.1f}dB'
            })

        # 中频-高频平衡
        mid_treble_diff = mid_level - treble_level
        if mid_treble_diff > 4:
            issues.append({
                'severity': 'medium',
                'band': '整体平衡',
                'issue': '声音偏暗',
                'description': f'中频相对高频高出 {mid_treble_diff:.1f}dB，缺乏明亮度',
                'suggestion': '适当提升高频或衰减中频，增加声音明亮度',
                'technical_details': f'中频-高频差值: {mid_treble_diff:.1f}dB'
            })
        elif mid_treble_diff < -4:
            issues.append({
                'severity': 'medium',
                'band': '整体平衡',
                'issue': '声音偏亮',
                'description': f'高频相对中频高出 {abs(mid_treble_diff):.1f}dB，可能过于刺激',
                'suggestion': '适当衰减高频或提升中频，改善听感平衡',
                'technical_details': f'中频-高频差值: {mid_treble_diff:.1f}dB'
            })

    # ========== 全新的EQ算法部分 - 完全重构 ==========

    def find_target_eq_bands(self, eq_freqs, target_freq, tolerance_ratio=0.8):
        """
        找到最接近目标频率的EQ频段
        tolerance_ratio: 容忍度比例，0.8表示目标频率±20%范围内的频段
        """
        target_bands = []
        for i, eq_freq in enumerate(eq_freqs):
            freq_ratio = max(eq_freq / target_freq, target_freq / eq_freq)
            if freq_ratio <= (1 + tolerance_ratio):
                distance = abs(eq_freq - target_freq)
                target_bands.append((i, eq_freq, distance))

        # 按距离排序，最接近的在前
        target_bands.sort(key=lambda x: x[2])
        return target_bands

    def calculate_extension_strategy(self, target_freq, eq_freqs, measured_spectrum, target_spectrum, freqs):
        """
        计算频率延伸策略
        """
        target_bands = self.find_target_eq_bands(eq_freqs, target_freq)

        strategy = {
            'primary_bands': [],      # 主要增强频段
            'support_bands': [],      # 辅助增强频段
            'control_bands': [],      # 需要控制的频段
            'target_freq': target_freq
        }

        if not target_bands:
            return strategy

        # 计算目标频率处的实际需求
        target_idx = np.argmin(np.abs(freqs - target_freq))
        target_correction = target_spectrum[target_idx] - measured_spectrum[target_idx]

        for i, (band_idx, eq_freq, distance) in enumerate(target_bands[:3]):  # 只考虑最接近的3个频段
            if distance < target_freq * 0.3:  # 30%范围内为主要频段
                strategy['primary_bands'].append({
                    'index': band_idx,
                    'freq': eq_freq,
                    'base_gain': target_correction * (1.5 if i == 0 else 1.2),  # 最接近的给最大增益
                    'distance': distance
                })
            else:
                strategy['support_bands'].append({
                    'index': band_idx,
                    'freq': eq_freq,
                    'base_gain': target_correction * 0.8,
                    'distance': distance
                })

        # 找到需要控制的频段（远离目标频率且可能干扰的）
        for i, eq_freq in enumerate(eq_freqs):
            if eq_freq < target_freq * 0.5:  # 远低于目标频率
                strategy['control_bands'].append({
                    'index': i,
                    'freq': eq_freq,
                    'action': 'attenuate',  # 衰减
                    'strength': -2 if eq_freq < target_freq * 0.3 else -1
                })

        return strategy

    def apply_extension_strategy(self, eq_values, strategy):
        """
        应用频率延伸策略到EQ设置
        """
        modified_eq = eq_values.copy()

        # 应用主要增强频段
        for band in strategy['primary_bands']:
            idx = band['index']
            gain = np.clip(band['base_gain'], -12, 12)
            modified_eq[idx] = gain
            print(f"  主要增强: {band['freq']:.1f}Hz = {gain:.1f}dB")

        # 应用辅助增强频段
        for band in strategy['support_bands']:
            idx = band['index']
            gain = np.clip(band['base_gain'], -12, 12)
            modified_eq[idx] = gain
            print(f"  辅助增强: {band['freq']:.1f}Hz = {gain:.1f}dB")

        # 应用控制频段
        for band in strategy['control_bands']:
            idx = band['index']
            if band['action'] == 'attenuate':
                modified_eq[idx] = np.clip(modified_eq[idx] + band['strength'], -12, 12)
                print(f"  频率控制: {band['freq']:.1f}Hz = {modified_eq[idx]:.1f}dB")

        return modified_eq

    def evaluate_extension_performance(self, freqs, corrected_spectrum, target_freq):
        """
        评估频率延伸性能
        """
        try:
            # 找到1kHz和目标频率的索引
            ref_1k_idx = np.argmin(np.abs(freqs - 1000))
            target_idx = np.argmin(np.abs(freqs - target_freq))

            # 计算相对衰减
            ref_level = corrected_spectrum[ref_1k_idx]
            target_level = corrected_spectrum[target_idx]
            actual_attenuation = ref_level - target_level

            # 理想的粉红噪声衰减
            ideal_attenuation = 3 * np.log2(1000 / max(target_freq, 20))

            # 延伸性能评分
            extension_error = abs(actual_attenuation - ideal_attenuation)

            # 如果实际衰减比理想衰减大太多，说明延伸不足
            if actual_attenuation > ideal_attenuation + 6:
                extension_error *= 2  # 加重惩罚

            return {
                'extension_error': extension_error,
                'actual_attenuation': actual_attenuation,
                'ideal_attenuation': ideal_attenuation,
                'target_level': target_level,
                'ref_level': ref_level
            }

        except Exception as e:
            print(f"延伸性能评估失败: {str(e)}")
            return {
                'extension_error': 100,
                'actual_attenuation': 0,
                'ideal_attenuation': 0,
                'target_level': 0,
                'ref_level': 0
            }
