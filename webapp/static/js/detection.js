/**
 * webapp/static/js/detection.js
 * 功能二：长视频微表情检测 前端逻辑
 */

// ────────────────────────────────────────────────────────────
// DOM 元素
// ────────────────────────────────────────────────────────────
const fileInput    = document.getElementById('det-file-input');
const dropZone     = document.getElementById('det-drop-zone');
const fileNameDiv  = document.getElementById('det-file-name');
const submitBtn    = document.getElementById('det-submit-btn');
const progressCard = document.getElementById('det-progress-card');
const progressBar  = document.getElementById('det-progress-bar');
const progressMsg  = document.getElementById('det-progress-msg');
const taskBadge    = document.getElementById('det-task-badge');
const placeholder  = document.getElementById('det-placeholder');
const resultArea   = document.getElementById('det-result-area');
const errorAlert   = document.getElementById('det-error-alert');
const errorMsg     = document.getElementById('det-error-msg');
const ckptSelect   = document.getElementById('det-ckpt-select');
const useCuda      = document.getElementById('det-use-cuda');

let selectedFile = null;
let pollTimer    = null;
let scoreChart = null;   // Chart.js 实例
let clsChart   = null;   // 情绪概率曲线实例

// ────────────────────────────────────────────────────────────
// 检测情绪标签（与后端 DETECTION_EMOTION_NAMES_EN 对应）
// ────────────────────────────────────────────────────────────
const EMOTION_EN = ['Positive', 'Negative', 'Surprise', 'Others', 'Neutral'];
const EMOTION_CN = ['正向',     '负向',     '惊讶',     '其他',    '中性'];
const EMOTION_COLORS = ['#4CAF50','#F44336','#FF9800','#9C27B0','#9E9E9E'];

// ────────────────────────────────────────────────────────────
// 加载 checkpoint 列表
// ────────────────────────────────────────────────────────────
async function loadCheckpoints() {
  try {
    const res  = await fetch('/api/detection/checkpoints');
    const data = await res.json();
    const ckpts = data.checkpoints || [];
    ckptSelect.innerHTML = '';
    if (ckpts.length === 0) {
      ckptSelect.innerHTML = '<option value="">未找到可用模型</option>';
      return;
    }
    ckpts.forEach((c, i) => {
      const opt = document.createElement('option');
      opt.value = c.ckpt_path;
      opt.dataset.configPath = c.config_path || '';  // 与 ckpt 配套的 config yaml
      opt.textContent = c.display_name;
      if (i === 0) opt.selected = true;
      ckptSelect.appendChild(opt);
    });
  } catch (e) {
    ckptSelect.innerHTML = '<option value="">加载失败</option>';
  }
}

// ────────────────────────────────────────────────────────────
// 文件选择 & 拖拽
// ────────────────────────────────────────────────────────────
fileInput.addEventListener('change', () => handleFileSelected(fileInput.files[0]));

dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('drag-over');
});
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  if (e.dataTransfer.files[0]) handleFileSelected(e.dataTransfer.files[0]);
});

function handleFileSelected(file) {
  if (!file) return;
  selectedFile = file;
  const sizeMB = (file.size / 1024 / 1024).toFixed(1);
  fileNameDiv.textContent = `${file.name}  (${sizeMB} MB)`;
  submitBtn.disabled = false;

  // 视频预览
  const previewWrap  = document.getElementById('det-preview-wrap');
  const previewVideo = document.getElementById('det-preview-video');
  if (previewVideo._prevUrl) URL.revokeObjectURL(previewVideo._prevUrl);
  const url = URL.createObjectURL(file);
  previewVideo._prevUrl = url;
  previewVideo.src = url;
  previewWrap.classList.remove('d-none');
}

// ────────────────────────────────────────────────────────────
// 提交检测任务
// ────────────────────────────────────────────────────────────
submitBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  // 重置 UI
  if (pollTimer) clearInterval(pollTimer);
  resultArea.classList.add('d-none');
  errorAlert.classList.add('d-none');
  placeholder.classList.add('d-none');
  progressCard.classList.remove('d-none');
  submitBtn.disabled = true;
  setProgress(0, '上传视频中...');

  const formData = new FormData();
  const selectedOpt = ckptSelect.options[ckptSelect.selectedIndex];
  formData.append('video', selectedFile);
  formData.append('ckpt_path', ckptSelect.value);
  if (selectedOpt && selectedOpt.dataset.configPath) {
    formData.append('config_path', selectedOpt.dataset.configPath);  // 传对应 config
  }
  formData.append('device', useCuda.checked ? 'cuda' : 'cpu');

  try {
    const res  = await fetch('/api/detection/submit', { method: 'POST', body: formData });
    const data = await res.json();

    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);

    const taskId = data.task_id;
    taskBadge.textContent = `Task #${taskId}`;
    setProgress(2, '任务已提交，等待后台处理...');

    // 轮询状态
    pollTimer = setInterval(() => pollStatus(taskId), 1500);

  } catch (e) {
    progressCard.classList.add('d-none');
    placeholder.classList.remove('d-none');
    errorAlert.classList.remove('d-none');
    errorMsg.textContent = '提交失败：' + e.message;
    submitBtn.disabled = false;
  }
});

function setProgress(pct, msg) {
  progressBar.style.width = Math.min(pct, 100) + '%';
  progressMsg.textContent = msg;
}

// ────────────────────────────────────────────────────────────
// 轮询任务状态
// ────────────────────────────────────────────────────────────
async function pollStatus(taskId) {
  try {
    const res  = await fetch(`/api/detection/status/${taskId}`);
    const info = await res.json();

    const pct = Math.round((info.progress || 0) * 100);
    setProgress(pct, info.message || '处理中...');

    if (info.status === 'done') {
      clearInterval(pollTimer);
      setProgress(100, '检测完成！');
      setTimeout(() => fetchAndRenderResult(taskId), 500);
    } else if (info.status === 'error') {
      clearInterval(pollTimer);
      progressCard.classList.add('d-none');
      placeholder.classList.remove('d-none');
      errorAlert.classList.remove('d-none');
      errorMsg.textContent = '检测出错：' + (info.error || info.message);
      submitBtn.disabled = false;
    }
  } catch (e) {
    console.error('轮询状态出错:', e);
  }
}

// ────────────────────────────────────────────────────────────
// 获取并渲染完整结果
// ────────────────────────────────────────────────────────────
async function fetchAndRenderResult(taskId) {
  try {
    const res  = await fetch(`/api/detection/result/${taskId}`);
    const data = await res.json();

    if (data.error || data.status !== 'done') {
      throw new Error(data.error || '结果获取失败');
    }

    progressCard.classList.add('d-none');
    renderResult(data.result);
    submitBtn.disabled = false;

  } catch (e) {
    progressCard.classList.add('d-none');
    placeholder.classList.remove('d-none');
    errorAlert.classList.remove('d-none');
    errorMsg.textContent = '获取结果失败：' + e.message;
    submitBtn.disabled = false;
  }
}

// ────────────────────────────────────────────────────────────
// 渲染检测结果
// ────────────────────────────────────────────────────────────
function renderResult(r) {
  // 统计摘要
  document.getElementById('det-stat-intervals').textContent = r.intervals.length;
  document.getElementById('det-stat-frames').textContent    = r.total_frames;
  document.getElementById('det-stat-fps').textContent       = (r.fps_used || r.original_fps || 0).toFixed(1);
  document.getElementById('det-stat-time').textContent      = r.processing_time;

  // 帧级得分曲线（Chart.js）
  renderScoreChart(r.det_score, r.intervals, r.fps_used || 25);

  // 帧级情绪概率曲线
  renderClsChart(r.cls_probs, r.intervals, r.fps_used || 25);

  // 区间列表
  renderIntervals(r.intervals, r.fps_used || 25);

  resultArea.classList.remove('d-none');
}

function renderScoreChart(detScore, intervals, fps) {
  const canvas = document.getElementById('det-score-chart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');

  // 降采样：帧数超过 2000 时每 N 帧取一点，减少渲染负担
  const maxPoints = 2000;
  let displayScore = detScore;
  let stride = 1;
  if (detScore.length > maxPoints) {
    stride = Math.ceil(detScore.length / maxPoints);
    displayScore = [];
    for (let i = 0; i < detScore.length; i += stride) {
      displayScore.push(detScore[i]);
    }
  }
  const labels = displayScore.map((_, i) => (i * stride).toString());

  // 动态 Y 轴范围：根据实际得分的最大/最小值，两端各留 10% 余量
  const scoreMin   = Math.min(...displayScore);
  const scoreMax   = Math.max(...displayScore);
  const scoreRange = scoreMax - scoreMin || 0.1;  // 防止全相等时 range=0

  // 区间高亮：生成 annotation 插件配置（若没有 annotation 插件则用背景色 dataset 代替）
  // 这里用 additional dataset（filled area）模拟区间高亮
  const intervalDatasets = intervals.map((iv, idx) => {
    const emoIdx  = iv.emotion_idx || 0;
    const color   = EMOTION_COLORS[emoIdx] || '#9E9E9E';
    const startDs = Math.floor(iv.start / stride);
    const endDs   = Math.floor(iv.end   / stride);
    const data = displayScore.map((_, i) => {
      if (i >= startDs && i <= endDs) return 1;
      return null;
    });
    return {
      label:            `区间 #${idx + 1} ${iv.emotion}`,
      data:             data,
      fill:             true,
      backgroundColor:  hexToRgba(color, 0.25),
      borderColor:      hexToRgba(color, 0.0),
      borderWidth:      0,
      pointRadius:      0,
      tension:          0,
      yAxisID:          'yOverlay',
    };
  });

  if (scoreChart) scoreChart.destroy();

  scoreChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label:           '检测得分',
          data:            displayScore,
          borderColor:     '#2196F3',
          backgroundColor: 'rgba(33, 150, 243, 0.08)',
          borderWidth:     1.5,
          pointRadius:     0,
          fill:            true,
          tension:         0.3,
          yAxisID:         'y',
        },
        ...intervalDatasets,
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 400 },
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: {
          display: intervals.length > 0,
          position: 'top',
          labels: { boxWidth: 12, font: { size: 11 } },
        },
        tooltip: {
          callbacks: {
            label: ctx => {
              if (ctx.dataset.yAxisID === 'y') {
                return ` 得分: ${ctx.parsed.y.toFixed(4)}`;
              }
              return null;
            },
          },
          filter: item => item.dataset.yAxisID === 'y',
        },
      },
      scales: {
        x: {
          title: { display: true, text: '帧索引' },
          ticks:  { maxTicksLimit: 12, font: { size: 10 } },
          grid:   { color: 'rgba(0,0,0,0.05)' },
        },
        y: {
          title:   { display: true, text: '检测得分' },
          min:     Math.max(0, scoreMin - (scoreRange * 0.1)),
          max:     Math.min(1, scoreMax + (scoreRange * 0.1)),
          ticks:   { font: { size: 10 } },
          grid:    { color: 'rgba(0,0,0,0.05)' },
        },
        yOverlay: {
          display:  false,
          min:      Math.max(0, scoreMin - (scoreRange * 0.1)),
          max:      Math.min(1, scoreMax + (scoreRange * 0.1)),
          position: 'right',
        },
      },
    },
  });
}

// ────────────────────────────────────────────────────────────
// 帧级情绪概率曲线
// ────────────────────────────────────────────────────────────
function renderClsChart(clsProbs, intervals, fps) {
  const canvas = document.getElementById('det-cls-chart');
  if (!canvas) return;  // canvas 不存在时（旧缓存页面）直接跳过
  const ctx = canvas.getContext('2d');

  if (!clsProbs || clsProbs.length === 0) {
    if (clsChart) { clsChart.destroy(); clsChart = null; }
    return;
  }

  const numClasses = clsProbs[0].length;
  // 降采样（与 det_score 保持一致）
  const maxPoints = 2000;
  let stride = 1;
  let displayProbs = clsProbs;
  if (clsProbs.length > maxPoints) {
    stride = Math.ceil(clsProbs.length / maxPoints);
    displayProbs = [];
    for (let i = 0; i < clsProbs.length; i += stride) {
      displayProbs.push(clsProbs[i]);
    }
  }
  const labels = displayProbs.map((_, i) => (i * stride).toString());

  // 每个情绪类别一条线
  const datasets = [];
  for (let c = 0; c < numClasses; c++) {
    const color = EMOTION_COLORS[c] || '#9E9E9E';
    const label = `${EMOTION_EN[c] || `class_${c}`} / ${EMOTION_CN[c] || ''}`;
    datasets.push({
      label,
      data:        displayProbs.map(row => row[c]),
      borderColor: color,
      backgroundColor: hexToRgba(color, 0.07),
      borderWidth: 1.5,
      pointRadius: 0,
      fill:        false,
      tension:     0.3,
    });
  }

  if (clsChart) clsChart.destroy();

  clsChart = new Chart(ctx, {
    type: 'line',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 400 },
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: {
          display: true,
          position: 'top',
          labels: { boxWidth: 12, font: { size: 11 } },
        },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(3)}`,
          },
        },
      },
      scales: {
        x: {
          title: { display: true, text: '帧索引' },
          ticks:  { maxTicksLimit: 12, font: { size: 10 } },
          grid:   { color: 'rgba(0,0,0,0.05)' },
        },
        y: {
          title: { display: true, text: '概率' },
          min:   0,
          max:   1,
          ticks: { font: { size: 10 }, stepSize: 0.2 },
          grid:  { color: 'rgba(0,0,0,0.05)' },
        },
      },
    },
  });
}

function renderIntervals(intervals, fps) {
  const tbody     = document.getElementById('det-intervals-tbody');
  const noMsg     = document.getElementById('det-no-intervals');
  tbody.innerHTML = '';

  if (!intervals || intervals.length === 0) {
    noMsg.classList.remove('d-none');
    return;
  }
  noMsg.classList.add('d-none');

  intervals.forEach((iv, idx) => {
    const startSec  = (iv.start / fps).toFixed(2);
    const emoIdx    = iv.emotion_idx || 0;
    const color     = EMOTION_COLORS[emoIdx] || '#9E9E9E';
    const emoEnName = iv.emotion || EMOTION_EN[emoIdx] || 'Unknown';
    const emoCnName = EMOTION_CN[emoIdx] || '';
    const gifId     = `iv-gif-${idx}`;

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="ps-3 fw-bold">${idx + 1}</td>
      <td>${iv.start}</td>
      <td>${iv.end}</td>
      <td>${iv.duration_sec.toFixed(3)}</td>
      <td>${startSec}s</td>
      <td>
        <span class="badge rounded-pill" style="background-color:${color}">
          ${emoEnName} / ${emoCnName}
        </span>
      </td>
      <td class="text-center">
        ${iv.clip_url
          ? `<img id="${gifId}" src="${iv.clip_url}" alt="区间${idx+1}"
               style="width:64px;height:64px;object-fit:cover;border-radius:6px;cursor:pointer;
                      border:2px solid ${color};"
               title="点击放大"
               onclick="showGifModal('${iv.clip_url}', '区间 #${idx+1} ${emoEnName}/${emoCnName}', '${color}')">`
          : '<span class="text-muted small">—</span>'
        }
      </td>`;
    tbody.appendChild(tr);
  });
}

// ────────────────────────────────────────────────────────────
// 工具函数
// ────────────────────────────────────────────────────────────
function hexToRgba(hex, alpha) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

// ────────────────────────────────────────────────────────────
// GIF 放大预览 Modal
// ────────────────────────────────────────────────────────────
function showGifModal(src, title, borderColor) {
  // 复用或创建 modal
  let modal = document.getElementById('det-gif-modal');
  if (!modal) {
    modal = document.createElement('div');
    modal.id = 'det-gif-modal';
    modal.style.cssText = `
      display:none; position:fixed; inset:0; z-index:9999;
      background:rgba(0,0,0,0.7); align-items:center; justify-content:center;
      cursor:pointer;`;
    modal.innerHTML = `
      <div style="background:#fff;border-radius:12px;padding:16px;max-width:90vw;text-align:center;cursor:default;"
           onclick="event.stopPropagation()">
        <div id="det-gif-modal-title" style="font-weight:600;margin-bottom:10px;font-size:14px;"></div>
        <img id="det-gif-modal-img" style="max-width:80vw;max-height:70vh;border-radius:8px;" />
        <div class="mt-2">
          <button class="btn btn-sm btn-outline-secondary" onclick="document.getElementById('det-gif-modal').style.display='none'">关闭</button>
        </div>
      </div>`;
    modal.addEventListener('click', () => { modal.style.display = 'none'; });
    document.body.appendChild(modal);
  }
  const img = document.getElementById('det-gif-modal-img');
  img.src = src;
  img.style.border = `3px solid ${borderColor}`;
  document.getElementById('det-gif-modal-title').textContent = title;
  modal.style.display = 'flex';
}

// ────────────────────────────────────────────────────────────
// 初始化
// ────────────────────────────────────────────────────────────
loadCheckpoints();
