/**
 * webapp/static/js/recognition.js
 * 功能一：短片段微表情识别 前端逻辑
 */

// ────────────────────────────────────────────────────────────
// DOM 元素
// ────────────────────────────────────────────────────────────
const fileInput     = document.getElementById('rec-file-input');
const dropZone      = document.getElementById('rec-drop-zone');
const fileNameDiv   = document.getElementById('rec-file-name');
const submitBtn     = document.getElementById('rec-submit-btn');
const progressCard  = document.getElementById('rec-progress-card');
const progressBar   = document.getElementById('rec-progress-bar');
const progressMsg   = document.getElementById('rec-progress-msg');
const placeholder   = document.getElementById('rec-placeholder');
const resultArea    = document.getElementById('rec-result-area');
const errorAlert    = document.getElementById('rec-error-alert');
const errorMsg      = document.getElementById('rec-error-msg');
const ckptSelect    = document.getElementById('rec-ckpt-select');
const useCuda       = document.getElementById('rec-use-cuda');

let selectedFile = null;

// ────────────────────────────────────────────────────────────
// 初始化：加载可用 checkpoint 列表
// ────────────────────────────────────────────────────────────
async function loadCheckpoints() {
  try {
    const res = await fetch('/api/recognition/checkpoints');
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
      opt.textContent = c.display_name;
      if (i === 0) opt.selected = true;
      ckptSelect.appendChild(opt);
    });
  } catch (e) {
    ckptSelect.innerHTML = '<option value="">加载失败</option>';
    console.error('加载 checkpoint 失败:', e);
  }
}

// ────────────────────────────────────────────────────────────
// 文件选择 & 拖拽
// ────────────────────────────────────────────────────────────
fileInput.addEventListener('change', () => {
  handleFileSelected(fileInput.files[0]);
});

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
  const file = e.dataTransfer.files[0];
  if (file) handleFileSelected(file);
});

function handleFileSelected(file) {
  if (!file) return;
  selectedFile = file;
  const sizeKB = (file.size / 1024).toFixed(1);
  fileNameDiv.textContent = `${file.name}  (${sizeKB} KB)`;
  submitBtn.disabled = false;

  // 视频预览
  const previewWrap = document.getElementById('rec-preview-wrap');
  const previewVideo = document.getElementById('rec-preview-video');
  if (previewVideo._prevUrl) URL.revokeObjectURL(previewVideo._prevUrl);
  const url = URL.createObjectURL(file);
  previewVideo._prevUrl = url;
  previewVideo.src = url;
  previewWrap.classList.remove('d-none');
}

// ────────────────────────────────────────────────────────────
// 提交识别请求
// ────────────────────────────────────────────────────────────
submitBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  // 显示进度
  progressCard.classList.remove('d-none');
  placeholder.classList.add('d-none');
  resultArea.classList.add('d-none');
  errorAlert.classList.add('d-none');
  submitBtn.disabled = true;

  setProgress(5, '上传视频中...');

  const formData = new FormData();
  formData.append('video', selectedFile);
  formData.append('ckpt_path', ckptSelect.value);
  formData.append('device', useCuda.checked ? 'cuda' : 'cpu');

  try {
    setProgress(15, '正在预处理（人脸裁剪 + 顶点检测 + 特征提取）...');
    const res = await fetch('/api/recognition/infer', {
      method: 'POST',
      body: formData,
    });

    const data = await res.json();

    if (!res.ok || data.error) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }

    setProgress(100, '识别完成！');
    setTimeout(() => {
      progressCard.classList.add('d-none');
      renderResult(data);
    }, 600);

  } catch (e) {
    progressCard.classList.add('d-none');
    errorAlert.classList.remove('d-none');
    errorMsg.textContent = '识别失败：' + e.message;
    placeholder.classList.remove('d-none');
    submitBtn.disabled = false;
  }
});

function setProgress(pct, msg) {
  progressBar.style.width = pct + '%';
  progressMsg.textContent = msg;
}

// ────────────────────────────────────────────────────────────
// 渲染结果
// ────────────────────────────────────────────────────────────
function renderResult(data) {
  const emotionLabel = document.getElementById('rec-emotion-label');
  const emotionCn    = document.getElementById('rec-emotion-cn');
  const confidence   = document.getElementById('rec-confidence');
  const resultMain   = document.getElementById('rec-result-main');

  // 情绪标签：英文大标题 + 中文副标题
  emotionLabel.textContent = data.emotion;
  emotionCn.textContent    = data.emotion_cn;
  confidence.textContent   = (data.confidence * 100).toFixed(1) + '%';

  // 根据情绪设置左边框颜色
  resultMain.style.borderLeft = `5px solid ${data.color || '#0d6efd'}`;

  // 元数据：badge 小标签，自然 flex-wrap
  document.getElementById('rec-meta').innerHTML = [
    `<span class="badge bg-light text-dark border fw-normal"><i class="bi bi-film me-1 text-muted"></i>总帧数 <b>${data.total_frames}</b></span>`,
    `<span class="badge bg-light text-dark border fw-normal"><i class="bi bi-speedometer2 me-1 text-muted"></i>FPS <b>${(data.fps || 0).toFixed(1)}</b></span>`,
    `<span class="badge bg-light text-dark border fw-normal"><i class="bi bi-play-circle me-1 text-muted"></i>Onset 第 <b>${data.onset_frame_idx + 1}</b> 帧</span>`,
    `<span class="badge bg-light text-dark border fw-normal"><i class="bi bi-star me-1 text-muted"></i>Apex 第 <b>${data.apex_frame_idx + 1}</b> 帧</span>`,
    `<span class="badge bg-light text-dark border fw-normal"><i class="bi bi-clock me-1 text-muted"></i>耗时 <b>${data.processing_time}s</b></span>`,
  ].join('');

  // 概率条：标签左对齐，中/英文同行，进度条右侧填充
  const probBars = document.getElementById('rec-prob-bars');
  probBars.innerHTML = '';
  (data.probabilities || []).forEach(p => {
    const pct = (p.probability * 100).toFixed(1);
    const isMax = p.label_id === data.probabilities
      .reduce((a, b) => a.probability > b.probability ? a : b).label_id;
    probBars.innerHTML += `
      <div class="d-flex align-items-center mb-2">
        <div style="width:140px; flex-shrink:0;">
          <span class="small fw-semibold">${p.emotion_cn}</span>
          <span class="small text-muted ms-1">/ ${p.emotion_en}</span>
        </div>
        <div class="flex-grow-1 progress mx-2" style="height:16px; border-radius:5px;">
          <div class="progress-bar ${isMax ? 'bg-primary' : 'bg-secondary bg-opacity-50'}"
               style="width:${pct}%; border-radius:5px; font-size:0.7rem; font-weight:600; line-height:16px;">
            ${pct}%
          </div>
        </div>
      </div>`;
  });

  // 帧图像
  document.getElementById('rec-onset-img').src = data.onset_img_b64;
  document.getElementById('rec-apex-img').src  = data.apex_img_b64;
  document.getElementById('rec-flow-img').src  = data.flow_img_b64;
  document.getElementById('rec-onset-info').textContent = `第 ${data.onset_frame_idx + 1} 帧（起始帧）`;
  document.getElementById('rec-apex-info').textContent  = `第 ${data.apex_frame_idx + 1} 帧（顶点帧）`;

  // 顶点帧检测过程可视化（Farneback 光应变曲线）
  const apexVizCard = document.getElementById('rec-apex-viz-card');
  const apexVizImg  = document.getElementById('rec-apex-viz-img');
  const apexVizModalImg = document.getElementById('rec-apex-viz-modal-img');
  if (data.apex_viz_b64) {
    apexVizImg.src = data.apex_viz_b64;
    apexVizModalImg.src = data.apex_viz_b64;
    apexVizCard.classList.remove('d-none');

    // 点击小图打开模态框放大
    apexVizImg.onclick = () => {
      new bootstrap.Modal(document.getElementById('apexVizModal')).show();
    };
  } else {
    apexVizCard.classList.add('d-none');
  }

  resultArea.classList.remove('d-none');
  submitBtn.disabled = false;
}

// ────────────────────────────────────────────────────────────
// 初始化
// ────────────────────────────────────────────────────────────
loadCheckpoints();
