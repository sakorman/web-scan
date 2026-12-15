export type Backend = 'reference' | 'cuda' | 'brush';
export type ReconstructionDraft = { backend: Backend; steps: number; max_points: number; resolution?:number; camera_mode?:'auto'|'shared'; evaluation_mode?:'all'|'holdout' };

export function defaultDraft(backend: Backend): ReconstructionDraft {
  return { backend, steps: backend === 'brush' ? 6000 : 120, max_points: backend === 'brush' ? 150000 : 384, resolution: backend === 'brush' ? 1024 : 96, camera_mode: 'auto', evaluation_mode: 'all' };
}

export type StorageLike = {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem?(key: string): void;
};

const DRAFT_STORAGE_PREFIX = 'webscan.draft.';

/** A rerender or a background job response must not overwrite the user's next run. */
export class ReconstructionDrafts {
  private sessions = new Map<string, { backend: Backend; modes: Map<Backend, ReconstructionDraft> }>();
  private storage: StorageLike | null;

  constructor(storage?: StorageLike | null) {
    if (storage !== undefined) {
      this.storage = storage;
    } else {
      try {
        this.storage = typeof globalThis !== 'undefined' && globalThis.sessionStorage ? globalThis.sessionStorage : null;
      } catch {
        this.storage = null;
      }
    }
  }

  private loadStored(session: string): { backend: Backend; modes: Map<Backend, ReconstructionDraft> } | undefined {
    if (!this.storage) return undefined;
    try {
      const raw = this.storage.getItem(DRAFT_STORAGE_PREFIX + session);
      if (!raw) return undefined;
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object' && typeof parsed.backend === 'string' && parsed.modes && typeof parsed.modes === 'object') {
        const modes = new Map<Backend, ReconstructionDraft>();
        for (const [key, val] of Object.entries(parsed.modes)) {
          if (val && typeof val === 'object') {
            modes.set(key as Backend, val as ReconstructionDraft);
          }
        }
        const backend = parsed.backend as Backend;
        if (modes.has(backend)) {
          return { backend, modes };
        }
      }
    } catch {
      // Ignore corrupted or inaccessible storage
    }
    return undefined;
  }

  private persist(session: string, entry: { backend: Backend; modes: Map<Backend, ReconstructionDraft> }): void {
    if (!this.storage) return;
    try {
      const serialized = {
        backend: entry.backend,
        modes: Object.fromEntries(entry.modes.entries()),
      };
      this.storage.setItem(DRAFT_STORAGE_PREFIX + session, JSON.stringify(serialized));
    } catch {
      // Ignore storage write failures
    }
  }

  get(session: string, initial: ReconstructionDraft): ReconstructionDraft {
    let entry = this.sessions.get(session);
    if (!entry) {
      entry = this.loadStored(session);
      if (entry) {
        this.sessions.set(session, entry);
      }
    }
    if (!entry) {
      entry = { backend: initial.backend, modes: new Map([[initial.backend, { ...initial }]]) };
      this.sessions.set(session, entry);
    }
    return { ...entry.modes.get(entry.backend)! };
  }

  save(session: string, draft: ReconstructionDraft): void {
    this.get(session, draft);
    const entry = this.sessions.get(session)!;
    entry.backend = draft.backend;
    entry.modes.set(draft.backend, { ...draft });
    this.persist(session, entry);
  }

  switchBackend(session: string, backend: Backend): ReconstructionDraft {
    let entry = this.sessions.get(session);
    if (!entry) {
      entry = this.loadStored(session);
      if (entry) {
        this.sessions.set(session, entry);
      }
    }
    const draft = entry?.modes.get(backend) ?? defaultDraft(backend);
    this.save(session, draft);
    return { ...draft };
  }
}

export type JobTarget = { sessionId: string; jobId: string };
export function matchesJobTarget(expected: JobTarget, current: JobTarget | null): boolean {
  return expected.sessionId === current?.sessionId && expected.jobId === current?.jobId;
}

export function sampleVideoTimes(duration:number, slots:number):number[]{
  if(!Number.isFinite(duration)||duration<=0||duration>300)throw new Error('请使用 5 分钟以内的有效视频');
  if(!Number.isInteger(slots)||slots<1)throw new Error('照片数量已达到上限');
  const count=Math.min(120,slots,Math.max(1,Math.ceil(duration)));
  const end=Math.max(0,duration-.08);
  return Array.from({length:count},(_,index)=>count===1?0:Math.min(end,index*duration/count));
}

export function reportPhotoIndex(
  name: string,
  frames: ReadonlyArray<{id: string; metadata?: {source?: string; original_name?: string}}>,
  posed: boolean,
): number {
  const normalized = name.replace(/\.png$/i, '.jpg');
  const stem = name.replace(/\.[^.]+$/, '');
  if (posed) {
    const original = frames.findIndex(frame =>
      frame.metadata?.source === 'posed' && (
        frame.metadata.original_name === name ||
        frame.metadata.original_name === normalized ||
        frame.metadata.original_name?.replace(/\.[^.]+$/, '') === stem
      ));
    if (original >= 0) return original;
  }
  return frames.findIndex((frame, index) => {
    const expected = `${String(index).padStart(4, '0')}-${frame.id}.jpg`;
    return name === expected || normalized === expected;
  });
}

export function jobForLink<T extends {id: string}>(jobs: readonly T[], requested: string | null): T | null {
  if (requested === null) return jobs[0] ?? null;
  return jobs.find(job => job.id === requested) ?? null;
}

export function formatImportSummary(added: number, skipped: number, total: number): string {
  if (skipped > 0) {
    return `导入完成，新增 ${added} 张，重复 ${skipped} 张，现有 ${total} 张照片`;
  }
  return `导入完成，新增 ${added} 张，现有 ${total} 张照片`;
}

export function formatDownloadColorNote(colorModel?: string | null, hasSpz: boolean = false): string {
  if (hasSpz) {
    return '模型为相对尺度。SPZ 适合网页快速分享与查看，PLY 保留训练输出的完整颜色与高斯参数。';
  }
  if (colorModel === 'SH0') {
    return '模型为相对尺度。splat 与 PLY 均只保留基础颜色。';
  }
  if (colorModel === 'SH3') {
    return '模型为相对尺度。splat 只保留基础颜色，PLY 保留三阶球谐颜色。';
  }
  return '模型为相对尺度。splat 只保留基础颜色，PLY 保留训练输出的颜色参数。';
}

export function formatDownloadIntro(files: { name: string }[]): string {
  const fileNames = new Set(files.map(f => f.name));
  const hasSpz = Array.from(fileNames).some(name => name.endsWith('.spz'));
  const hasPly = fileNames.has('gaussians.ply') || Array.from(fileNames).some(name => name.endsWith('.ply'));
  const hasSplat = fileNames.has('preview.splat') || Array.from(fileNames).some(name => name.endsWith('.splat'));

  if (hasSpz) {
    return '推荐下载 SPZ 用于网页与分享；如需完整高斯参数或进其他 3DGS 工具精修，请下载 PLY。文件会带上项目名。';
  }
  if (hasPly && hasSplat) {
    return '归档与 SuperSplat 精修首选 PLY（保留完整高斯参数）；轻量网页查看可选 splat。文件会带上项目名。';
  }
  if (hasPly) {
    return '优先下载 PLY，其他 3DGS 工具也能使用。文件会带上项目名，方便区分。';
  }
  return '文件从本机直接传输，下载文件名会带上项目名，方便区分。';
}

export function plyColorDescription(colorModel?: string | null): string {
  if (colorModel === 'SH0') {
    return '完整训练产物，保留基础颜色';
  }
  if (colorModel === 'SH3') {
    return '完整训练产物，保留三阶球谐颜色';
  }
  return '完整训练产物，保留高斯参数';
}

export function mobileGuideMarkup(): string {
  return `<details class="guide-details" id="mobile-guide-details"><summary class="guide-summary">查看手机配置步骤</summary><div class="guide-steps"><ol><li><strong>同一局域网：</strong>确保手机与电脑连接到同一个 Wi-Fi 或局域网络。</li><li><strong>准备 HTTPS 证书：</strong>由于移动浏览器安全限制，调用手机摄像头必须使用受信任的 HTTPS 地址（普通 <code>http://电脑IP:8787</code> 无法调用相机）。准备好有效的证书文件与私钥。</li><li><strong>启动服务：</strong>在电脑端设置允许的主机名并指定证书启动服务：<pre class="code-block"><code>WEBSCAN_ALLOWED_HOSTS=&lt;电脑IP&gt; \\
  .venv/bin/python -m webscan --host 0.0.0.0 \\
  --cert /path/to/trusted-cert.pem --key /path/to/private-key.pem</code></pre></li><li><strong>手机访问：</strong>手机浏览器访问 <code>https://&lt;电脑IP&gt;:8787</code>，授权摄像头权限后即可采集拍摄。</li></ol><p class="guide-note">提示：页面进入后台会自动暂停拍摄，已缓存的照片在返回后继续上传。仅适合本机或受信任局域网使用，请勿直接暴露到公网。</p></div></details>`;
}

export type SharedRetrySummary = {
  attempted?: boolean;
  auto?: { registered_images?: number; input_images?: number };
  shared?: { registered_images?: number; input_images?: number };
};

export type AutoSharedCameraNoteOptions = {
  cameraModeEffective?: string | null;
  requestedCameraMode?: string | null;
  cameraModel?: string | null;
  registeredImages?: number | null;
  inputImages?: number | null;
  retry?: SharedRetrySummary | null;
};

/** Describe auto-promoted shared camera intrinsics using the actual solved model. */
export function formatAutoSharedCameraNote(options: AutoSharedCameraNoteOptions): string {
  if (options.cameraModeEffective !== 'shared' || options.requestedCameraMode !== 'auto') {
    return '';
  }
  const fmt = (n?: number | null) => typeof n === 'number' ? n.toLocaleString('zh-CN') : '—';
  const model = typeof options.cameraModel === 'string' && options.cameraModel.trim()
    ? options.cameraModel.trim()
    : '';
  if (options.retry?.attempted) {
    const auto = options.retry.auto ?? {};
    const shared = options.retry.shared ?? {};
    const modelSuffix = model ? `（${model}）` : '';
    return `自动内参先定位 ${fmt(auto.registered_images)} / ${fmt(auto.input_images)} 张，已在同尺寸照片上重试同镜头内参${modelSuffix}，最终定位 ${fmt(shared.registered_images)} / ${fmt(shared.input_images)} 张。`;
  }
  return `已识别为同尺寸单相机采集，共享 ${model || 'RADIAL'} 镜头内参完成定位（${fmt(options.registeredImages)} / ${fmt(options.inputImages)} 张）。`;
}

export type JobLogResponse = {
  text?: string;
  has_log?: boolean;
  status?: string;
  stage?: string;
  message?: string;
  updated?: number;
};

export type JobLogDescriptor = {
  meta: string;
  body: string;
  hasLog: boolean;
};

const JOB_STATUS_LABELS: Record<string, string> = {
  queued: '排队中',
  running: '重建中',
  succeeded: '已完成',
  failed: '需处理',
  cancelled: '已取消',
};

function formatJobTimestamp(seconds?: number): string {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds)) return '';
  return new Date(seconds * 1000).toLocaleString('zh-CN', { hour12: false });
}

/** Format job log metadata and terminal fallback text for active or historical jobs. */
export function describeJobLog(
  job: {
    id: string;
    status: string;
    message?: string;
    updated?: number;
    config?: Record<string, any>;
    report?: Record<string, any> | null;
  },
  response: JobLogResponse,
): JobLogDescriptor {
  const status = response.status ?? job.status;
  const statusLabel = JOB_STATUS_LABELS[status] ?? status;
  const updatedText = formatJobTimestamp(response.updated ?? job.updated);
  const parts = [`状态：${statusLabel}`];
  if (updatedText) {
    parts.push(`${status === 'succeeded' ? '完成时间' : '更新时间'}：${updatedText}`);
  }
  const steps = job.config?.steps;
  const resolution = job.config?.resolution;
  if (typeof steps === 'number' && typeof resolution === 'number') {
    parts.push(`${steps.toLocaleString('zh-CN')} 步 · ${resolution} 像素`);
  }
  const gaussians = job.report?.gaussians;
  if (status === 'succeeded' && typeof gaussians === 'number') {
    parts.push(`${gaussians.toLocaleString('zh-CN')} 个高斯`);
  }
  const meta = parts.join(' · ');

  const rawText = typeof response.text === 'string' ? response.text.trim() : '';
  if (rawText) {
    return { meta, body: rawText, hasLog: true };
  }

  const detail = (response.message ?? job.message ?? '').trim();
  if (status === 'succeeded') {
    return {
      meta,
      hasLog: false,
      body: `最终状态：已完成${updatedText ? `（完成时间：${updatedText}）` : ''}。\n该历史版本未保留详细过程日志；模型产物与训练报告可正常查看和下载。`,
    };
  }
  if (status === 'failed') {
    return {
      meta,
      hasLog: false,
      body: `最终状态：重建失败${updatedText ? `（时间：${updatedText}）` : ''}。\n该版本未保留详细过程日志。${detail ? `\n失败说明：${detail}` : ''}`,
    };
  }
  if (status === 'cancelled') {
    return {
      meta,
      hasLog: false,
      body: `最终状态：已取消${updatedText ? `（时间：${updatedText}）` : ''}。\n该版本未保留详细过程日志。`,
    };
  }
  if (status === 'queued') {
    return { meta, hasLog: false, body: '任务正在排队中，尚未开始输出日志。' };
  }
  return { meta, hasLog: false, body: '任务正在运行，暂时还没有日志输出。' };
}
