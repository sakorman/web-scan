import assert from 'node:assert/strict';
import test from 'node:test';
import { ReconstructionDrafts, defaultDraft, jobForLink, matchesJobTarget, reportPhotoIndex, sampleVideoTimes, formatImportSummary, formatDownloadColorNote, formatDownloadIntro, plyColorDescription, mobileGuideMarkup, viewPhotoOptions, formatAutoSharedCameraNote } from '../.qa/unit/session-state.js';

test('editing a new run survives a rerender with the old completed job config', () => {
  const drafts = new ReconstructionDrafts();
  const oldJob = { backend: 'brush', steps: 6000, max_points: 150000 };
  drafts.get('room', oldJob);
  drafts.switchBackend('room', 'reference');
  drafts.save('room', { backend: 'reference', steps: 60, max_points: 192 });
  assert.deepEqual(drafts.get('room', oldJob), { backend: 'reference', steps: 60, max_points: 192 });
});

test('projects and backend modes keep independent drafts', () => {
  const drafts = new ReconstructionDrafts();
  drafts.save('a', { backend: 'brush', steps: 6000, max_points: 300000 });
  drafts.switchBackend('a', 'reference');
  drafts.save('a', { backend: 'reference', steps: 60, max_points: 192 });
  assert.deepEqual(drafts.get('b', defaultDraft('reference')), defaultDraft('reference'));
  assert.equal(drafts.switchBackend('a', 'brush').steps, 6000);
  assert.equal(drafts.switchBackend('a', 'reference').steps, 60);
});

test('returned drafts cannot mutate saved settings', () => {
  const drafts = new ReconstructionDrafts();
  const exposed = drafts.get('a', defaultDraft('reference'));
  exposed.steps = 999;
  assert.equal(drafts.get('a', defaultDraft('reference')).steps, 120);
});

test('a delayed response cannot update another project or a newer run', () => {
  const request = { sessionId: 'room-a', jobId: 'job-1' };
  assert.equal(matchesJobTarget(request, request), true);
  assert.equal(matchesJobTarget(request, null), false);
  assert.equal(matchesJobTarget(request, { sessionId: 'room-b', jobId: 'job-1' }), false);
  assert.equal(matchesJobTarget(request, { sessionId: 'room-a', jobId: 'job-2' }), false);
});

test('video sampling respects duration and available frame slots',()=>{
  assert.equal(sampleVideoTimes(12,200).length,12);
  assert.equal(sampleVideoTimes(300,200).length,120);
  const times=sampleVideoTimes(20,3);
  assert.equal(times.length,3);
  assert.ok(times.every((t,i)=>t>=0&&t<20&&(i===0||t>times[i-1])));
  assert.deepEqual(sampleVideoTimes(.03,20),[0]);
  for(const duration of [0,Infinity,NaN,301])assert.throws(()=>sampleVideoTimes(duration,20));
  assert.throws(()=>sampleVideoTimes(10,0));
});

test('report photo links require the frozen photo name or a posed import name', () => {
  const frames = [
    {id:'left', metadata:{source:'posed', original_name:'0123-room.JPG'}},
    {id:'right', metadata:{source:'posed', original_name:'window.jpg'}},
  ];
  assert.equal(reportPhotoIndex('0001-right.jpg',frames,false),1);
  assert.equal(reportPhotoIndex('0000-right.jpg',frames,false),-1);
  assert.equal(reportPhotoIndex('0001-old.jpg',frames,false),-1);
  assert.equal(reportPhotoIndex('0123-room.JPG',frames,true),0);
  assert.equal(reportPhotoIndex('window.jpg',frames,true),1);
  assert.equal(reportPhotoIndex('window.jpg',frames,false),-1);
  assert.equal(reportPhotoIndex('0000-left.jpg',frames,true),0);
  assert.equal(reportPhotoIndex('0001-right.png',frames,false),1);
  assert.equal(reportPhotoIndex('0000-left.png',frames,false),0);
  assert.equal(reportPhotoIndex('0123-room.png',frames,true),0);
  assert.equal(reportPhotoIndex('window.png',frames,true),1);
});

test('only project links without a version default to the latest job', () => {
  const jobs = [{id: 'latest'}, {id: 'older'}];
  assert.equal(jobForLink(jobs, null), jobs[0]);
  assert.equal(jobForLink(jobs, 'older'), jobs[1]);
  assert.equal(jobForLink(jobs, 'missing'), null);
  assert.equal(jobForLink(jobs, ''), null);
  assert.equal(jobForLink([], null), null);
});

test('drafts survive page reload across new ReconstructionDrafts instances via storage', () => {
  const store = new Map();
  const mockStorage = {
    getItem: (k) => store.get(k) ?? null,
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  };

  // User edits session A to 1500 steps and 512 resolution in brush mode
  const instance1 = new ReconstructionDrafts(mockStorage);
  instance1.save('session-a', { backend: 'brush', steps: 1500, resolution: 512, max_points: 60000 });

  // User sets session B independently
  instance1.save('session-b', { backend: 'reference', steps: 300, resolution: 96, max_points: 192 });

  // Page reloads: new instance created with the same storage
  const instance2 = new ReconstructionDrafts(mockStorage);
  const reloadedA = instance2.get('session-a', defaultDraft('brush'));
  assert.equal(reloadedA.steps, 1500);
  assert.equal(reloadedA.resolution, 512);
  assert.equal(reloadedA.max_points, 60000);

  const reloadedB = instance2.get('session-b', defaultDraft('reference'));
  assert.equal(reloadedB.steps, 300);
  assert.equal(reloadedB.resolution, 96);

  // Unrelated session C gets its default draft without interference
  const reloadedC = instance2.get('session-c', defaultDraft('brush'));
  assert.equal(reloadedC.steps, 6000);
});

test('formatImportSummary reports added, skipped, and total frames', () => {
  assert.equal(formatImportSummary(8, 0, 8), '导入完成，新增 8 张，现有 8 张照片');
  assert.equal(formatImportSummary(0, 8, 8), '导入完成，新增 0 张，重复 8 张，现有 8 张照片');
  assert.equal(formatImportSummary(1, 1, 10), '导入完成，新增 1 张，重复 1 张，现有 10 张照片');
});

test('download color notes and ply descriptions reflect actual color model', () => {
  // SH0: base colors only (e.g. CPU reference reconstruction)
  assert.equal(plyColorDescription('SH0'), '完整训练产物，保留基础颜色');
  assert.equal(formatDownloadColorNote('SH0'), '模型为相对尺度。splat 与 PLY 均只保留基础颜色。');

  // SH3: 3rd order spherical harmonics (e.g. GPU brush reconstruction)
  assert.equal(plyColorDescription('SH3'), '完整训练产物，保留三阶球谐颜色');
  assert.equal(formatDownloadColorNote('SH3'), '模型为相对尺度。splat 只保留基础颜色，PLY 保留三阶球谐颜色。');

  // Unknown / unrecorded color model: generic non-committal wording
  assert.equal(plyColorDescription(null), '完整训练产物，保留高斯参数');
  assert.equal(plyColorDescription(undefined), '完整训练产物，保留高斯参数');
  assert.equal(formatDownloadColorNote(null), '模型为相对尺度。splat 只保留基础颜色，PLY 保留训练输出的颜色参数。');
  assert.equal(formatDownloadColorNote(undefined), '模型为相对尺度。splat 只保留基础颜色，PLY 保留训练输出的颜色参数。');
});

test('formatDownloadIntro and color notes adapt dynamically to whether SPZ exists', () => {
  const filesWithoutSpz = [
    { name: 'gaussians.ply' },
    { name: 'preview.splat' },
    { name: 'cameras.json' },
    { name: 'report.json' },
  ];
  const introWithoutSpz = formatDownloadIntro(filesWithoutSpz);
  assert.match(introWithoutSpz, /PLY/);
  assert.match(introWithoutSpz, /splat/);
  assert.doesNotMatch(introWithoutSpz, /SPZ/);
  assert.doesNotMatch(formatDownloadColorNote('SH3', false), /SPZ/);

  const filesWithSpz = [
    { name: 'preview.spz' },
    { name: 'gaussians.ply' },
    { name: 'preview.splat' },
    { name: 'cameras.json' },
    { name: 'report.json' },
  ];
  const introWithSpz = formatDownloadIntro(filesWithSpz);
  assert.match(introWithSpz, /SPZ/);
  assert.match(introWithSpz, /PLY/);
  assert.match(formatDownloadColorNote('SH3', true), /SPZ/);
});

test('mobileGuideMarkup renders accessible collapsible details with actionable HTTPS steps', () => {
  const markup = mobileGuideMarkup();
  assert.match(markup, /<details\b[^>]*\bid="mobile-guide-details"/);
  assert.match(markup, /<summary\b[^>]*>查看手机配置步骤<\/summary>/);
  assert.match(markup, /WEBSCAN_ALLOWED_HOSTS=/);
  assert.match(markup, /--cert\b/);
  assert.match(markup, /--key\b/);
  assert.match(markup, /https:\/\/(?:&lt;|<)电脑IP(?:&gt;|>):8787/);
});

test('formatAutoSharedCameraNote displays solved camera model including OPENCV for dense captures', () => {
  assert.equal(
    formatAutoSharedCameraNote({
      cameraModeEffective: 'shared',
      requestedCameraMode: 'auto',
      cameraModel: 'OPENCV',
      registeredImages: 96,
      inputImages: 96,
    }),
    '已识别为同尺寸单相机采集，共享 OPENCV 镜头内参完成定位（96 / 96 张）。',
  );
  assert.equal(
    formatAutoSharedCameraNote({
      cameraModeEffective: 'shared',
      requestedCameraMode: 'auto',
      cameraModel: null,
      registeredImages: 26,
      inputImages: 26,
    }),
    '已识别为同尺寸单相机采集，共享 RADIAL 镜头内参完成定位（26 / 26 张）。',
  );
  assert.equal(
    formatAutoSharedCameraNote({
      cameraModeEffective: 'shared',
      requestedCameraMode: 'auto',
      cameraModel: 'OPENCV',
      retry: {
        attempted: true,
        auto: { registered_images: 70, input_images: 96 },
        shared: { registered_images: 96, input_images: 96 },
      },
    }),
    '自动内参先定位 70 / 96 张，已在同尺寸照片上重试同镜头内参（OPENCV），最终定位 96 / 96 张。',
  );
  assert.equal(
    formatAutoSharedCameraNote({
      cameraModeEffective: 'shared',
      requestedCameraMode: 'shared',
      cameraModel: 'OPENCV',
      registeredImages: 96,
      inputImages: 96,
    }),
    '',
  );
});

test('viewPhotoOptions preserves original album numbering when photos fail localization', () => {
  const frames15 = Array.from({ length: 15 }, (_, i) => ({ id: `f${i}` }));
  // First photo (index 0) unregistered: 14 localized views correspond to photos 2..15.
  const viewsAfterFirstMissing = frames15.slice(1).map((f, idx) => ({
    image_name: `${String(idx + 1).padStart(4, '0')}-${f.id}.jpg`,
  }));
  const options15 = viewPhotoOptions(viewsAfterFirstMissing, { frames: frames15, posed: false });
  assert.equal(options15.length, 14);
  assert.equal(options15[0].label, '照片 2');
  assert.equal(options15[0].index, 0);
  assert.equal(options15[13].label, '照片 15');
  assert.equal(options15[13].index, 13);

  // Middle and tail photos unregistered: 12 frames, photos 2, 10, 11, 12 failed -> 1, 3, 4, 5, 6, 7, 8, 9.
  const frames12 = Array.from({ length: 12 }, (_, i) => ({ id: `p${i}` }));
  const registeredIndices = [0, 2, 3, 4, 5, 6, 7, 8];
  const viewsSparse = registeredIndices.map((idx) => ({
    image_name: `${String(idx).padStart(4, '0')}-${frames12[idx].id}.jpg`,
  }));
  const optionsSparse = viewPhotoOptions(viewsSparse, { frames: frames12, posed: false });
  assert.deepEqual(
    optionsSparse.map((o) => [o.label, o.index]),
    [
      ['照片 1', 0],
      ['照片 3', 1],
      ['照片 4', 2],
      ['照片 5', 3],
      ['照片 6', 4],
      ['照片 7', 5],
      ['照片 8', 6],
      ['照片 9', 7],
    ],
  );

  // Posed import fallback / unmatched views still label sequentially without crashing.
  const posedFrames = [
    { id: 'a', metadata: { source: 'posed', original_name: 'room-02.jpg' } },
    { id: 'b', metadata: { source: 'posed', original_name: 'room-01.jpg' } },
  ];
  const posedOptions = viewPhotoOptions(
    [{ image_name: 'room-01.jpg' }, { image_name: 'room-02.jpg' }],
    { frames: posedFrames, posed: true },
  );
  assert.deepEqual(
    posedOptions.map((o) => [o.label, o.index]),
    [
      ['照片 1', 1],
      ['照片 2', 0],
    ],
  );
});
