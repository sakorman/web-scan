import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';
import { RenderScheduler } from './render-scheduler';
import { applyPhotoPose, applyPhotoProjection, fitPhoto, type PhotoView } from './camera';

export async function mountViewer(container:HTMLElement,url:string,startWalk=false,onComparisonReady?:(open:((photoIndex?:number)=>void)|null)=>void,evaluationImages?:any[]):Promise<()=>void>{
  const renderer=new THREE.WebGLRenderer({antialias:false,preserveDrawingBuffer:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  renderer.setClearColor(0x0b111c,1);
  renderer.outputColorSpace=THREE.SRGBColorSpace;
  renderer.domElement.setAttribute('aria-label','可交互的三维高斯模型，拖动旋转，滚轮缩放');
  const surface=document.createElement('div');surface.className='viewer-surface';surface.append(renderer.domElement);container.append(surface);
  surface.tabIndex=0;
  const photo=document.createElement('img');photo.className='viewer-reference';photo.alt='当前拍摄视角的去畸变原照片';photo.hidden=true;surface.append(photo);
  const divider=document.createElement('div');
  divider.className='viewer-split-divider';
  divider.setAttribute('role','slider');
  divider.tabIndex=0;
  divider.setAttribute('aria-label','拖动对比原照片与模型');
  divider.setAttribute('aria-valuemin','0');
  divider.setAttribute('aria-valuemax','100');
  divider.setAttribute('aria-valuenow','50');
  divider.setAttribute('aria-valuetext','原片占比 50%');
  divider.hidden=true;
  surface.append(divider);
  const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(60,1,.01,1000);
  let ready=false,controlsMoving=false,splitMode=false,splitRatio=50;
  const applySplit=(pct:number)=>{
    splitRatio=Math.max(0,Math.min(100,Math.round(pct)));
    if(splitMode){
      photo.hidden=false;
      photo.style.clipPath=`inset(0 calc(100% - ${splitRatio}%) 0 0)`;
      divider.hidden=false;
      divider.style.left=`${splitRatio}%`;
      divider.setAttribute('aria-valuenow',String(splitRatio));
      divider.setAttribute('aria-valuetext',`原片占比 ${splitRatio}%`);
    }else{
      divider.hidden=true;
      photo.style.clipPath='';
    }
  };
  let draggingDivider=false;
  const onDividerPointerDown=(e:PointerEvent)=>{
    e.preventDefault();e.stopPropagation();
    draggingDivider=true;
    divider.setPointerCapture(e.pointerId);
    divider.focus({preventScroll:true});
  };
  const onDividerPointerMove=(e:PointerEvent)=>{
    if(!draggingDivider)return;
    e.preventDefault();e.stopPropagation();
    const rect=surface.getBoundingClientRect();
    if(rect.width>0){
      applySplit(((e.clientX-rect.left)/rect.width)*100);
    }
  };
  const onDividerPointerUp=(e:PointerEvent)=>{
    if(draggingDivider){
      draggingDivider=false;
      try{divider.releasePointerCapture(e.pointerId);}catch{}
    }
  };
  const onDividerKeyDown=(e:KeyboardEvent)=>{
    if(e.key==='ArrowLeft'||e.code==='ArrowLeft'||e.key==='ArrowRight'||e.code==='ArrowRight'){
      e.preventDefault();
      e.stopPropagation();
      const delta=(e.key==='ArrowRight'||e.code==='ArrowRight')?5:-5;
      applySplit(splitRatio+delta);
    }
  };
  divider.addEventListener('pointerdown',onDividerPointerDown);
  divider.addEventListener('pointermove',onDividerPointerMove);
  divider.addEventListener('pointerup',onDividerPointerUp);
  divider.addEventListener('pointercancel',onDividerPointerUp);
  divider.addEventListener('keydown',onDividerKeyDown);
  const frames=new RenderScheduler(()=>{
    if(!ready||!container.isConnected)return;
    if(controlsMoving)controlsMoving=controls?.update()===true;
    renderer.render(scene,camera);
    return controlsMoving;
  });
  const requestControlsFrame=()=>{controlsMoving=true;frames.invalidate();};
  // Keep extended precision through the intermediate splat accumulator as well.
  const spark=new SparkRenderer({renderer,enableLod:false,sortRadial:false,accumExtSplats:true,onDirty:frames.invalidate});scene.add(spark);
  const toolbar=document.createElement('div');toolbar.className='viewer-controls';
  toolbar.innerHTML='<button data-mode="orbit">环绕查看</button><button data-mode="walk">室内漫游</button><button data-mode="photo" disabled>拍摄视角</button><button data-mode="screenshot" id="viewer-screenshot-toolbar">保存截图</button><button data-mode="reset">重置视角</button>';
  const cameraBar=document.createElement('div');cameraBar.className='viewer-camera-bar';cameraBar.hidden=true;
  cameraBar.innerHTML='<label>拍摄视角 <select aria-label="选择拍摄视角"></select></label><button class="button secondary" id="viewer-split" aria-pressed="false">分屏对比</button><button class="button secondary" id="viewer-compare" aria-pressed="false">对照原照片</button><button class="button secondary" id="viewer-screenshot">保存截图</button>';
  const select=cameraBar.querySelector('select')!,splitBtn=cameraBar.querySelector<HTMLButtonElement>('#viewer-split')!,compare=cameraBar.querySelector<HTMLButtonElement>('#viewer-compare')!,screenshotBtn=cameraBar.querySelector<HTMLButtonElement>('#viewer-screenshot')!;
  const status=document.createElement('div');status.className='viewer-loading';status.textContent='加载完整高斯模型…';status.setAttribute('role','status');
  container.append(toolbar,cameraBar,status);
  let views:PhotoView[]=[],index=0,mode='orbit',disposed=false,mesh:SplatMesh|undefined;
  let controls:{update:()=>boolean|void;dispose:()=>void}|undefined;
  const selected=()=>views[index];
  const syncVisibility=()=>frames.setPaused(document.hidden||(!splitMode&&!photo.hidden));
  document.addEventListener('visibilitychange',syncVisibility);
  renderer.domElement.addEventListener('webglcontextrestored',frames.invalidate);
  syncVisibility();
  const showToast=(message:string,isError=false,downloadUrl?:string,filename?:string)=>{
    container.querySelector('.viewer-toast')?.remove();
    const toast=document.createElement('div');
    toast.className='viewer-toast'+(isError?' error':'');
    toast.setAttribute('role',isError?'alert':'status');
    toast.setAttribute('aria-live','polite');
    const text=document.createElement('span');
    text.textContent=message;
    toast.append(text);
    if(downloadUrl&&filename){
      const link=document.createElement('a');
      link.href=downloadUrl;
      link.download=filename;
      link.target='_blank';
      link.rel='noopener noreferrer';
      link.textContent='点此在新窗口查看并另存';
      link.className='viewer-toast-link';
      toast.append(link);
    }
    container.append(toast);
    if(window.parent&&window.parent!==window){
      try{
        window.parent.postMessage({
          type:'webscan-screenshot',
          status:isError?'error':'success',
          filename,
          message,
          url:downloadUrl
        },'*');
      }catch{}
    }
    setTimeout(()=>{if(toast.isConnected)toast.remove();},6000);
  };
  const captureScreenshot=()=>{
    try{
      renderer.render(scene,camera);
      const canvas=document.createElement('canvas');
      canvas.width=renderer.domElement.width;
      canvas.height=renderer.domElement.height;
      const ctx=canvas.getContext('2d');
      if(!ctx){showToast('截图初始化失败，请重试',true);return;}
      if(!photo.hidden&&!splitMode&&photo.complete&&photo.naturalWidth){
        ctx.drawImage(photo,0,0,canvas.width,canvas.height);
      }else if(splitMode&&photo.complete&&photo.naturalWidth){
        ctx.drawImage(renderer.domElement,0,0,canvas.width,canvas.height);
        const splitX=Math.round(canvas.width*(splitRatio/100));
        ctx.save();
        ctx.beginPath();
        ctx.rect(0,0,splitX,canvas.height);
        ctx.clip();
        ctx.drawImage(photo,0,0,canvas.width,canvas.height);
        ctx.restore();
        ctx.strokeStyle='#ffffff';
        ctx.lineWidth=Math.max(2,Math.round(2*(renderer.getPixelRatio()||1)));
        ctx.beginPath();
        ctx.moveTo(splitX,0);
        ctx.lineTo(splitX,canvas.height);
        ctx.stroke();
      }else{
        ctx.drawImage(renderer.domElement,0,0,canvas.width,canvas.height);
      }
      const filename=`webscan-${mode==='photo'&&selected()?`photo-${index+1}`:'model'}-${Date.now()}.png`;
      canvas.toBlob(blob=>{
        if(!blob){showToast('截图生成失败，请重试',true);return;}
        const blobUrl=URL.createObjectURL(blob);
        const a=document.createElement('a');
        a.href=blobUrl;
        a.download=filename;
        document.body.append(a);
        a.click();
        a.remove();
        showToast(`已请求下载：${filename}，可在浏览器下载记录中查看`,false,blobUrl,filename);
      },'image/png');
    }catch(err){
      showToast('截图生成失败：'+(err instanceof Error?err.message:'未知错误')+'，请重试',true);
    }
  };
  screenshotBtn.onclick=captureScreenshot;
  const toolbarScreenshot=toolbar.querySelector<HTMLButtonElement>('#viewer-screenshot-toolbar');
  if(toolbarScreenshot)toolbarScreenshot.onclick=captureScreenshot;
  const onSurfaceKeyDown=(e:KeyboardEvent)=>{
    if(mode!=='photo')return;
    if(document.activeElement!==surface&&document.activeElement!==renderer.domElement)return;
    if(e.key==='ArrowLeft'||e.code==='ArrowLeft'){
      e.preventDefault();
      if(index>0){index--;select.value=String(index);change('photo');}
    }else if(e.key==='ArrowRight'||e.code==='ArrowRight'){
      e.preventDefault();
      if(index<views.length-1){index++;select.value=String(index);change('photo');}
    }
  };
  window.addEventListener('keydown',onSurfaceKeyDown);
  const resize=()=>{
    if(disposed)return;
    let width=Math.max(1,container.clientWidth),height=Math.max(1,container.clientHeight);
    if(mode==='photo'&&selected()){({width,height}=fitPhoto(width,height,selected()));}
    surface.style.width=width+'px';surface.style.height=height+'px';renderer.setSize(width,height,false);
    camera.aspect=width/height;camera.updateProjectionMatrix();
    if(mode==='photo'&&selected())applyPhotoProjection(camera,selected());
    frames.invalidate();
  };
  const showPhoto=()=>{
    if(!selected())return;
    applyPhotoPose(camera,selected());
    photo.src=url.replace('/artifacts/gaussians.ply',`/views/${index}`);
    if(splitMode){
      applySplit(splitRatio);
    }else{
      photo.hidden=true;photo.style.clipPath='';divider.hidden=true;
      compare.textContent='对照原照片';compare.setAttribute('aria-pressed','false');
    }
  };
  const change=(requested:string)=>{
    if(requested==='screenshot')return;
    mode=requested==='reset'?mode:requested;controls?.dispose();controls=undefined;controlsMoving=false;
    cameraBar.hidden=mode!=='photo';
    if(mode!=='photo'){
      photo.hidden=true;photo.style.clipPath='';divider.hidden=true;splitMode=false;
      splitBtn.setAttribute('aria-pressed','false');splitBtn.classList.remove('active');
    }
    if((mode==='photo'||mode==='walk')&&selected()){
      showPhoto();
      if(mode==='walk')controls=walkControls(camera,renderer.domElement,requestControlsFrame);
    }else{
      camera.up.set(0,-1,0);camera.position.set(0,-.8,-3.5);camera.lookAt(0,0,0);
      const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=true;orbit.minDistance=.03;orbit.maxDistance=30;orbit.addEventListener('change',requestControlsFrame);controls={update:()=>orbit.update(),dispose:()=>{orbit.removeEventListener('change',requestControlsFrame);orbit.dispose();}};
    }
    toolbar.querySelectorAll<HTMLButtonElement>('button').forEach(button=>{
      if(button.dataset.mode!=='reset'&&button.dataset.mode!=='screenshot'){button.classList.toggle('active',button.dataset.mode===mode);button.setAttribute('aria-pressed',String(button.dataset.mode===mode));}
    });
    syncVisibility();resize();
  };
  toolbar.querySelectorAll<HTMLButtonElement>('button').forEach(button=>{
    if(button.dataset.mode!=='screenshot')button.onclick=()=>change(button.dataset.mode!);
  });
  select.onchange=()=>{index=Number(select.value);change('photo');};
  splitBtn.onclick=()=>{
    splitMode=!splitMode;
    splitBtn.setAttribute('aria-pressed',String(splitMode));
    splitBtn.classList.toggle('active',splitMode);
    if(splitMode){
      applySplit(splitRatio);
      compare.textContent='返回模型';
      compare.setAttribute('aria-pressed','true');
      divider.focus({preventScroll:true});
    }else{
      photo.hidden=true;
      photo.style.clipPath='';
      divider.hidden=true;
      compare.textContent='对照原照片';
      compare.setAttribute('aria-pressed','false');
    }
    syncVisibility();
  };
  compare.onclick=()=>{
    if(splitMode){
      splitMode=false;
      splitBtn.setAttribute('aria-pressed','false');
      splitBtn.classList.remove('active');
      photo.style.clipPath='';
      photo.hidden=true;
      divider.hidden=true;
      compare.textContent='对照原照片';
      compare.setAttribute('aria-pressed','false');
    }else{
      photo.hidden=!photo.hidden;
      compare.textContent=photo.hidden?'对照原照片':'返回模型';
      compare.setAttribute('aria-pressed',String(!photo.hidden));
    }
    syncVisibility();
  };
  const observer=new ResizeObserver(resize);observer.observe(container);resize();
  const cleanup=()=>{
    if(disposed)return;disposed=true;frames.dispose();
    document.removeEventListener('visibilitychange',syncVisibility);
    renderer.domElement.removeEventListener('webglcontextrestored',frames.invalidate);
    window.removeEventListener('keydown',onSurfaceKeyDown);
    divider.removeEventListener('pointerdown',onDividerPointerDown);
    divider.removeEventListener('pointermove',onDividerPointerMove);
    divider.removeEventListener('pointerup',onDividerPointerUp);
    divider.removeEventListener('pointercancel',onDividerPointerUp);
    divider.removeEventListener('keydown',onDividerKeyDown);
    observer.disconnect();controls?.dispose();mesh?.dispose();spark.dispose();renderer.dispose();
    divider.remove();surface.remove();toolbar.remove();cameraBar.remove();status.remove();
  };
  try{
    mesh=new SplatMesh({url,enableLod:false,lod:false,extSplats:true});scene.add(mesh);
    const response=await fetch(url.replace('gaussians.ply','cameras.json'));
    if(response.ok)views=(await response.json()).views??[];
    await mesh.initialized;
    if(!container.isConnected){cleanup();return ()=>{};}
    const evalStems = new Set(
      (evaluationImages ?? []).map(img => {
        const raw = typeof img === 'string' ? img : img?.name ?? '';
        return raw.replace(/\.[^.]+$/, '');
      }).filter(Boolean)
    );
    views.forEach((v,i)=>{
      const stem = (v.image_name ?? '').replace(/\.[^.]+$/, '');
      const isEval = evalStems.has(stem) || evalStems.has(v.image_name ?? '');
      const label = isEval ? `照片 ${i+1}（评估）` : `照片 ${i+1}`;
      const option = new Option(label, String(i));
      select.add(option);
    });
    const calibrated=!!views.length&&views.every(v=>v.width&&v.height&&v.image_name);
    toolbar.querySelector<HTMLButtonElement>('[data-mode="photo"]')!.disabled=!calibrated;
    ready=true;
    change(calibrated?'photo':startWalk&&views.length?'walk':'orbit');
    onComparisonReady?.(calibrated ? (targetPhotoIndex?: number) => {
      if (typeof targetPhotoIndex === 'number') {
        const prefix = `${String(targetPhotoIndex).padStart(4, '0')}-`;
        const found = views.findIndex((v, i) => {
          const name = v.image_name ?? '';
          return name.startsWith(prefix) || name === String(targetPhotoIndex) || i === targetPhotoIndex;
        });
        if (found >= 0) {
          index = found;
          select.value = String(index);
        }
      }
      change('photo');
      if (!splitMode) splitBtn.click();
      divider.focus();
    } : null);
    status.remove();
    frames.invalidate();
    return cleanup;
  }catch(error){cleanup();throw error;}
}

function walkControls(camera:THREE.PerspectiveCamera,canvas:HTMLCanvasElement,invalidate:()=>void){
  const keys=new Set<string>();let dragging=false,x=0,y=0,last=performance.now();
  const localUp=new THREE.Vector3(0,1,0).applyQuaternion(camera.quaternion);
  canvas.tabIndex=0;canvas.focus({preventScroll:true});
  const down=(e:PointerEvent)=>{dragging=true;x=e.clientX;y=e.clientY;canvas.setPointerCapture(e.pointerId);canvas.focus({preventScroll:true});};
  const move=(e:PointerEvent)=>{if(!dragging)return;
    const yaw=new THREE.Quaternion().setFromAxisAngle(localUp,-(e.clientX-x)*.004);
    const pitch=new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1,0,0),-(e.clientY-y)*.004);
    camera.quaternion.premultiply(yaw).multiply(pitch).normalize();x=e.clientX;y=e.clientY;invalidate();
  };
  const up=()=>{dragging=false;};
  const keydown=(e:KeyboardEvent)=>{if(document.activeElement!==canvas)return;if(['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','KeyQ','KeyE'].includes(e.code)){e.preventDefault();if(!keys.size)last=performance.now();keys.add(e.code);invalidate();}};
  const keyup=(e:KeyboardEvent)=>keys.delete(e.code),clear=()=>keys.clear();
  canvas.addEventListener('pointerdown',down);canvas.addEventListener('pointermove',move);canvas.addEventListener('pointerup',up);canvas.addEventListener('pointercancel',up);
  document.addEventListener('visibilitychange',clear);
  window.addEventListener('keydown',keydown);window.addEventListener('keyup',keyup);window.addEventListener('blur',clear);
  return {update:()=>{const now=performance.now(),dt=Math.min(.05,(now-last)/1000);last=now;const f=Number(keys.has('KeyW')||keys.has('ArrowUp'))-Number(keys.has('KeyS')||keys.has('ArrowDown'));const r=Number(keys.has('KeyD')||keys.has('ArrowRight'))-Number(keys.has('KeyA')||keys.has('ArrowLeft'));const u=Number(keys.has('KeyQ'))-Number(keys.has('KeyE'));camera.translateZ(-f*dt*.6);camera.translateX(r*dt*.6);camera.position.addScaledVector(localUp,u*dt*.6);return keys.size>0;},dispose:()=>{canvas.removeEventListener('pointerdown',down);canvas.removeEventListener('pointermove',move);canvas.removeEventListener('pointerup',up);canvas.removeEventListener('pointercancel',up);window.removeEventListener('keydown',keydown);window.removeEventListener('keyup',keyup);window.removeEventListener('blur',clear);document.removeEventListener('visibilitychange',clear);keys.clear();}};
}
