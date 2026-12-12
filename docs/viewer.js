(() => {
'use strict'

// Each instanced quad carries the projected ellipse of one anisotropic Gaussian.
// The view convention matches the trajectory export (x right, y down, z forward).
const vertex = `#version 300 es
precision highp float;
precision highp int;
layout(location=0) in vec2 corner;
layout(location=1) in uint index;
uniform highp sampler2D records;
uniform mat3 view;
uniform vec3 pivot;
uniform vec2 viewport;
uniform float distanceToPivot;
uniform float focal;
out vec2 delta;
out vec4 color;
void main() {
  ivec2 p = ivec2(int(index & 511u) * 3, int(index >> 9));
  vec4 center = texelFetch(records, p, 0);
  vec3 pos = view * (center.xyz - pivot) + vec3(0., 0., distanceToPivot);
  gl_Position = vec4(2., 2., 2., 1.);
  if (pos.z < 0.02) return;
  float f = focal / pos.z;
  vec2 uv = pos.xy * f;
  if (any(greaterThan(abs(uv), 0.5 * viewport + vec2(180.)))) return;
  vec4 a = texelFetch(records, p + ivec2(1,0), 0);
  vec4 b = texelFetch(records, p + ivec2(2,0), 0);
  uint rgb = uint(center.w);
  color = vec4(vec3(rgb & 255u, (rgb >> 8) & 255u, rgb >> 16)/255., b.w);
  mat3 covariance = mat3(a.x,a.y,a.z, a.y,a.w,b.x, a.z,b.x,b.y);
  vec3 jx = vec3(f,0.,-uv.x/pos.z) * view;
  vec3 jy = vec3(0.,f,-uv.y/pos.z) * view;
  float xx = dot(jx,covariance*jx) + 0.3;
  float xy = dot(jx,covariance*jy);
  float yy = dot(jy,covariance*jy) + 0.3;
  float mid = (xx+yy)*0.5;
  float r = length(vec2((xx-yy)*0.5,xy));
  vec2 sizes = sqrt(clamp(vec2(mid+r,mid-r),0.3,3600.));
  vec2 axis = abs(xy)>0.00001 ? normalize(vec2(xy,mid+r-xx)) :
              (xx>=yy ? vec2(1.,0.) : vec2(0.,1.));
  delta = corner*3.;
  vec2 pixel = uv + mat2(axis,vec2(-axis.y,axis.x)) * (sizes*delta);
  gl_Position = vec4(pixel*vec2(2.,-2.)/viewport,0.,1.);
}`
const fragment = `#version 300 es
precision highp float;
in vec2 delta;
in vec4 color;
out vec4 pixel;
void main() {
  float alpha = color.a * exp(-0.5 * dot(delta,delta));
  if (alpha < 0.00392) discard;
  pixel = vec4(color.rgb*alpha,alpha);
}`

// Each record uses 17 bytes. Positions are linear, scales logarithmic,
// quaternions use wxyz order and the last four channels store DC color and opacity.
function decode(buffer, count) {
  if (count < 1 || buffer.byteLength !== 17*count) throw Error('Invalid scene length')
  const raw = new Uint8Array(buffer)
  const records = new Float32Array(1536 * Math.ceil(count/512) * 4)
  const xyz = new Float32Array(count*3)
  const scales = Float32Array.from({length:256}, (_,i) => 2**(i/8-42))
  for (let i=0, p=0, t=0; i<count; i++,p+=17,t+=12) {
    for (let k=0;k<3;k++) {
      const j=p+2*k
      records[t+k]=xyz[3*i+k]=(raw[j]+256*raw[j+1])/65535-.5
    }
    records[t+3]=raw[p+13] | raw[p+14]<<8 | raw[p+15]<<16
    records[t+11]=raw[p+16]/255
    const sx=scales[raw[p+6]], sy=scales[raw[p+7]], sz=scales[raw[p+8]]
    const w=raw[p+9]-127.5, x=raw[p+10]-127.5, y=raw[p+11]-127.5, z=raw[p+12]-127.5
    const s=2/(w*w+x*x+y*y+z*z)
    const a=1-s*(y*y+z*z), b=s*(x*y-z*w), c=s*(x*z+y*w)
    const d=s*(x*y+z*w), e=1-s*(x*x+z*z), f=s*(y*z-x*w)
    const g=s*(x*z-y*w), h=s*(y*z+x*w), j=1-s*(x*x+y*y)
    records[t+4]=a*a*sx+b*b*sy+c*c*sz
    records[t+5]=a*d*sx+b*e*sy+c*f*sz
    records[t+6]=a*g*sx+b*h*sy+c*j*sz
    records[t+7]=d*d*sx+e*e*sy+f*f*sz
    records[t+8]=d*g*sx+e*h*sy+f*j*sz
    records[t+9]=g*g*sx+h*h*sy+j*j*sz
  }
  return {xyz,records}
}
function renderer(gl) {
  const program = gl.createProgram()
  for (const [type, source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
    const shader = gl.createShader(type)
    gl.shaderSource(shader,source)
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
    gl.attachShader(program,shader)
    gl.deleteShader(shader)
  }
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  const uniform = key => gl.getUniformLocation(program,key)
  const matrix=uniform('view'), viewport=uniform('viewport'), center=uniform('pivot')
  const distance=uniform('distanceToPivot'), lens=uniform('focal')
  gl.clearColor(.045,.076,.103,1)
  gl.enable(gl.BLEND)
  gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA)
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
  gl.enableVertexAttribArray(0)
  gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW)
  gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0)
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
  gl.enableVertexAttribArray(1)
  gl.vertexAttribIPointer(1,1,gl.UNSIGNED_INT,0,0)
  gl.vertexAttribDivisor(1,1)
  gl.bindTexture(gl.TEXTURE_2D,gl.createTexture())
  for (const filter of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER]) {
    gl.texParameteri(gl.TEXTURE_2D,filter,gl.NEAREST)
  }
  return {
    set(records) {
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,1536,records.length/6144,0,gl.RGBA,gl.FLOAT,records)
      if (gl.getError()!==gl.NO_ERROR) throw Error('Scene upload failed')
    },
    sort(order) { gl.bufferData(gl.ARRAY_BUFFER,order,gl.DYNAMIC_DRAW) },
    draw(basis,focus,zoom,f,width,height,count) {
      gl.viewport(0,0,width,height)
      gl.uniform2f(viewport,width,height)
      gl.uniform1f(distance,zoom)
      gl.uniform1f(lens,f)
      gl.uniform3fv(center,focus)
      gl.uniformMatrix3fv(matrix,false,basis)
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count)
    }
  }
}

const root = document.querySelector('#explorer')
const el = id => root.querySelector('#'+id)
const canvas=el('cloud'), overlay=el('route'), stage=el('stage')
const ctx=overlay.getContext('2d')
const buttons=[...root.querySelectorAll('[data-scene]')]
let gpu, worker, request, scene, current, ready=false, busy=false, pending
let yaw, pitch, zoom, pivot, basis, f, redraw=0, pathPoints=[]
const clamp=(x,min,max)=>Math.min(max,Math.max(min,x))
function reset() {
  if (!scene) return
  yaw=scene.yaw
  pitch=scene.pitch
  zoom=1
  pivot=[0,0,0]
  update()
}
function position() {
  const c=Math.cos(yaw), s=Math.sin(yaw), a=Math.cos(pitch), b=Math.sin(pitch)
  // Column-major rotation. The third row is the sorting direction.
  basis=[c,b*s,-a*s, 0,a,b, s,-b*c,a*c]
}
function sort(forward,xyz) {
  if (busy) {pending=forward;return}
  busy=true
  worker.postMessage({forward,xyz},xyz?[xyz.buffer]:[])
}
function update(rotate=true) {
  if (!scene || !worker) return
  position()
  if (rotate) sort([basis[2],basis[5],basis[8]])
  if (ready && !redraw) redraw=requestAnimationFrame(draw)
}
function draw() {
  redraw=0
  if (!ready) return
  const ratio=Math.min(window.devicePixelRatio||1.0,1500/stage.clientWidth,2)
  const w=Math.round(stage.clientWidth*ratio),h=Math.round(stage.clientHeight*ratio)
  if (!w || !h) return
  if (w!==canvas.width || h!==canvas.height) {
    overlay.width=canvas.width=w
    overlay.height=canvas.height=h
  }
  f=Math.min(.9*w,1.5*h)
  gpu.draw(basis,pivot,zoom,f,w,h,scene.count)
  pathPoints=scene.path.map(p=>{
    const x=p[0]-pivot[0], y=p[1]-pivot[1], z=p[2]-pivot[2]
    const dist=zoom+basis[2]*x+basis[5]*y+basis[8]*z
    return dist<.02?null:[w/2+f*(basis[0]*x+basis[6]*z)/dist,h/2+f*(basis[1]*x+basis[4]*y+basis[7]*z)/dist]
  })
  drawPath()
}
function drawPath() {
  const scale=overlay.width/900
  ctx.clearRect(0,0,overlay.width,overlay.height)
  if (el('path-button').getAttribute('aria-pressed')==='false') return
  ctx.beginPath()
  let connected=false
  for (const p of pathPoints) {
    if (!p) {connected=false;continue}
    if (connected) ctx.lineTo(...p)
    else ctx.moveTo(...p)
    connected=true
  }
  ctx.lineJoin='round'
  ctx.lineCap='round'
  for (const [color,width] of [['#081825ad',4.5],['#70ffdc',2.15]]) {
    ctx.strokeStyle=color
    ctx.lineWidth=width*scale
    ctx.stroke()
  }
  const end=pathPoints[pathPoints.length-1]
  if (!end) return
  ctx.save()
  ctx.translate(...end)
  ctx.scale(scale,scale)
  ctx.fillStyle='#8b421b'
  ctx.strokeStyle='#ffc167'
  ctx.lineWidth=1.9
  ctx.beginPath()
  ctx.arc(0,0,9,0,2*Math.PI)
  ctx.fill()
  ctx.stroke()
  ctx.beginPath()
  ctx.ellipse(0,0,4,9,0,0,2*Math.PI)
  ctx.moveTo(9,0)
  ctx.ellipse(0,0,9,3,0,0,2*Math.PI)
  ctx.stroke()
  ctx.restore()
}
function status(text) {
  el('scene-status').textContent=text
  el('scene-status').hidden=!text
}
function fallback(error) {
  ready=false
  worker?.terminate()
  worker=null
  root.classList.remove('active')
  status('Static preview · Interactive maps require WebGL 2 and a network connection.')
  console.warn(error)
}
async function select(button) {
  request?.abort()
  pointers.clear()
  request=new AbortController()
  const {signal}=request
  worker?.terminate()
  worker=null
  current=button
  scene=pending=null
  busy=ready=false
  root.classList.remove('active')
  for (const tile of buttons) tile.setAttribute('aria-pressed',String(tile===button))
  const src='assets/maps/'+button.dataset.scene
  el('preview').src=src+'.jpg'
  el('preview').alt=button.dataset.caption
  el('scene-label').textContent=button.dataset.caption
  el('count').textContent=''
  status('Loading Gaussian map…')
  try {
    if (!gpu) {
      const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,depth:false})
      if (!gl) throw Error('WebGL 2 unavailable')
      gpu=renderer(gl)
    }
    async function read(ext,type) {
      const response=await fetch(src+ext,{signal})
      if (!response.ok) throw Error('Could not fetch '+src+ext)
      return response[type]()
    }
    const [meta,data]=await Promise.all([read('.json','json'),read('.bin','arrayBuffer')])
    if (signal.aborted) return
    scene=meta
    const {xyz,records}=decode(data,scene.count)
    gpu.set(records)
    worker=new Worker('depth-sort.js')
    worker.onerror=event=>{ if (!signal.aborted) fallback(event.message) }
    worker.onmessage=({data:order})=>{
      if (signal.aborted) return
      gpu.sort(order)
      busy=false
      if (pending) { const next=pending;pending=null;sort(next) }
      if (!ready) {
        ready=true
        status('')
        el('count').textContent=scene.count.toLocaleString('en-US')+' Gaussians'
        root.classList.add('active')
      }
      update(false)
    }
    yaw=scene.yaw; pitch=scene.pitch; zoom=1; pivot=[0,0,0]
    position()
    sort([basis[2],basis[5],basis[8]],xyz)
  } catch (e) { if (!signal.aborted) fallback(e) }
}
canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();request?.abort();gpu=null;fallback('Lost rendering context')})
canvas.addEventListener('webglcontextrestored',()=>select(current))
const pointers=new Map()
function pan(dx,dy) {
  const units=zoom/Math.min(stage.clientWidth*.9,stage.clientHeight*1.5)
  pivot=pivot.map((value,k)=>value-units*(basis[3*k]*dx+basis[3*k+1]*dy))
}
function magnify(factor) {
  zoom=clamp(zoom*factor,.21,2.4)
  update(false)
}
canvas.addEventListener('pointerdown',e=>{
  if (!ready) return
  canvas.setPointerCapture(e.pointerId)
  pointers.set(e.pointerId,e)
})
canvas.addEventListener('pointermove',e=>{
  const last=pointers.get(e.pointerId)
  if (!last || !ready) return
  pointers.set(e.pointerId,e)
  const dx=e.clientX-last.clientX, dy=e.clientY-last.clientY
  if (pointers.size===2) {
    const other=[...pointers.values()].find(p=>p.pointerId!==e.pointerId)
    const gap=p=>Math.max(1,Math.hypot(p.clientX-other.clientX,p.clientY-other.clientY))
    pan(dx/2,dy/2)
    magnify(gap(last)/gap(e))
  } else if (e.shiftKey || (e.buttons & 2)) {
    pan(dx,dy)
    update(false)
  } else {
    yaw-=dx*.008
    pitch=clamp(pitch+dy*.008,.06,1.56)
    update()
  }
})
canvas.onlostpointercapture=e=>pointers.delete(e.pointerId)
canvas.oncontextmenu=e=>e.preventDefault()
canvas.onwheel=e=>{
  if (!ready) return
  e.preventDefault()
  magnify(Math.exp(clamp(e.deltaY*(e.deltaMode ? .04 : .001),-.25,.25)))
}
canvas.onkeydown=e=>{
  if (!ready) return
  if (e.key==='ArrowLeft') yaw-=.1
  else if (e.key==='ArrowRight') yaw+=.1
  else if (e.key==='ArrowDown') pitch-=.1
  else if (e.key==='ArrowUp') pitch+=.1
  else if (e.key==='+' || e.key==='=') magnify(.88)
  else if (e.key==='-') magnify(1.14)
  else if (e.key==='Home') reset()
  else return
  e.preventDefault()
  pitch=clamp(pitch,.06,1.56)
  update()
}
el('home-view').onclick=reset
el('zoom-in').onclick=()=>magnify(.8)
el('zoom-out').onclick=()=>magnify(1.25)
el('path-button').onclick=e=>{
  const btn=e.currentTarget
  btn.setAttribute('aria-pressed',String(btn.getAttribute('aria-pressed')!=='true'))
  drawPath()
}
for (const button of buttons) button.onclick=()=>select(button)
new ResizeObserver(()=>update(false)).observe(stage)
const lazy=new IntersectionObserver(entries=>{
  if (!entries.some(e=>e.isIntersecting)) return
  lazy.disconnect()
  if (!current) select(buttons[0])
},{rootMargin:'300px'})
lazy.observe(root)
})()
