const find = selector => document.querySelector(selector)
const video = find('#map')
const play = find('#play')
const scrub = find('#controls input')
const motion = matchMedia('(prefers-reduced-motion: reduce)')
function start() {
  video.play().catch(() => {
    play.textContent = '▶'
    play.setAttribute('aria-label', 'Play video')
  })
}
function toggle() { video.paused ? start() : video.pause() }
function sync() {
  play.textContent = video.paused ? '▶' : 'Ⅱ'
  play.setAttribute('aria-label', video.paused ? 'Play video' : 'Pause video')
  scrub.value = video.duration ? 1000 * video.currentTime / video.duration : 0
  find('#time').value = '0:' + String(Math.floor(video.currentTime)).padStart(2, '0')
}
video.controls = false
find('#controls').hidden = false
for (const event of ['play', 'pause', 'timeupdate', 'emptied']) video.addEventListener(event, sync)
play.onclick = video.onclick = toggle
scrub.oninput = () => {
  if (video.duration) video.currentTime = scrub.value * video.duration / 1000
}
find('#full').onclick = async () => {
  if (video.webkitEnterFullscreen) video.webkitEnterFullscreen()
  else if (video.requestFullscreen) await video.requestFullscreen()
  else window.open(video.src, '_blank', 'noopener')
}
document.addEventListener('fullscreenchange', () => { video.controls = !!document.fullscreenElement })
function buttons(selector, action) {
  const buttons = document.querySelectorAll(selector)
  for (const button of buttons) button.onclick = () => {
    for (const sibling of buttons) sibling.setAttribute('aria-pressed', String(button === sibling))
    action(button)
  }
}
buttons('[data-clip]', button => {
  const path = 'assets/' + button.dataset.clip
  video.poster = path + '.jpg'
  video.src = path + '.mp4'
  start()
})
if (!motion.matches) start()

// Tables 1 and 2 in the paper, in column order.
const methods = ['MonoGS*','S3PO-GS*','LongSplat*','ARTDECO*','PFGS360†','PanoGS-SLAM']
const results = [
  ['1.37 19.90 0.607 0.551 18.93','0.32 23.11 0.694 0.388 22.62',
   '0.49 23.05 0.728 0.269 22.49','1.09 21.45 0.669 0.418 20.27',
   '0.23 27.46 0.805 0.176 27.13','0.21 28.31 0.828 0.122 27.67'],
  ['2.38 16.94 0.562 0.613 15.84','0.43 21.02 0.648 0.452 20.39',
   '0.65 21.23 0.689 0.322 20.61','1.48 19.21 0.617 0.493 17.94',
   '0.42 25.26 0.732 0.239 25.19','0.29 26.34 0.790 0.164 25.56'],
  ['29.61 16.35 0.507 0.472 15.72','9.96 22.15 0.689 0.319 21.38',
   '11.61 21.47 0.664 0.356 20.44','12.71 20.40 0.653 0.348 19.49',
   '10.52 22.32 0.632 0.339 21.46','7.60 24.80 0.785 0.204 23.76']
]
function benchmark(button) {
  const index = Number(button.dataset.set)
  find('caption').textContent = button.textContent
  const body = find('tbody')
  body.replaceChildren()
  results[index].forEach((row, i) => {
    const tr = body.insertRow()
    for (const value of [methods[i], ...row.split(' ')]) tr.insertCell().textContent = value
  })
  const title = index === 2 ? 'RaR · Aerial views over outdoor scenes.' : 'OB3D · Indoor and outdoor panoramas.'
  const image = find('#views img')
  image.src = find('#views').href = 'assets/sub_' + (index === 2 ? 'rar' : 'ob3d') + '.png'
  image.alt = find('#view-caption').textContent = title + ' Ground truth is shown in the rightmost column.'
}
buttons('[data-set]', benchmark)
benchmark(find('[data-set="0"]'))

const popup = find('dialog')
const large = find('dialog img')
for (const link of document.querySelectorAll('.figure a')) link.onclick = event => {
  if (!popup.showModal || event.metaKey || event.ctrlKey) return
  event.preventDefault()
  large.src = link.href
  large.alt = link.querySelector('img').alt
  large.className = ''
  popup.showModal()
}
large.onclick = () => large.classList.toggle('zoom')
find('dialog button').onclick = () => popup.close()
popup.onclick = event => { if (event.target === popup) popup.close() }
find('#copy').onclick = async () => {
  const code = find('code')
  try {
    await navigator.clipboard.writeText(code.textContent)
    find('#copy').textContent = 'Copied'
  } catch {
    getSelection().selectAllChildren(code)
    find('#copy').textContent = 'Citation selected'
  }
  setTimeout(() => { find('#copy').textContent = 'Copy citation' }, 2400)
}
