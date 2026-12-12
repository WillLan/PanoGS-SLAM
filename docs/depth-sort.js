// The translation of the orbit camera adds the same depth offset to every
// splat. Only a change of direction requires a new back-to-front sort.
let xyz, depths
const bins = new Uint32Array(65536)
self.onmessage = ({data}) => {
  if (data.xyz) {
    xyz = data.xyz
    depths = new Uint16Array(xyz.length / 3)
  }
  const [x, y, z] = data.forward
  bins.fill(0)
  for (let i = 0, j = 0; i < depths.length; i++, j += 3) {
    // Coordinates are centered in a unit cube, so |depth| <= sqrt(3)/2.
    const depth = (32768 - 37000 * (xyz[j]*x + xyz[j+1]*y + xyz[j+2]*z)) | 0
    bins[depth]++
    depths[i] = depth
  }
  let start = 0
  for (let i = 0; i < bins.length; i++) {
    const count = bins[i]
    bins[i] = start
    start += count
  }
  const order = new Uint32Array(depths.length)
  for (let i = 0; i < depths.length; i++) order[bins[depths[i]]++] = i
  self.postMessage(order, [order.buffer])
}
