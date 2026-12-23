// The icon renderer on the graphics card: every step of `composite` in iconrender.rs as a compute pass, doing the same sums
// pixel by pixel. All the pictures of one render are planes (premultiplied r, g, b, a) of one buffer; a pass reads and writes
// the planes its parameters name.

struct Params {
    n: u32,
    // the side of the raster `place` reads
    m: u32,
    dst: u32,
    src: u32,
    src2: u32,
    src3: u32,
    src4: u32,
    // where the raster and the mask are in `data` (in u32 words)
    data_off: u32,
    mask_off: u32,
    has_mask: u32,
    // the first of the four peaks of this layer: the slope of the glass, the slope of the bevel, and the rows it covers when
    // `tr_span` is 0 (`rows`: the picture's side less the first one, and the one past the last)
    pk: u32,
    blend: u32,
    // blur: the radius of the box; bevel: bit 0 the bevel, bit 1 the inner shade; shadow: chromatic
    r: u32,
    flag: u32,
    dy: u32,
    at_x: i32,
    at_y: i32,
    // where this picture's planes start in `planes`
    base: u32,
    // ... and its planes of alpha alone in `alphas`
    abase: u32,
    _pad2: u32,
    opacity: f32,
    see_through: f32,
    glow: f32,
    shadow_amount: f32,
    bevel: f32,
    inner_shadow: f32,
    specular: f32,
    bend_out: f32,
    bend_in: f32,
    dispersion: f32,
    lx: f32,
    ly: f32,
    sharp01: f32,
    edge_line: f32,
    soft_light: f32,
    rim: f32,
    sheen: f32,
    scale: f32,
    off_x: f32,
    off_y: f32,
    top_r: f32,
    top_g: f32,
    top_b: f32,
    plate_top: f32,
    bot_r: f32,
    bot_g: f32,
    bot_b: f32,
    plate_span: f32,
    fade: f32,
    edge_sharp: f32,
    tr_top: f32,
    tr_span: f32,
    hue_mix: f32,
    edge_dark: f32,
    inner_dark: f32,
    exterior: f32,
    fringe: f32,
    _pe0: f32,
    _pe1: f32,
    _pe2: f32,
    _pe3: f32,
    _pe4: f32,
    _pe5: f32,
    _pe6: f32,
}

// one dispatch does the same pass for several pictures: the parameters of each, and which one this group works on
@group(0) @binding(0) var<uniform> ps: array<Params, 64>;
var<private> z: u32;
// planes of alpha alone (the layer's, and its blurs): what a pass takes is mostly the memory it reads and writes, and most
// need no more than this of a layer
@group(0) @binding(5) var<storage, read_write> alphas: array<f32>;
@group(0) @binding(1) var<storage, read_write> planes: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> peaks: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> data: array<u32>;
@group(0) @binding(4) var<storage, read_write> outp: array<u32>;

// what the 3D tracer's kernels (solid/kernel.rs) left: a 3D object (4 numbers a point) and its shadow (3 a point)
@group(0) @binding(6) var<storage, read> shot: array<f32>;
@group(0) @binding(7) var<storage, read> shade: array<f32>;

fn at(k: u32, i: u32) -> u32 {
    return ps[z].base + k * ps[z].n * ps[z].n + i;
}

fn aat(k: u32, i: u32) -> u32 {
    return ps[z].abase + k * ps[z].n * ps[z].n + i;
}

fn mask(i: u32) -> f32 {
    if ps[z].has_mask == 0u {
        return 1.0;
    }
    return bitcast<f32>(data[ps[z].mask_off + i]);
}

fn ease(t: f32) -> f32 {
    let u = clamp(t, 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}

// (pow of 0 is not defined in WGSL)
fn spow(x: f32, y: f32) -> f32 {
    return select(0.0, pow(x, y), x > 0.0);
}

// Buf::sample: bilinear, clamped to the picture
fn bilinear(k: u32, xf: f32, yf: f32) -> vec4<f32> {
    let n = ps[z].n;
    let nf = f32(n);
    let x = clamp(xf, 0.0, nf - 1.001);
    let y = clamp(yf, 0.0, nf - 1.001);
    let x0 = u32(x);
    let y0 = u32(y);
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    let b = ps[z].base + k * n * n;
    return planes[b + y0 * n + x0] * (1.0 - fx) * (1.0 - fy) + planes[b + y0 * n + x0 + 1u] * fx * (1.0 - fy) + planes[b + (y0 + 1u) * n + x0] * (1.0 - fx) * fy + planes[b + (y0 + 1u) * n + x0 + 1u] * fx * fy;
}

// the same on a plane of alpha
fn bilinear_a(k: u32, xf: f32, yf: f32) -> f32 {
    let n = ps[z].n;
    let nf = f32(n);
    let x = clamp(xf, 0.0, nf - 1.001);
    let y = clamp(yf, 0.0, nf - 1.001);
    let x0 = u32(x);
    let y0 = u32(y);
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    let b = ps[z].abase + k * n * n;
    return alphas[b + y0 * n + x0] * (1.0 - fx) * (1.0 - fy) + alphas[b + y0 * n + x0 + 1u] * fx * (1.0 - fy) + alphas[b + (y0 + 1u) * n + x0] * (1.0 - fx) * fy + alphas[b + (y0 + 1u) * n + x0 + 1u] * fx * fy;
}

fn blend_channel(mode: u32, cb: f32, cs: f32) -> f32 {
    switch mode {
        case 1u: { return cb * cs; }
        case 2u: { return cb + cs - cb * cs; }
        case 3u: {
            if cb <= 0.5 {
                return 2.0 * cb * cs;
            }
            return 1.0 - 2.0 * (1.0 - cb) * (1.0 - cs);
        }
        case 4u: { return min(cb, cs); }
        case 5u: { return max(cb, cs); }
        case 6u: { return min(cb + cs, 1.0); }
        default: { return cs; }
    }
}

// `put` of iconrender.rs: colour `cs` of alpha `a` over pixel `i` of plane `k`
fn put(k: u32, i: u32, cs: vec3<f32>, a: f32, mode: u32) {
    if a <= 0.0 {
        return;
    }
    let j = at(k, i);
    let d = planes[j];
    let ab = d.w;
    var o = d;
    for (var c = 0u; c < 3u; c++) {
        let pm = d[c];
        let cb = select(0.0, clamp(pm / ab, 0.0, 1.0), ab > 0.0);
        o[c] = (1.0 - ab) * a * cs[c] + (1.0 - a) * pm + ab * a * blend_channel(mode, cb, cs[c]);
    }
    o.w = a + ab - a * ab;
    planes[j] = o;
}

fn peak(k: u32, least: f32) -> f32 {
    return max(bitcast<f32>(atomicLoad(&peaks[k])), least);
}

@compute @workgroup_size(8, 8)
fn zero(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    planes[at(ps[z].dst, g.y * ps[z].n + g.x)] = vec4<f32>(0.0);
}

@compute @workgroup_size(8, 8)
fn copy(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    planes[at(ps[z].dst, i)] = planes[at(ps[z].src, i)];
}

// place_at: the raster (straight alpha, m x m, in `data`) premultiplied, with its top left corner at (at_x, at_y), cut by the mask
@compute @workgroup_size(8, 8)
fn place(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let sx = i32(g.x) - ps[z].at_x;
    let sy = i32(g.y) - ps[z].at_y;
    let m = i32(ps[z].m);
    var v = vec4<f32>(0.0);
    if sx >= 0 && sy >= 0 && sx < m && sy < m {
        let c = unpack4x8unorm(data[ps[z].data_off + u32(sy * m + sx)]);
        v = vec4<f32>(c.rgb * c.a, c.a) * mask(i);
    }
    planes[at(ps[z].dst, i)] = v;
}

// the plate: a gradient from top to bottom, cut by the mask
@compute @workgroup_size(8, 8)
fn plate(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let t = clamp((f32(g.y) + 0.5 - ps[z].plate_top) / ps[z].plate_span, 0.0, 1.0);
    let c = mix(vec3<f32>(ps[z].top_r, ps[z].top_g, ps[z].top_b), vec3<f32>(ps[z].bot_r, ps[z].bot_g, ps[z].bot_b), t);
    let a = mask(i);
    planes[at(ps[z].dst, i)] = vec4<f32>(c * a, a);
}

// transform: scaled by `scale` about the centre and moved by (off_x, off_y)
@compute @workgroup_size(8, 8)
fn transform(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let nf = f32(ps[z].n);
    let c = nf / 2.0;
    let s = max(ps[z].scale, 0.01);
    let sx = (f32(g.x) + 0.5 - c - ps[z].off_x) / s + c - 0.5;
    let sy = (f32(g.y) + 0.5 - c - ps[z].off_y) / s + c - 0.5;
    var v = vec4<f32>(0.0);
    if !(sx < -1.0 || sy < -1.0 || sx > nf || sy > nf) {
        v = bilinear(ps[z].src, sx, sy);
    }
    planes[at(ps[z].dst, i)] = v;
}

@compute @workgroup_size(8, 8)
fn mask_mul(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    planes[at(ps[z].dst, i)] *= mask(i);
}

// the rows the layer (src) covers, for the gradient of the translucency
@compute @workgroup_size(8, 8)
fn rows(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    if planes[at(ps[z].src, g.y * ps[z].n + g.x)].w > 0.0 {
        atomicMax(&peaks[ps[z].pk + 2u], ps[z].n - g.y);
        atomicMax(&peaks[ps[z].pk + 3u], g.y + 1u);
    }
}

// the alpha of plane src into alpha plane dst; copy_alpha: one alpha plane into another
@compute @workgroup_size(8, 8)
fn take_alpha(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    alphas[aat(ps[z].dst, i)] = planes[at(ps[z].src, i)].w;
}

@compute @workgroup_size(8, 8)
fn copy_alpha(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    alphas[aat(ps[z].dst, i)] = alphas[aat(ps[z].src, i)];
}

// one box pass of `blur` along the rows: the mean over the box, what lies outside the picture counting as nothing. The result
// is written turned over (rows become columns), so the next pass, the same again, goes down the columns and turns it back.
// A workgroup reads its piece of the row once into `tile`, with the box's reach on either side.
const TILE_REACH: u32 = 256u;
var<workgroup> tile: array<vec4<f32>, 576>;

@compute @workgroup_size(64, 1, 1)
fn blur(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    z = w.z;
    let n = ps[z].n;
    let r = ps[z].r;
    let y = w.y;
    let x0 = w.x * 64u;
    let row = ps[z].base + ps[z].src * n * n + y * n;
    if r <= TILE_REACH {
        for (var k = l.x; k < 64u + 2u * r; k += 64u) {
            let xi = i32(x0 + k) - i32(r);
            var v = vec4<f32>(0.0);
            if xi >= 0 && xi < i32(n) {
                v = planes[row + u32(xi)];
            } else if ps[z].flag == 1u {
                // (the picture goes on past its edge as it is there)
                v = planes[row + u32(clamp(xi, 0, i32(n) - 1))];
            }
            tile[k] = v;
        }
    }
    workgroupBarrier();
    let x = x0 + l.x;
    if x >= n || y >= n { return; }
    var sum = vec4<f32>(0.0);
    if r <= TILE_REACH {
        for (var j = 0u; j <= 2u * r; j++) {
            sum += tile[l.x + j];
        }
    } else {
        let lo = max(x, r) - r;
        let hi = min(x + r, n - 1u);
        for (var j = lo; j <= hi; j++) {
            sum += planes[row + j];
        }
    }
    var count = 2u * r + 1u;
    if ps[z].flag == 2u {
        // (the mean of what lies in the picture alone)
        count = min(x + r, n - 1u) - (max(x, r) - r) + 1u;
    }
    planes[at(ps[z].dst, x * n + y)] = max(sum / f32(count), vec4<f32>(0.0));
}

// the same on planes of alpha
var<workgroup> tile_a: array<f32, 576>;

@compute @workgroup_size(64, 1, 1)
fn blur_a(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    z = w.z;
    let n = ps[z].n;
    let r = ps[z].r;
    let y = w.y;
    let x0 = w.x * 64u;
    let row = ps[z].abase + ps[z].src * n * n + y * n;
    if r <= TILE_REACH {
        for (var k = l.x; k < 64u + 2u * r; k += 64u) {
            let xi = i32(x0 + k) - i32(r);
            var v = 0.0;
            if xi >= 0 && xi < i32(n) {
                v = alphas[row + u32(xi)];
            }
            tile_a[k] = v;
        }
    }
    workgroupBarrier();
    let x = x0 + l.x;
    if x >= n || y >= n { return; }
    var sum = 0.0;
    if r <= TILE_REACH {
        for (var j = 0u; j <= 2u * r; j++) {
            sum += tile_a[l.x + j];
        }
    } else {
        let lo = max(x, r) - r;
        let hi = min(x + r, n - 1u);
        for (var j = lo; j <= hi; j++) {
            sum += alphas[row + j];
        }
    }
    alphas[aat(ps[z].dst, x * n + y)] = max(sum / f32(2u * r + 1u), 0.0);
}

// the whole `blur` across the rows in one pass, for pictures of up to 512 pixels: a workgroup takes one row into `row_a`
// and runs the three box passes there (the passes across and down commute, so all three across come first), then writes the
// row turned over as a column; the same again goes down the columns. (Each pixel sums its whole box: a running sum, a piece
// of the row to a thread, was slower on an RTX 3050. The time goes to reading and writing the planes.)
var<workgroup> row_a: array<vec4<f32>, 512>;
var<workgroup> row_b: array<vec4<f32>, 512>;

@compute @workgroup_size(256, 1, 1)
fn blur_row(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    z = w.z;
    let n = ps[z].n;
    let r = ps[z].r;
    let y = w.x;
    if y >= n { return; }
    let norm = 1.0 / f32(2u * r + 1u);
    let row = ps[z].base + ps[z].src * n * n + y * n;
    for (var x = l.x; x < n; x += 256u) {
        row_a[x] = planes[row + x];
    }
    workgroupBarrier();
    for (var pass_ = 0u; pass_ < 3u; pass_++) {
        for (var x = l.x; x < n; x += 256u) {
            let lo = max(x, r) - r;
            let hi = min(x + r, n - 1u);
            var sum = vec4<f32>(0.0);
            if pass_ == 1u {
                for (var j = lo; j <= hi; j++) {
                    sum += row_b[j];
                }
                row_a[x] = max(sum * norm, vec4<f32>(0.0));
            } else {
                for (var j = lo; j <= hi; j++) {
                    sum += row_a[j];
                }
                row_b[x] = max(sum * norm, vec4<f32>(0.0));
            }
        }
        workgroupBarrier();
    }
    for (var x = l.x; x < n; x += 256u) {
        planes[at(ps[z].dst, x * n + y)] = row_b[x];
    }
}

// the same on planes of alpha, for pictures of up to 2048 pixels (a number a pixel: a longer row fits in the group's memory)
var<workgroup> row_c: array<f32, 2048>;
var<workgroup> row_d: array<f32, 2048>;

@compute @workgroup_size(256, 1, 1)
fn blur_row_a(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    z = w.z;
    let n = ps[z].n;
    let r = ps[z].r;
    let y = w.x;
    if y >= n { return; }
    let norm = 1.0 / f32(2u * r + 1u);
    let row = ps[z].abase + ps[z].src * n * n + y * n;
    for (var x = l.x; x < n; x += 256u) {
        row_c[x] = alphas[row + x];
    }
    workgroupBarrier();
    for (var pass_ = 0u; pass_ < 3u; pass_++) {
        for (var x = l.x; x < n; x += 256u) {
            let lo = max(x, r) - r;
            let hi = min(x + r, n - 1u);
            var sum = 0.0;
            if pass_ == 1u {
                for (var j = lo; j <= hi; j++) {
                    sum += row_d[j];
                }
                row_c[x] = max(sum * norm, 0.0);
            } else {
                for (var j = lo; j <= hi; j++) {
                    sum += row_c[j];
                }
                row_d[x] = max(sum * norm, 0.0);
            }
        }
        workgroupBarrier();
    }
    for (var x = l.x; x < n; x += 256u) {
        alphas[aat(ps[z].dst, x * n + y)] = row_d[x];
    }
}

// ... and for those of more than 256: a thread takes a strip of pixels, sums the whole box of the first only and from there adds
// what comes into it and takes off what leaves it; and a group takes as many rows as fit in its memory, so that they are written
// side by side. (Either alone was no faster on an RTX 3050; both take 60% of the time at 1024 pixels.)
@compute @workgroup_size(256, 1, 1)
fn blur_strip_a(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    z = w.z;
    let n = ps[z].n;
    let r = ps[z].r;
    let q = clamp(2048u / n, 1u, 16u);
    let y0 = w.x * q;
    if y0 >= n { return; }
    let rows = min(q, n - y0);
    let all = rows * n;
    let strip = max((n * q) / 256u, 1u);
    let norm = 1.0 / f32(2u * r + 1u);
    let src = ps[z].abase + ps[z].src * n * n + y0 * n;
    for (var i = l.x; i < all; i += 256u) {
        row_c[i] = alphas[src + i];
    }
    workgroupBarrier();
    for (var pass_ = 0u; pass_ < 3u; pass_++) {
        for (var from_ = l.x * strip; from_ < all; from_ += 256u * strip) {
            var sum = 0.0;
            for (var i = from_; i < min(from_ + strip, all); i++) {
                let x = i % n;
                if pass_ == 1u {
                    if i == from_ || x == 0u {
                        sum = 0.0;
                        for (var j = max(x, r) - r; j <= min(x + r, n - 1u); j++) {
                            sum += row_d[i - x + j];
                        }
                    }
                    row_c[i] = max(sum * norm, 0.0);
                    if x + r + 1u < n { sum += row_d[i + r + 1u]; }
                    if x >= r { sum -= row_d[i - r]; }
                } else {
                    if i == from_ || x == 0u {
                        sum = 0.0;
                        for (var j = max(x, r) - r; j <= min(x + r, n - 1u); j++) {
                            sum += row_c[i - x + j];
                        }
                    }
                    row_d[i] = max(sum * norm, 0.0);
                    if x + r + 1u < n { sum += row_c[i + r + 1u]; }
                    if x >= r { sum -= row_c[i - r]; }
                }
            }
        }
        workgroupBarrier();
    }
    let dst = ps[z].abase + ps[z].dst * n * n + y0;
    for (var i = l.x; i < all; i += 256u) {
        let x = i / rows;
        let y = i % rows;
        alphas[dst + x * n + y] = row_d[y * n + x];
    }
}

// the slope of the blurred shape (in .w of src): which way the edge faces and how steep the glass is there
@compute @workgroup_size(8, 8)
fn hill(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    let n = ps[z].n;
    if g.x >= n || g.y >= n { return; }
    let b = ps[z].abase + ps[z].src * n * n;
    let x = g.x;
    let y = g.y;
    let gx = alphas[b + y * n + min(x + 1u, n - 1u)] - alphas[b + y * n + max(x, 1u) - 1u];
    let gy = alphas[b + min(y + 1u, n - 1u) * n + x] - alphas[b + (max(y, 1u) - 1u) * n + x];
    let l = sqrt(gx * gx + gy * gy);
    var nrm = vec2<f32>(0.0, -1.0);
    if l > 1e-7 {
        nrm = vec2<f32>(-gx / l, -gy / l);
    }
    // .w: how much of the lens fits in the shape (none in a stroke thinner than it); ps[z].fade is the lens's width here
    let deep = bilinear_a(ps[z].src, f32(x) - nrm.x * ps[z].fade * 0.8, f32(y) - nrm.y * ps[z].fade * 0.8);
    planes[at(ps[z].dst, y * n + x)] = vec4<f32>(nrm, l, ease((deep - 0.55) / 0.3));
    if l > 0.0 {
        atomicMax(&peaks[ps[z].pk], bitcast<u32>(l));
    }
}

// the slope of the rounded edge of a bevel
@compute @workgroup_size(8, 8)
fn bevel_slope(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    let n = ps[z].n;
    if g.x >= n || g.y >= n { return; }
    let b = ps[z].abase + ps[z].src * n * n;
    let x = g.x;
    let y = g.y;
    let gx = (alphas[b + y * n + min(x + 1u, n - 1u)] - alphas[b + y * n + max(x, 1u) - 1u]) * 0.5;
    let gy = (alphas[b + min(y + 1u, n - 1u) * n + x] - alphas[b + (max(y, 1u) - 1u) * n + x]) * 0.5;
    planes[at(ps[z].dst, y * n + x)] = vec4<f32>(gx, gy, 0.0, 0.0);
    let l = sqrt(gx * gx + gy * gy);
    if l > 0.0 {
        atomicMax(&peaks[ps[z].pk + 1u], bitcast<u32>(l));
    }
}

// the layer's own colour glowing round it (src: the layer blurred)
@compute @workgroup_size(8, 8)
fn glow(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let b = planes[at(ps[z].src, i)];
    let sv = b.w;
    let a = clamp(sv * ps[z].glow * 0.9, 0.0, 1.0) * mask(i);
    if a <= 0.0 { return; }
    let sa = max(sv, 1e-4);
    put(ps[z].dst, i, clamp(b.rgb / sa, vec3<f32>(0.0), vec3<f32>(1.0)), a, 0u);
}

// a shadow under the layer (src: the layer blurred), `dy` pixels down
@compute @workgroup_size(8, 8)
fn shadow(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    let n = ps[z].n;
    if g.x >= n || g.y >= n || g.y < ps[z].dy { return; }
    let i = g.y * n + g.x;
    let under = (g.y - ps[z].dy) * n + g.x;
    var b = vec4<f32>(0.0);
    // (in the layer's own colours: `src` is a whole plane; else one of alpha)
    if ps[z].flag != 0u {
        b = planes[at(ps[z].src, under)];
    } else {
        b.w = alphas[aat(ps[z].src, under)];
    }
    let sv = b.w;
    var a = max((sv - 0.01) * 1.0101, 0.0) * ps[z].shadow_amount * 0.5;
    a *= ease(f32(min(min(g.x, n - 1u - g.x), min(g.y, n - 1u - g.y))) / ps[z].fade);
    a *= mask(i);
    if a <= 0.0 { return; }
    var c = vec3<f32>(0.03, 0.06, 0.14);
    if ps[z].flag != 0u {
        let base = b.rgb / max(sv, 1e-4);
        let l = 0.3 * base.r + 0.59 * base.g + 0.11 * base.b;
        c = clamp((vec3<f32>(l) + (base - vec3<f32>(l)) * 1.4) * 0.7, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    put(ps[z].dst, i, c, a, 0u);
}

// what is behind the glass frosted (src: it blurred; src2: the layer)
@compute @workgroup_size(8, 8)
fn frost(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let w = clamp(alphas[aat(ps[z].src2, i)], 0.0, 1.0);
    if w > 0.0 {
        let j = at(ps[z].dst, i);
        var v = planes[at(ps[z].src, i)];
        // (over a picture that fills its square: the blur takes in nothing from beyond the edge, and is no thinner for it)
        if ps[z].flag != 0u && v.w > 1e-4 {
            v = v / v.w;
        }
        planes[j] = mix(planes[j], v, w);
    }
}

// what is behind the glass bent at its edge (src: a copy of it; src2: the layer; src3: the slope)
@compute @workgroup_size(8, 8)
fn bend_behind(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let w = clamp(alphas[aat(ps[z].src2, i)], 0.0, 1.0);
    if w <= 0.0 { return; }
    let h = planes[at(ps[z].src3, i)];
    let s = h.z / peak(ps[z].pk, 1e-6);
    let k2 = s * s * h.w;
    if k2 <= 0.0 { return; }
    let d = -h.xy * ps[z].bend_out * k2;
    let x = f32(g.x);
    let y = f32(g.y);
    let vr = bilinear(ps[z].src, x + d.x * (1.0 + 0.1 * ps[z].dispersion), y + d.y * (1.0 + 0.1 * ps[z].dispersion));
    let vg = bilinear(ps[z].src, x + d.x, y + d.y);
    let vb = bilinear(ps[z].src, x + d.x * (1.0 - 0.1 * ps[z].dispersion), y + d.y * (1.0 - 0.1 * ps[z].dispersion));
    let j = at(ps[z].dst, i);
    planes[j] = mix(planes[j], vec4<f32>(vr.x, vg.y, vb.z, vg.w), w);
}

// the glass bends its own picture at the edges (src: the layer; src3: the slope; dst: another plane, the layer from then on)
@compute @workgroup_size(8, 8)
fn inner_bend(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    var own = planes[at(ps[z].src, i)];
    let la = own.w;
    if la > 0.0 {
        let h = planes[at(ps[z].src3, i)];
        let s = h.z / peak(ps[z].pk, 1e-6);
        let k2 = s * s * h.w;
        if k2 > 0.0 {
            let v = bilinear(ps[z].src, f32(g.x) - h.x * ps[z].bend_in * k2, f32(g.y) - h.y * ps[z].bend_in * k2);
            let w = ease((v.w / max(la, 1e-4) - 0.3) / 0.6);
            if v.w > 1e-4 && w > 0.0 {
                own = vec4<f32>(mix(own.rgb, v.rgb / v.w * la, w), la);
            }
        }
    }
    planes[at(ps[z].dst, i)] = own;
}

// the layer itself (src) put on
@compute @workgroup_size(8, 8)
fn put_layer(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let l = planes[at(ps[z].src, i)];
    if l.w <= 0.0 { return; }
    // the translucency is a gradient down the layer: opaque at the top, see-through at the bottom
    var top = ps[z].tr_top;
    var span = ps[z].tr_span;
    if span == 0.0 && ps[z].see_through > 0.0 {
        top = f32(ps[z].n - atomicLoad(&peaks[ps[z].pk + 2u]));
        span = max(f32(atomicLoad(&peaks[ps[z].pk + 3u])) - top, 1.0);
    }
    let row = clamp((f32(g.y) + 0.5 - top) / max(span, 1.0), 0.0, 1.0);
    let see = clamp(1.0 - ps[z].see_through * row, 0.0, 1.0);
    put(ps[z].dst, i, l.rgb / l.w, clamp(l.w * ps[z].opacity * see, 0.0, 1.0), ps[z].blend);
}

// the bevel and the shade inside along the edge (src: the layer; src2: the bevel's slope; src3: the layer blurred)
@compute @workgroup_size(8, 8)
fn bevel(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let a = alphas[aat(ps[z].src, i)];
    if a <= 0.0 { return; }
    let j = at(ps[z].dst, i);
    var acc = planes[j];
    let da = acc.w;
    if (ps[z].flag & 1u) != 0u {
        let bp = peak(ps[z].pk + 1u, 1e-4);
        let s = planes[at(ps[z].src2, i)].xy / bp;
        let edge = clamp(length(s), 0.0, 1.0);
        let facing = -(s.x * ps[z].lx + s.y * ps[z].ly);
        let v = clamp(facing, -1.0, 1.0) * spow(edge, 0.7) * ps[z].bevel * ease(a) * ps[z].opacity;
        for (var k = 0u; k < 3u; k++) {
            let c = acc[k];
            acc[k] = select(max(c * (1.0 + v * 0.7), 0.0), mix(c, da, min(v * 0.6, 0.8)), v > 0.0);
        }
    }
    if (ps[z].flag & 2u) != 0u {
        let edge = spow(clamp(2.0 * (1.0 - alphas[aat(ps[z].src3, i)]), 0.0, 1.0), 1.5);
        let v = clamp(edge * ps[z].inner_shadow * ease(a) * ps[z].opacity * 0.55, 0.0, 0.8);
        acc = vec4<f32>(acc.rgb * (1.0 - v), acc.w);
    }
    planes[j] = acc;
}

// light on the edges and the sheen across the glass (src: the layer; src2: the slope; src3, src4: the layer blurred wide
// and a little)
@compute @workgroup_size(8, 8)
fn specular(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    let n = ps[z].n;
    if g.x >= n || g.y >= n { return; }
    let i = g.y * n + g.x;
    let a = alphas[aat(ps[z].src, i)];
    if a <= 0.0 && ps[z].exterior <= 0.0 { return; }
    let nrm = planes[at(ps[z].src2, i)].xy;
    // (in a stroke thinner than the lens the lens's slope is that of both edges at once, and light by it is patches: there
    // the edge faces as the fine line does, and there is no soft light)
    let thick = planes[at(ps[z].src2, i)].w;
    var nd = nrm.x * ps[z].lx + nrm.y * ps[z].ly;
    if thick < 1.0 {
        let l0 = aat(ps[z].src4, 0u);
        let right = l0 + g.y * n + min(g.x + 1u, n - 1u);
        let left = l0 + g.y * n + max(g.x, 1u) - 1u;
        let below = l0 + min(g.y + 1u, n - 1u) * n + g.x;
        let above = l0 + (max(g.y, 1u) - 1u) * n + g.x;
        let d = vec2<f32>(alphas[right] - alphas[left], alphas[below] - alphas[above]);
        let l = length(d);
        nd = mix(select(0.0, -(d.x * ps[z].lx + d.y * ps[z].ly) / max(l, 1e-9), l > 1e-4), nd, thick);
    }
    let edge = clamp((2.0 * (1.0 - alphas[aat(ps[z].src4, i)]) - 0.5) * ps[z].edge_sharp + 0.5, 0.0, 1.0);
    let halo = clamp(2.0 * (1.0 - alphas[aat(ps[z].src3, i)]), 0.0, 1.0) * (1.0 - 0.7 * ps[z].sharp01) * thick;
    let spec = spow(max(nd, 0.0), 1.6) + spow(max(-nd, 0.0), 2.4) * 0.65;
    let j = at(ps[z].dst, i);
    let acc = planes[j];
    let da = acc.w;
    var lum = 0.0;
    if da > 1e-4 {
        lum = (0.299 * acc.r + 0.587 * acc.g + 0.114 * acc.b) / da;
    }
    let rim_k = 1.0 + (0.3 - 1.0) * ease((lum - 0.35) / 0.45);
    let light = rim_k * (edge * (0.15 + 0.55 * spec) * (0.55 + 1.3 * ps[z].sharp01) * ps[z].edge_line + halo * (0.055 + 0.075 * spec) * ps[z].soft_light) * ps[z].rim;
    let dark = min(0.05 * halo * (1.0 - min(spec, 1.0)) * ps[z].rim, 0.12);
    let nf = f32(n);
    let px = f32(g.x) / nf - 0.5;
    let py = f32(g.y) / nf - 0.5;
    let sh = clamp(0.5 - (px * ps[z].lx + py * ps[z].ly) * 0.9, 0.0, 1.0);
    let sheen = sh * sh * ps[z].sheen;
    // white added, or a screen by a power that keeps the glass's colour (hue_mix blends them); the edges away from the
    // light then get a power darkening that deepens the colour
    var base = acc.rgb;
    var lit = base;
    if da > 1e-4 {
        // deeper in its own colour along the whole edge, inside it, under the light put on after
        let inner = 1.0 + ps[z].inner_dark * edge * (0.5 + 0.5 * (1.0 - min(spec, 1.0)));
        if inner > 1.0 {
            base = da * pow(clamp(acc.rgb / da, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(inner));
        }
        let added = base + vec3<f32>(da * (light + sheen));
        let u = clamp(base / da, vec3<f32>(0.0), vec3<f32>(1.0));
        let screened = da * (vec3<f32>(1.0) - pow(vec3<f32>(1.0) - u, vec3<f32>(1.0 + 16.0 * (light + sheen))));
        lit = mix(added, screened, ps[z].hue_mix);
        let deepen = 1.0 + ps[z].edge_dark * edge * (1.0 - min(spec, 1.0));
        if deepen > 1.0 {
            lit = da * pow(clamp(lit / da, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(deepen));
        }
    } else {
        lit = base + vec3<f32>(da * (light + sheen));
    }
    lit = clamp(lit - vec3<f32>(da * dark), vec3<f32>(0.0), vec3<f32>(da));
    var out = acc.rgb;
    if a > 0.0 {
        out = mix(acc.rgb, lit, min(a, 1.0));
    }
    // the exterior light: the same edge line again on the outer side of the edge, on what lies under the glass
    let line = alphas[aat(ps[z].src4, i)];
    if ps[z].exterior > 0.0 && a < 1.0 && da > 0.0 && line > 0.0 {
        let band = spow(clamp(2.0 * line, 0.0, 1.0) * (1.0 - max(a, 0.0)), 1.5);
        let spec_o = spow(max(nd, 0.0), 1.6) + spow(max(-nd, 0.0), 2.4) * 0.65;
        let light_o = min(band * (0.15 + 0.55 * spec_o) * (0.55 + 1.3 * ps[z].sharp01) * ps[z].edge_line * ps[z].rim * ps[z].exterior * 1.3, 1.0);
        out = clamp(out + (vec3<f32>(da) - out) * light_o, vec3<f32>(0.0), vec3<f32>(da));
    }
    planes[j] = vec4<f32>(out, da);
}

// the coloured fringe of a lens: warm on the outer side of the edge, cool on its inner side (src: the layer blurred a
// little; src2: the slope, when flag is 1)
@compute @workgroup_size(8, 8)
fn fringe(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    let n = ps[z].n;
    if g.x >= n || g.y >= n { return; }
    let i = g.y * n + g.x;
    let v = alphas[aat(ps[z].src, i)];
    let j = at(ps[z].dst, i);
    let acc = planes[j];
    let da = acc.w;
    if v <= 0.02 || v >= 0.98 || da <= 0.0 { return; }
    let out = ease((v - 0.08) / 0.3) * (1.0 - ease((v - 0.42) / 0.16));
    let inn = ease((v - 0.5) / 0.14) * (1.0 - ease((v - 0.72) / 0.22));
    var facing = 0.8;
    if ps[z].flag != 0u {
        let nrm = planes[at(ps[z].src2, i)].xy;
        facing = 0.55 + 0.45 * max(nrm.x * ps[z].lx + nrm.y * ps[z].ly, 0.0);
    }
    let w_out = min(out * ps[z].fringe * facing * 0.65 * ps[z].opacity, 0.9);
    let w_in = min(inn * ps[z].fringe * facing * 0.45 * ps[z].opacity, 0.9);
    var c = mix(acc.rgb, da * vec3<f32>(1.0, 0.32, 0.18), w_out);
    c = mix(c, da * vec3<f32>(0.22, 0.5, 1.0), w_in);
    planes[j] = vec4<f32>(c, da);
}

// what the glass edge reads of a blurred mask, and which way it faces there (edge_glow of iconrender.rs)
fn word(off: u32, x: u32, y: u32) -> f32 {
    let n = ps[z].n;
    return bitcast<f32>(data[off + min(y, n - 1u) * n + min(x, n - 1u)]);
}

fn faces(off: u32, x: u32, y: u32) -> vec2<f32> {
    let d = vec2<f32>(word(off, x + 1u, y) - word(off, max(x, 1u) - 1u, y), word(off, x, y + 1u) - word(off, x, max(y, 1u) - 1u));
    let l = length(d);
    return select(-d / max(l, 1e-5), vec2<f32>(0.0), l < 1e-5);
}

// `edge_glow` of iconrender.rs on a finished pixel (0 to 255). `src2`, `src3`: where the plate's mask blurred a little and
// wider lie in `data`; `rim`: how strong; (lx, ly): toward the light
fn glass_edge(c: vec3<f32>, x: u32, y: u32) -> vec3<f32> {
    if word(ps[z].mask_off, x, y) <= 0.0 { return c; }
    let light = vec2<f32>(ps[z].lx, ps[z].ly);
    let edge = spow(clamp((0.97 - word(ps[z].src2, x, y)) / 0.42, 0.0, 1.0), 1.3);
    let facing = dot(faces(ps[z].src2, x, y), light);
    let lit = 0.2 + 0.8 * spow(max(facing, 0.0), 1.2) + 0.6 * spow(max(-facing, 0.0), 1.5);
    let rim = min(edge * lit * 0.8 * ps[z].rim, 0.85);
    let band = min(clamp(1.0 - word(ps[z].src3, x, y), 0.0, 1.0) * 1.6, 1.0);
    let shade = dot(faces(ps[z].src3, x, y), light) * band * ps[z].rim;
    var v = c;
    if shade > 0.0 {
        v += (vec3<f32>(255.0) - v) * min(shade * 0.22, 1.0);
    } else {
        v *= max(1.0 + shade * 0.18, 0.0);
    }
    v += (vec3<f32>(255.0) - v) * rim;
    return clamp(floor(v + 0.5), vec3<f32>(0.0), vec3<f32>(255.0));
}

// Buf::to_image: straight alpha, 8 bits a channel (`data_off`: where this picture starts in the result)
@compute @workgroup_size(8, 8)
fn pack(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let v = planes[at(ps[z].src, i)];
    let a = clamp(v.w, 0.0, 1.0);
    var c = vec3<u32>(0u);
    if a > 0.0 {
        c = vec3<u32>(floor(clamp(v.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5));
    }
    if ps[z].flag != 0u {
        c = vec3<u32>(glass_edge(vec3<f32>(c), g.x, g.y));
    }
    let al = u32(floor(a * 255.0 + 0.5));
    // (`m`: the length of a row, when it is not the picture's own)
    outp[ps[z].data_off + g.y * select(ps[z].n, ps[z].m, ps[z].m != 0u) + g.x] = c.x | (c.y << 8u) | (c.z << 16u) | (al << 24u);
}

// ------------------------------------------------------------------------------------------ 3D objects (solid/trace.rs)

fn linear(c: f32) -> f32 {
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}

// Ground::new: the picture so far (src) in linear light, for the rays to look at
@compute @workgroup_size(8, 8)
fn ground(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let v = planes[at(ps[z].src, i)];
    var o = vec4<f32>(0.0);
    if v.w > 1e-5 {
        let c = max(v.rgb / v.w, vec3<f32>(0.0));
        o = vec4<f32>(vec3<f32>(linear(c.r), linear(c.g), linear(c.b)) * v.w, v.w);
    }
    planes[at(ps[z].dst, i)] = o;
}

// Ground::hue in two steps: the sum of each row of src, at the start of dst; then the sum of those, made a hue
@compute @workgroup_size(64)
fn hue_rows(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    let n = ps[z].n;
    if g.x >= n { return; }
    var sum = vec4<f32>(0.0);
    for (var x = 0u; x < n; x++) {
        sum += planes[at(ps[z].src, g.x * n + x)];
    }
    planes[at(ps[z].dst, g.x)] = sum;
}

@compute @workgroup_size(1)
fn hue(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x != 0u { return; }
    var sum = vec3<f32>(0.0);
    for (var y = 0u; y < ps[z].n; y++) {
        sum += planes[at(ps[z].src, y)].rgb;
    }
    let lum = max(dot(sum, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-6);
    planes[at(ps[z].dst, 0u)] = vec4<f32>(clamp(sum / lum, vec3<f32>(0.0), vec3<f32>(3.0)), 1.0);
}

// which point of the traced grid pixel g is in (`at_x`, `at_y`: its first pixel, `m` points across, `dy` down, `r` pixels
// between two), or u32 max outside it
fn point(g: vec3<u32>) -> u32 {
    let x = i32(g.x) - ps[z].at_x;
    let y = i32(g.y) - ps[z].at_y;
    if x < 0 || y < 0 { return 0xffffffffu; }
    let c = u32(x) / ps[z].r;
    let r = u32(y) / ps[z].r;
    if c >= ps[z].m || r >= ps[z].dy { return 0xffffffffu; }
    return r * ps[z].m + c;
}

// the object as traced, on a plane
@compute @workgroup_size(8, 8)
fn object(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let k = point(g);
    var v = vec4<f32>(0.0);
    if k != 0xffffffffu {
        v = vec4<f32>(shot[k * 4u], shot[k * 4u + 1u], shot[k * 4u + 2u], shot[k * 4u + 3u]);
    }
    planes[at(ps[z].dst, g.y * ps[z].n + g.x)] = v;
}

// its shadow as traced, on a plane (1: all the light)
@compute @workgroup_size(8, 8)
fn cast_shadow(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let k = point(g);
    var v = vec4<f32>(1.0);
    if k != 0xffffffffu {
        v = vec4<f32>(shade[k * 3u], shade[k * 3u + 1u], shade[k * 3u + 2u], 1.0);
    }
    planes[at(ps[z].dst, g.y * ps[z].n + g.x)] = v;
}

// what is under the object (dst) darkened by its shadow (src), whose colours part by `r` pixels
@compute @workgroup_size(8, 8)
fn darken(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    let n = ps[z].n;
    if g.x >= n || g.y >= n { return; }
    let i = g.y * n + g.x;
    let r = ps[z].r;
    let lo = (max(g.y, r) - r) * n + max(g.x, r) - r;
    let hi = min(g.y + r, n - 1u) * n + min(g.x + r, n - 1u);
    let sh = vec3<f32>(planes[at(ps[z].src, lo)].r, planes[at(ps[z].src, i)].g, planes[at(ps[z].src, hi)].b);
    if all(sh >= vec3<f32>(0.999)) { return; }
    let j = at(ps[z].dst, i);
    let k = clamp(vec3<f32>(1.0) - (vec3<f32>(1.0) - sh) * ps[z].shadow_amount * mask(i), vec3<f32>(0.0), vec3<f32>(1.0));
    planes[j] = vec4<f32>(planes[j].rgb * k, planes[j].w);
}

// `fringe` of solid/trace.rs: the coloured edge along the inside of the object's outline (dst: the object; src, src2: its
// alpha and that blurred; `fringe`: how strong, `r`: how far apart the colours are)
fn edge_band(x: i32, y: i32) -> f32 {
    let n = i32(ps[z].n);
    if x < 0 || y < 0 || x >= n || y >= n { return 0.0; }
    let i = u32(y * n + x);
    return clamp((alphas[aat(ps[z].src, i)] - alphas[aat(ps[z].src2, i)]) * 2.6, 0.0, 1.0);
}

@compute @workgroup_size(8, 8)
fn solid_edge(@builtin(global_invocation_id) g: vec3<u32>) {
    z = g.z;
    if g.x >= ps[z].n || g.y >= ps[z].n { return; }
    let i = g.y * ps[z].n + g.x;
    let a = alphas[aat(ps[z].src, i)];
    if a <= 0.0 { return; }
    let x = i32(g.x);
    let y = i32(g.y);
    let off = i32(ps[z].r);
    let red = edge_band(x - off, y - off);
    let blue = edge_band(x + off, y + off);
    let mid = edge_band(x, y);
    if red + blue + mid <= 0.0 { return; }
    let add = red * vec3<f32>(1.0, 0.2, 0.36) + blue * vec3<f32>(0.16, 0.58, 1.0) + vec3<f32>(mid * 0.3);
    let j = at(ps[z].dst, i);
    let k = 1.0 - 0.25 * ps[z].fringe * min(red + blue, 1.0);
    planes[j] = vec4<f32>(min(planes[j].rgb * k + add * ps[z].fringe * 1.1 * a, vec3<f32>(a)), planes[j].w);
}
