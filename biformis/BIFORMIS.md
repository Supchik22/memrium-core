# Biformis

One kernel, two forms. *Ianus biformis* is the two-formed Janus. Here the one thing is a function in plain Rust,
and its two forms are the processor and the graphics card.

```rust
#[biformis::module]
mod shader {
    use biformis::{v3, V3};

    fn shade(n: V3) -> f32 { n.dot(v3(0.0, 1.0, 0.0)).max(0.0) }

    #[kernel]
    pub fn light(i: u32, normals: &[f32], gain: f32) -> f32 {
        let b = (i * 3) as usize;
        shade(v3(normals[b], normals[b + 1], normals[b + 2])) * gain
    }
}

let device = biformis::Device::auto();            // a real graphics card, else the processor
let out: Vec<f32> = shader::light::run(&device, n, &normals, 1.5);
```

## How it works

- `#[biformis::module]` leaves the module alone for the processor. For every `#[kernel]` function it adds a module
  of the same name with `KERNEL` (the WGSL) and `run(&device, n, args...) -> Vec<R>`.
- The WGSL is made at build time from the kernel and everything it reaches: the module's structs, its constants and
  the functions it calls. naga checks it at the same time, so a kernel the card can't run is a compile error. The
  error points at the Rust line the wrong WGSL line was made from, with naga's message in a line; a second error at
  the kernel's name has naga's whole message and the numbered WGSL.
- `Device::Cpu` calls the function for every index on all cores, in runs handed out in turn (64 to 1024 indices, at
  least 16 runs a thread, so the slow indices of a few runs do not keep the other threads waiting).
- `Device::Gpu` is any card wgpu reaches: Vulkan, or OpenGL if Vulkan reaches none. It asks only for WebGPU's
  default limits plus the card's own buffer size, so a kernel that runs on one card runs on all of them.
  - A call is cut into dispatches of at most 4M indices, so the driver never resets a long kernel.
  - Each dispatch is laid out in two dimensions (65535 groups × 64).
  - An input buffer is kept between calls while its bytes stay the same (FNV hash), so a scene is sent once.
  - If the card fails, the same call finishes on the processor.
  - The driver compiles a kernel the first time it runs (a big one takes seconds; the driver then keeps it on disk).
    `Gpu::warm(&k::KERNEL)` has it compiled on a thread of its own, `device.wait_ready(&k::KERNEL, limit)` waits for
    it; a call that comes while it is being compiled waits for that rather than compile it twice.
- `Device::gpus()` lists every card, the fastest kind first: dedicated, integrated, then software (llvmpipe).
  `Device::auto()` takes the first real one, `Device::dedicated()` opens the dedicated card alone.
- `Device::Both(cpu, gpu)` (`Device::both()`: the dedicated card) shares every call between the card and the
  processor. The card takes one large part from the front, the processor's threads (all but one, left to feed the
  card) small runs from the back, until they meet; whoever is done first goes on with what is left. How large the
  card's part is, is learnt from the speeds of both in the kernel's last calls. Until the card has compiled the
  kernel, the processor runs it alone and the card compiles it on the side. `gpu.share` says how much of the last
  call the card did; `BIFORMIS_TRACE=1` prints every shared call. See "Sharing a call" below for when it pays.

## What a kernel is

- **Signature.** `fn name(i: u32, slices..., scalars...) -> R`.
  - The first argument is the index.
  - Slices are read-only buffers, at most 7 (with the result, the 8 storage buffers every card allows). They hold numbers (`&[f32]`), vectors (`&[V3]`), arrays or the module's
    `#[repr(C)]` structs (`&[Node]`, deriving bytemuck's `Pod` and `Zeroable`).
  - Scalars `u32 / i32 / f32` are passed by value.
  - `R` is one result per index: a number, a vector, an array or a `#[repr(C)]` struct (`-> Hit`).
- **Buffers.** In a buffer a vector lies as Rust lays it, three floats with no gap (WGSL's own `vec3` would take 16
  bytes). The macro gives every struct that holds vectors a buffer form with plain float arrays and turns an element
  back as it is read (`nodes[k]`) and a result as it is written, so the bytes are the same on both sides. A `bool` or
  an enum has no fixed size in a buffer: use `u32` there.
- **Types.** `f32 u32 i32 bool`, plus:
  - `usize` / `isize`, which are 32-bit on the card;
  - `V2 V3 V4` (`vec2/3/4<f32>`: operators, `dot cross length normalize min max abs clamp mix splat`);
  - fixed arrays `[T; N]` (`N` a number or a constant);
  - structs of the module with named fields;
  - enums of the module whose variants carry nothing (`enum Kind { Matte, Metal = 5 }`): on the card each variant is
    a `u32` constant `Kind_Metal`, so `kind as u32` and comparisons work;
  - `Option<T>` of any of these: on the card a struct of whether there is a value and the value (zero when there is
    none). `Some(x)`, `None`, `match` and `if let` on it (`Some(3)`, `Some(n) if n > 2`, `None`), `let Some(h) = e
    else { ... };`, `is_some is_none unwrap expect unwrap_or unwrap_or_default`. A `None` needs to know what it is
    of: from a typed `let`, a return, an argument, a field, an earlier branch, or `None::<T>`. An `Option` can not
    lie in a buffer (it holds a `bool`).
- **Statements.**
  - `let` and `let mut`, with shadowing; `let x: T;` assigned later; `x = e`, `x op= e` (on fields and elements too).
  - `let (a, b) = (x, y);` (both values first, as in Rust) and `let [a, b, c] = array;`.
  - `if / else if / else` (and `if let`), `while`, `loop`, `for i in a..b` and `a..=b` (the end is computed once,
    as in Rust).
  - `match` on numbers and plain enums: literals, `a..=b` / `a..b`, constants, variants, `|`, `_`, a name
    (`n if n > 8 =>`), guards. It becomes an `if` chain; the last arm without a guard is the final `else`, since Rust
    has already checked that the arms cover every value.
  - Values worked out by statements: `let x = match ... {}`, `let x = if c { let t = ...; t * 2 } else { ... }`,
    `let x = { ...; e }`, and the same as an assignment, a `return` or a function's last value. The variable is
    declared first and each branch assigns it; its type comes from the annotation or from a branch.
  - `break`, `continue`, `return`, and a tail expression.
  - `debug_assert!` is dropped.
- **Expressions.**
  - All the arithmetic, comparison, logic and bit operators (`!` on a number is `~`; a shift by any integer, made a
    `u32` for the card); `as` casts.
  - Fields, indexing, struct literals, `[0u32; N]` (zeroed arrays only), and a value `if` with plain branches (`select`).
  - `f32::{MAX, MIN, EPSILON, INFINITY, NEG_INFINITY}`, `u32::MAX`, `i32::{MIN, MAX}`, `std::f32::consts::*`.
  - `f32::from_bits`, `.to_bits()`, `slice.len()`.
  - Methods: `sqrt abs floor ceil round trunc fract signum recip sin cos tan asin acos atan atan2 sinh cosh tanh exp
    exp2 ln log2 cbrt powf powi mul_add hypot clamp min max to_radians to_degrees is_nan count_ones leading_zeros
    trailing_zeros reverse_bits wrapping_add/sub/mul`.
  - `fract` and `signum` are spelled out so they mean what they do in Rust; `powi(2..8)` is products (the card's
    `pow` gives no number below 0), `cbrt` keeps the sign.
- **Methods.** `impl` blocks of the module's structs and enums: `&self`, `self`, `mut self`, `&mut self` (a pointer,
  like `&mut` below: call it on a whole local variable) and none (`Hit::none()`). `Self` is the type. A method is the
  function `Type_method` on the card, `t.normal(..)` and `Tri::normal(&t, ..)` both call it. An `impl` of a trait
  (`Default`, `PartialEq`...) is left for the processor alone.
- **Helpers.** A helper that takes a slice must be passed the kernel's slice under the same name. On the card the
  slice is the kernel's buffer, a module-scope variable.
  - `fn bump(x: &mut u32)` takes a pointer (`ptr<function, u32>`); call it with `&mut name` of a whole local
    variable (the card can point only at a whole variable, not at a field or an element). Inside, `*x`, `x.field` and
    `x[k]` read and write through it, and it can be passed on (`bump(x)`).
  - `&T` arguments are passed by value.
- **Not supported (yet), each a clear compile error:**
  - Tuples as values (only `let (a, b) = (x, y)`); closures; generics; traits; recursion (naga); macros.
  - `match` on structs or tuples; enums with fields; `Option`'s `map` / `and_then` (closures).
  - `&mut` of a field or an element; `&mut` slices (writable buffers).
  - An `if` or a `match` with statements inside a larger expression (give it a `let` first).
  - Labelled loops; `while let`.
  - An unannotated `let x = 0` (the card can't infer the type from later lines).

## Differences to expect

- Floats on the card may be contracted (`a*b+c` as one `fma`), and `sin/cos/exp/pow` are the driver's own. Expect
  ~1e-6 relative differences, and an occasional different decision where a ray grazes a triangle's edge.
- In the 200k-triangle test, 10 of 1,024,000 pixels differ by more than 2/255.
- Integer results are exact (the tests compare them bit for bit).
- Out-of-range indexing panics on the processor and is clamped on the card.
- A loop that never ends hangs the processor, and on the card it is undefined: the count wgpu adds to every loop to
  break such a one is off (it made the tree walk 1.7× as slow). Every loop of a kernel must end.
- Division by zero in integers panics on the processor and gives the dividend on the card.

## Measured (2026-12-21, laptop, `examples/bvh.rs`)

A (2,3) torus knot in a BVH, a camera ray and a shadow ray per pixel (best of 3 calls, scene already on the card):

| scene | device | time | Mrays/s |
|---|---|---|---|
| 200k triangles, 1280×800 | processor, 12 threads | 50 ms | 41 |
| | NVIDIA RTX 3050 Laptop (dedicated) | 5.5 ms (kernel 3.4) | 372 |
| | Intel UHD (ADL-S GT0.5, integrated) | 42-82 ms | 25-48 |
| | llvmpipe (software Vulkan) | 85 ms | 24 |
| 1M triangles, 3840×2160 | processor, 12 threads | 449 ms | 37 |
| | NVIDIA RTX 3050 Laptop | 41 ms (kernel 31.5) | 406 |
| | Intel UHD | 589 ms | 28 |

The dedicated card is 9-11× the processor per call and ~14× in the kernel itself. Most of what is left of a call
is hashing the inputs to see that they did not change (6.7 ms for 36 MB): an explicit kept input would remove it.
Result, read-back and parameter buffers are reused between calls of the same size.

Run it: `cargo run --release -p biformis --example bvh <out-dir>`. Env: `W`, `H`, `TRIS` (thousands), `RUNS`.
Run the tests: `cargo test --release -p biformis`; they run every kernel on every device found.

## Sharing a call (2026-12-21)

The 3D icon objects (`solid::trace::tests::rounds`: the seven test scenes six times over at 512 px) a round:
processor 712 ms, RTX 3050 152 ms, both 212 ms. On this laptop sharing loses to the card alone, and not by a fault
in sharing out: with the processor busy with anything at all (11 threads of plain arithmetic), the card alone is
slower too (the rainbow sphere 35 → 53 ms, the plastic cube 11 → 17 ms). A laptop's processor and card draw on one
power budget, and the processor's part (a fifth of the work at the card's 4-5×) is worth less than what the card
loses. Choosing the way by the cost of an index was tried and dropped: the calls of one kernel differ too much (a
plastic cube and a glass jar) to compare one way's calls with another's. So `Both` is for machines where the two are
near in speed, or the card has its own power; the icons use the card alone.

A card is quick only on many indices at once (a run waits for its slowest index, and each run is a trip): cutting
the card's part into quarters, the first try, made it 2-4× slower than one run.

## In use

The 3D objects in icons (`core/src/solid/kernel.rs`, 2026-12-21): `pixel` draws an object (the painted faces, metal, the
drawn glass, and clear glass traced through its bounces with Fresnel, Snell, Beer, haze and the rainbow) and `light` its
soft shadow. They replaced the tracer's per-pixel code and are the only code for it now. On the processor they give the
very same pictures as that code did (the 3D sample sheet is the same to the pixel); the card differs on a few pixels where
a ray grazes the edge of a triangle.

Pixels of one object (2 by 2 rays a pixel, three calls in a row, `solid::trace::tests::timings`):

| 512 px | the old code | processor, 12 threads | RTX 3050 | RTX 3050, small stack |
|---|---|---|---|---|
| plastic cube | 26 ms | 30 ms | 10 ms | 5.5 ms |
| clear jar with a ball | 165 ms | 169 ms | 50 ms | 28 ms |
| clear sphere with a rainbow | 204 ms | 206 ms | 34 ms | 27 ms |
| ice | 169 ms | 150 ms | 31 ms | 24 ms |

"Small stack": the walk through the tree keeps only the boxes (48), not their distances as well (64 + 64). A card
keeps such an array in each thread's own memory, which is slow, and less of it made all the glass ~1.6× as fast on
the card, the processor no slower. What was tried and did nothing: reading a struct from a buffer in 16-byte pieces
(the driver already does), workgroups of 32 or 128 in place of 64. An even smaller stack (24-32) makes the walk alone
quicker still but the glass slower: in a kernel this large how the compiler lays out the registers is a matter of luck.
A round of the seven test scenes: processor 664 ms, card 101 ms.

The next day (2026-12-22) a round went from 541 to about 460 ms on the processor and from 85 to 46 ms on the card (jar 28 → 12 ms,
rainbow 23 → 12, ice 19 → 10, plastic 3.8 → 3.2):

- wgpu's count in every loop turned off (`force_loop_bounding`): 87 → 51 ms on the card. The checks of the indexes cost
  nothing measurable and stay on.
- The walk goes straight into the nearer box instead of through the stack, and does not read it again: the processor
  ~11 % quicker, the card the same.
- The tree is split along the best of the three sides, not the longest: both ~7-10 % quicker.

The shadow of a glass jar (256 px): processor 8.9 ms (12 rays a light) and 21.2 ms (32), RTX 3050 3.0 and 7.4 ms, Intel
UHD 18 and 52 ms. Only the dedicated card is used, by the GPU preset's rules, and only for 150k rays or more. The driver
compiles the pixel kernel once (about 4 s) and keeps it on disk until the kernel changes.

Learnt on the way: on the processor a kernel's indices go to the threads in small runs (at least 16 runs a thread), else
the slow pixels (glass) of a few runs keep the other threads waiting; and a struct read in the hottest loop should hold
only what that loop reads (the triangles' corners apart from their normals and colours).

## Next

Not done, by measurement: `device.keep` (a scene kept on the card without hashing) and an asynchronous `run`. On the 3D
icons a call's sending and hashing is about 1 ms of 10-48 and reading back 0.4 ms; the rest is the kernel itself.

- Writable buffers and atomics (histograms, light summed into a grid, particles).
- The kernel's speed on the card itself: rays of one group that part ways in glass.
- A kept input (`device.keep`) for programs that do send the same large scene call after call.

## Inside another renderer

A kernel can be a step of a program's own compute pass, with its inputs and results staying on the card: `Gpu::on` takes a
wgpu device the program has opened already, `Gpu::upload` makes a buffer, and `Gpu::dispatch` adds the kernel to a pass,
reading buffers the passes before it wrote and leaving its results for the ones after. The icon renderer traces its 3D
objects so: an icon with one at 740 px went from 100-220 ms to 14-18 ms, for most of the time had gone to carrying pictures
between the card and the processor and to putting them together there.
