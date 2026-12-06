/* Functions useful for debugging:

// A heat map color for debugging (blue -> cyan -> green -> yellow -> red).
fn heat_map_color(value: f32, minValue: f32, maxValue: f32, position: vec2<f32>) -> vec4<f32> {
    // Normalize value to 0-1 range
    let t = clamp((value - minValue) / (maxValue - minValue), 0.0, 1.0);

    // Heat map color calculation
    let r = t * t;
    let g = 4.0 * t * (1.0 - t);
    let b = (1.0 - t) * (1.0 - t);
    let heat_color = vec3<f32>(r, g, b);

    // Create a checkerboard pattern (black and white)
    let sum = floor(position.x / 3) + floor(position.y / 3);
    let is_odd = fract(sum * 0.5); // 0.0 for even, 0.5 for odd
    let checker_value = is_odd * 2.0; // 0.0 for even, 1.0 for odd
    let checker_color = vec3<f32>(checker_value);

    // Determine if value is in range (1.0 if in range, 0.0 if out of range)
    let in_range = step(minValue, value) * step(value, maxValue);

    // Mix checkerboard and heat map based on whether value is in range
    let final_color = mix(checker_color, heat_color, in_range);

    return vec4<f32>(final_color, 1.0);
}

*/

// Contrast and gamma correction adapted from https://github.com/microsoft/terminal/blob/1283c0f5b99a2961673249fa77c6b986efb5086c/src/renderer/atlas/dwrite.hlsl
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.
fn color_brightness(color: vec3<f32>) -> f32 {
    // REC. 601 luminance coefficients for perceived brightness
    return dot(color, vec3<f32>(0.30, 0.59, 0.11));
}

// vue-native fork: the macOS luminance level of a text colour, `round(4 Y) / 4` of its linear
// luminance.
fn text_luminance_level(color: vec3<f32>) -> f32 {
    let linear_color = select(pow((color + 0.055) / 1.055, vec3<f32>(2.4)), color / 12.92, color <= vec3<f32>(0.04045));
    return floor(4.0 * dot(linear_color, vec3<f32>(0.2126, 0.7152, 0.0722)) + 0.5) / 4.0;
}

// vue-native fork: `font-dilation: luminance` (`luminance` 1) gives light text more weight, in
// steps of its luminance level, instead of fading the contrast out above brightness 0.5.
fn light_on_dark_contrast(enhancedContrast: f32, color: vec3<f32>, luminance: u32) -> f32 {
    if (luminance == 1u) {
        return enhancedContrast * (1.0 + 0.86 * text_luminance_level(color));
    }
    let brightness = color_brightness(color);
    let multiplier = saturate(4.0 * (0.75 - brightness));
    return enhancedContrast * multiplier;
}

fn enhance_contrast(alpha: f32, k: f32) -> f32 {
    return alpha * (k + 1.0) / (alpha * k + 1.0);
}

fn enhance_contrast3(alpha: vec3<f32>, k: f32) -> vec3<f32> {
    return alpha * (k + 1.0) / (alpha * k + 1.0);
}

fn apply_alpha_correction(a: f32, b: f32, g: vec4<f32>) -> f32 {
    let brightness_adjustment = g.x * b + g.y;
    let correction = brightness_adjustment * a + (g.z * b + g.w);
    return a + a * (1.0 - a) * correction;
}

fn apply_alpha_correction3(a: vec3<f32>, b: vec3<f32>, g: vec4<f32>) -> vec3<f32> {
    let brightness_adjustment = g.x * b + g.y;
    let correction = brightness_adjustment * a + (g.z * b + g.w);
    return a + a * (1.0 - a) * correction;
}

fn apply_contrast_and_gamma_correction(sample: f32, glyph_color: vec3<f32>, enhanced_contrast_factor: f32, gamma_ratios: vec4<f32>, luminance: u32) -> f32 {
    // vue-native fork: a glyph brighter than SDR white is corrected as white.
    let color = saturate(glyph_color);
    let enhanced_contrast = light_on_dark_contrast(enhanced_contrast_factor, color, luminance);
    let brightness = color_brightness(color);

    let contrasted = enhance_contrast(sample, enhanced_contrast);
    return apply_alpha_correction(contrasted, brightness, gamma_ratios);
}

fn apply_contrast_and_gamma_correction3(sample: vec3<f32>, glyph_color: vec3<f32>, enhanced_contrast_factor: f32, gamma_ratios: vec4<f32>, luminance: u32) -> vec3<f32> {
    let color = saturate(glyph_color);
    let enhanced_contrast = light_on_dark_contrast(enhanced_contrast_factor, color, luminance);

    let contrasted = enhance_contrast3(sample, enhanced_contrast);
    return apply_alpha_correction3(contrasted, color, gamma_ratios);
}

struct GlobalParams {
    viewport_size: vec2<f32>,
    premultiplied_alpha: u32,
    // vue-native fork: where this frame's path tiles, curves and paints
    // start, in words of the instance data.
    path_tile_base: u32,
    path_curve_base: u32,
    path_paint_base: u32,
}

struct GammaParams {
    gamma_ratios: vec4<f32>,
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> globals: GlobalParams;
@group(0) @binding(1) var<uniform> gamma_params: GammaParams;
@group(2) @binding(0) var t_sprite: texture_2d<f32>;
@group(2) @binding(1) var s_sprite: sampler;

const M_PI_F: f32 = 3.1415926;
const GRAYSCALE_FACTORS: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

struct Bounds {
    origin: vec2<f32>,
    size: vec2<f32>,
}

struct Corners {
    top_left: f32,
    top_right: f32,
    bottom_right: f32,
    bottom_left: f32,
}

// vue-native fork: `gpui::CornerShapes`, CSS `corner-shape`; see `shaped_corner_piece`.
struct CornerShapes {
    top_left: u32,
    top_right: u32,
    bottom_right: u32,
    bottom_left: u32,
}

struct Edges {
    top: f32,
    right: f32,
    bottom: f32,
    left: f32,
}

struct Hsla {
    h: f32,
    s: f32,
    l: f32,
    a: f32,
}

struct LinearColorStop {
    color: Hsla,
    percentage: f32,
}

// Mirrors `Background` in `gpui/src/color.rs` — 57 words. `params` and `tile`
// are `array<f32, 4>` rather than `vec4<f32>` on purpose: a vec4 would be
// 16-byte aligned and the struct would gain padding the Rust `#[repr(C)]`
// layout does not have.
const GRADIENT_STOPS: u32 = 8u;
const BG_REPEATING: u32 = 1u;
const BG_TILED: u32 = 2u;
const BG_CORNER: u32 = 4u;
const BG_NO_REPEAT_X: u32 = 8u;
const BG_NO_REPEAT_Y: u32 = 16u;
const BG_CENTER_PX: u32 = 32u;
const BG_RADIUS_PX: u32 = 64u;
const BG_TILE_W_FRACTION: u32 = 128u;
const BG_TILE_H_FRACTION: u32 = 256u;
const BG_TILE_X_FRACTION: u32 = 512u;
const BG_TILE_Y_FRACTION: u32 = 1024u;
// vue-native fork: the background fills only the quad's border area.
const BG_RING: u32 = 2048u;
const BG_STOP_PX_SHIFT: u32 = 16u;
const BG_STOP_CALC_SHIFT: u32 = 24u;

struct Background {
    // 0u is Solid
    // 1u is LinearGradient
    // 2u is PatternSlash
    // 3u is Checkerboard
    // 4u is RadialGradient
    // 5u is ConicGradient
    tag: u32,
    // 0u is sRGB linear color
    // 1u is Oklab color
    color_space: u32,
    solid: Hsla,
    gradient_angle_or_pattern_height: f32,
    colors: array<LinearColorStop, 8>,
    stop_count: u32,
    flags: u32,
    params: array<f32, 4>,
    tile: array<f32, 4>,
}

struct AtlasTextureId {
    index: u32,
    kind: u32,
}

struct AtlasBounds {
    origin: vec2<i32>,
    size: vec2<i32>,
}

struct AtlasTile {
    texture_id: AtlasTextureId,
    tile_id: u32,
    padding: u32,
    bounds: AtlasBounds,
}

struct TransformationMatrix {
    rotation_scale: mat2x2<f32>,
    translation: vec2<f32>,
}

fn to_device_position_impl(position: vec2<f32>) -> vec4<f32> {
    let device_position = position / globals.viewport_size * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    return vec4<f32>(device_position, 0.0, 1.0);
}

fn to_device_position(unit_vertex: vec2<f32>, bounds: Bounds) -> vec4<f32> {
    let position = unit_vertex * vec2<f32>(bounds.size) + bounds.origin;
    return to_device_position_impl(position);
}

fn to_device_position_transformed(unit_vertex: vec2<f32>, bounds: Bounds, transform: TransformationMatrix) -> vec4<f32> {
    let position = unit_vertex * vec2<f32>(bounds.size) + bounds.origin;
    //Note: Rust side stores it as row-major, so transposing here
    let transformed = transpose(transform.rotation_scale) * position + transform.translation;
    return to_device_position_impl(transformed);
}

fn to_tile_position(unit_vertex: vec2<f32>, tile: AtlasTile) -> vec2<f32> {
  let atlas_size = vec2<f32>(textureDimensions(t_sprite, 0));
  return (vec2<f32>(tile.bounds.origin) + unit_vertex * vec2<f32>(tile.bounds.size)) / atlas_size;
}

// vue-native fork: the UV rect of the tile's outermost texel centres. Tiles sit edge to edge in the
// atlas, so a transformed or scaled sprite clamps its samples to this rect, or the bilinear filter
// blends in the neighbouring tile's edge.
fn to_tile_clamp(tile: AtlasTile) -> vec4<f32> {
  let atlas_size = vec2<f32>(textureDimensions(t_sprite, 0));
  let origin = vec2<f32>(tile.bounds.origin);
  let size = vec2<f32>(tile.bounds.size);
  return vec4<f32>((origin + 0.5) / atlas_size, (origin + size - 0.5) / atlas_size);
}

// vue-native fork: a transformed sprite's quad grows by a texel on every side, and `tile_gutter_fade`
// fades the samples past the outermost texel centres to zero, as a transparent gutter would: the
// bilinear filter then draws the mask's edge instead of the quad cutting it off.
fn sprite_gutter(transform: TransformationMatrix) -> f32 {
  let unit = all(transform.rotation_scale[0] == vec2<f32>(1.0, 0.0))
    && all(transform.rotation_scale[1] == vec2<f32>(0.0, 1.0))
    && all(transform.translation == vec2<f32>(0.0));
  return select(1.0, 0.0, unit);
}

fn grow_sprite_bounds(bounds: Bounds, tile: AtlasTile, gutter: f32) -> Bounds {
  let texel = bounds.size / vec2<f32>(tile.bounds.size);
  return Bounds(bounds.origin - texel * gutter, bounds.size + 2.0 * texel * gutter);
}

fn to_grown_tile_position(unit_vertex: vec2<f32>, tile: AtlasTile, gutter: f32) -> vec2<f32> {
  let atlas_size = vec2<f32>(textureDimensions(t_sprite, 0));
  let size = vec2<f32>(tile.bounds.size) + 2.0 * gutter;
  return (vec2<f32>(tile.bounds.origin) - gutter + unit_vertex * size) / atlas_size;
}

fn tile_gutter_fade(tile_position: vec2<f32>, tile_clamp: vec4<f32>) -> f32 {
  let atlas_size = vec2<f32>(textureDimensions(t_sprite, 0));
  let outside = abs(tile_position - clamp(tile_position, tile_clamp.xy, tile_clamp.zw)) * atlas_size;
  let fade = saturate(1.0 - outside);
  return fade.x * fade.y;
}

fn distance_from_clip_rect_impl(position: vec2<f32>, clip_bounds: Bounds) -> vec4<f32> {
    let tl = position - clip_bounds.origin;
    let br = clip_bounds.origin + clip_bounds.size - position;
    return vec4<f32>(tl.x, br.x, tl.y, br.y);
}

fn distance_from_clip_rect(unit_vertex: vec2<f32>, bounds: Bounds, clip_bounds: Bounds) -> vec4<f32> {
    let position = unit_vertex * vec2<f32>(bounds.size) + bounds.origin;
    return distance_from_clip_rect_impl(position, clip_bounds);
}

fn distance_from_clip_rect_transformed(unit_vertex: vec2<f32>, bounds: Bounds, clip_bounds: Bounds, transform: TransformationMatrix) -> vec4<f32> {
    let position = unit_vertex * vec2<f32>(bounds.size) + bounds.origin;
    let transformed = transpose(transform.rotation_scale) * position + transform.translation;
    return distance_from_clip_rect_impl(transformed, clip_bounds);
}

// https://gamedev.stackexchange.com/questions/92015/optimized-linear-to-srgb-glsl
fn srgb_to_linear(srgb: vec3<f32>) -> vec3<f32> {
    let cutoff = srgb < vec3<f32>(0.04045);
    let higher = pow((srgb + vec3<f32>(0.055)) / vec3<f32>(1.055), vec3<f32>(2.4));
    let lower = srgb / vec3<f32>(12.92);
    return select(higher, lower, cutoff);
}

fn srgb_to_linear_component(a: f32) -> f32 {
    let cutoff = a < 0.04045;
    let higher = pow((a + 0.055) / 1.055, 2.4);
    let lower = a / 12.92;
    return select(higher, lower, cutoff);
}

fn extended_srgb_to_linear(color: vec3<f32>) -> vec3<f32> {
    return sign(color) * srgb_to_linear(abs(color));
}

fn linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let cutoff = linear < vec3<f32>(0.0031308);
    let higher = vec3<f32>(1.055) * pow(linear, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    let lower = linear * vec3<f32>(12.92);
    return select(higher, lower, cutoff);
}

/// Convert a linear color to sRGBA space.
fn linear_to_srgba(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(linear_to_srgb(color.rgb), color.a);
}

/// Convert a sRGBA color to linear space.
fn srgba_to_linear(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(srgb_to_linear(color.rgb), color.a);
}

/// Hsla to linear RGBA conversion.
fn hsla_to_rgba(hsla: Hsla) -> vec4<f32> {
    let h = hsla.h * 6.0; // Now, it's an angle but scaled in [0, 6) range
    let s = hsla.s;
    let l = hsla.l;
    let a = hsla.a;

    let c = (1.0 - abs(2.0 * l - 1.0)) * s;
    let x = c * (1.0 - abs(h % 2.0 - 1.0));
    let m = l - c / 2.0;
    var color = vec3<f32>(m);

    if (h >= 0.0 && h < 1.0) {
        color.r += c;
        color.g += x;
    } else if (h >= 1.0 && h < 2.0) {
        color.r += x;
        color.g += c;
    } else if (h >= 2.0 && h < 3.0) {
        color.g += c;
        color.b += x;
    } else if (h >= 3.0 && h < 4.0) {
        color.g += x;
        color.b += c;
    } else if (h >= 4.0 && h < 5.0) {
        color.r += x;
        color.b += c;
    } else {
        color.r += c;
        color.b += x;
    }

    return vec4<f32>(color, a);
}

/// Convert a linear sRGB to Oklab space.
/// Reference: https://bottosson.github.io/posts/oklab/#converting-from-linear-srgb-to-oklab
fn linear_srgb_to_oklab(color: vec4<f32>) -> vec4<f32> {
	let l = 0.4122214708 * color.r + 0.5363325363 * color.g + 0.0514459929 * color.b;
	let m = 0.2119034982 * color.r + 0.6806995451 * color.g + 0.1073969566 * color.b;
	let s = 0.0883024619 * color.r + 0.2817188376 * color.g + 0.6299787005 * color.b;

	let l_ = pow(l, 1.0 / 3.0);
	let m_ = pow(m, 1.0 / 3.0);
	let s_ = pow(s, 1.0 / 3.0);

	return vec4<f32>(
		0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
		1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
		0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
		color.a
	);
}

/// Convert an Oklab color to linear sRGB space.
fn oklab_to_linear_srgb(color: vec4<f32>) -> vec4<f32> {
	let l_ = color.r + 0.3963377774 * color.g + 0.2158037573 * color.b;
	let m_ = color.r - 0.1055613458 * color.g - 0.0638541728 * color.b;
	let s_ = color.r - 0.0894841775 * color.g - 1.2914855480 * color.b;

	let l = l_ * l_ * l_;
	let m = m_ * m_ * m_;
	let s = s_ * s_ * s_;

	return vec4<f32>(
		4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
		-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
		-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
		color.a
	);
}

fn over(below: vec4<f32>, above: vec4<f32>) -> vec4<f32> {
    let alpha = above.a + below.a * (1.0 - above.a);
    let premultiplied = above.rgb * above.a + below.rgb * below.a * (1.0 - above.a);
    return vec4<f32>(premultiplied / select(alpha, 1.0, alpha == 0.0), alpha);
}

// Selects corner radius based on quadrant.
fn pick_corner_radius(center_to_point: vec2<f32>, radii: Corners) -> f32 {
    if (center_to_point.x < 0.0) {
        if (center_to_point.y < 0.0) {
            return radii.top_left;
        } else {
            return radii.bottom_left;
        }
    } else {
        if (center_to_point.y < 0.0) {
            return radii.top_right;
        } else {
            return radii.bottom_right;
        }
    }
}

// Signed distance of the point to the quad's border - positive outside the
// border, and negative inside.
//
// See comments on similar code using `quad_sdf_impl` in `fs_quad` for
// explanation.
fn quad_sdf(point: vec2<f32>, bounds: Bounds, corner_radii: Corners) -> f32 {
    let half_size = bounds.size / 2.0;
    let center = bounds.origin + half_size;
    let center_to_point = point - center;
    let corner_radius = pick_corner_radius(center_to_point, corner_radii);
    let corner_to_point = abs(center_to_point) - half_size;
    let corner_center_to_point = corner_to_point + corner_radius;
    return quad_sdf_impl(corner_center_to_point, corner_radius);
}

fn quad_sdf_impl(corner_center_to_point: vec2<f32>, corner_radius: f32) -> f32 {
    if (corner_radius == 0.0) {
        // Fast path for unrounded corners.
        return max(corner_center_to_point.x, corner_center_to_point.y);
    } else {
        // Signed distance of the point from a quad that is inset by corner_radius.
        // It is negative inside this quad, and positive outside.
        let signed_distance_to_inset_quad =
            // 0 inside the inset quad, and positive outside.
            length(max(vec2<f32>(0.0), corner_center_to_point)) +
            // 0 outside the inset quad, and negative inside.
            min(0.0, max(corner_center_to_point.x, corner_center_to_point.y));

        return signed_distance_to_inset_quad - corner_radius;
    }
}

// vue-native fork: CSS `corner-shape`. Each corner's word holds its normalized
// superellipse half corner (css-borders-4 §3.9.6) in the low 12 bits, 0 for
// round, then two 10-bit insets in quarter pixels. Mirrors gpui_windows'
// shaders.hlsl and `gpui::corner_shape`.
fn pick_corner_shape(center_to_point: vec2<f32>, shapes: CornerShapes) -> u32 {
    if (center_to_point.x < 0.0) {
        return select(shapes.bottom_left, shapes.top_left, center_to_point.y < 0.0);
    }
    return select(shapes.bottom_right, shapes.top_right, center_to_point.y < 0.0);
}

fn corner_shape_insets(word: u32) -> vec2<f32> {
    return vec2<f32>(f32((word >> 12u) & 0x3ffu), f32(word >> 22u)) * 0.25;
}

fn shape_pow(x: f32, e: f32) -> f32 {
    return select(exp2(e * log2(max(x, 1e-30))), 0.0, x <= 0.0);
}

// How far `q` is outside the curve of a shaped corner of radius `r`, negative
// inside. `q` runs inward from the box's corner along both edges; `inset` is
// the border on the edge each end of the curve lies on (x: the left or right
// one). See `shaped_corner_piece` in gpui_windows' shaders.hlsl.
fn shaped_corner_piece(q: vec2<f32>, r: f32, word: u32, inset: vec2<f32>) -> f32 {
    let code = word & 0xfffu;
    if (code == 0u || code == 0xfffu || r <= 0.0) {
        return -3.0e38;
    }
    let h = f32(code - 1u) / 4094.0;
    let convex = h >= 0.5;
    var a = vec2<f32>(r, 0.0);
    var b = vec2<f32>(0.0, r);
    if (inset.x > 0.0 || inset.y > 0.0) {
        let cp = saturate(2.41421356 * h - 0.70710678);
        let d = clamp(inset.x - inset.y, -r, r);
        if (h <= 0.5 && abs(d) >= r) {
            return -3.0e38;
        }
        var start = cp;
        if (d != 0.0) {
            let s = sqrt(2.0 * r * r - d * d);
            let bevel = (s - d) / (2.0 * s);
            start = select(bevel * 2.0 * cp, 1.0 - (1.0 - bevel) * 2.0 * (1.0 - cp), convex);
        }
        let end = 2.0 * cp - start;
        a += normalize(vec2<f32>(1.0 - start, start)) * inset.y;
        b += normalize(vec2<f32>(end, 1.0 - end)) * inset.x;
    }
    let axes = vec2<f32>(a.x - b.x, b.y - a.y);
    if (axes.x <= 0.0 || axes.y <= 0.0) {
        return -3.0e38;
    }
    let n = -0.69314718 / min(log(select(1.0 - h, h, convex)), -1e-4);
    let uv = max(select((q - vec2<f32>(b.x, a.y)) / axes, (vec2<f32>(a.x, b.y) - q) / axes, convex), vec2<f32>(0.0));
    let m = max(uv.x, uv.y);
    if (m <= 0.0) {
        let depth = min(axes.x, axes.y);
        return select(depth, -depth, convex);
    }
    let l = m * shape_pow(shape_pow(uv.x / m, n) + shape_pow(uv.y / m, n), 1.0 / n);
    var slope = vec2<f32>(1.0);
    if (n > 1.0001) {
        slope = vec2<f32>(shape_pow(uv.x / l, n - 1.0), shape_pow(uv.y / l, n - 1.0));
    }
    let distance = (l - 1.0) / max(length(slope / axes), 1e-6);
    return select(-distance, distance, convex);
}

// `quad_sdf` with CSS `corner-shape`; a round corner is `quad_sdf`'s. A shaped
// corner with insets is the inner edge of a border that wide around `bounds`.
fn shaped_quad_sdf(point: vec2<f32>, bounds: Bounds, corner_radii: Corners, shapes: CornerShapes) -> f32 {
    let half_size = bounds.size / 2.0;
    let center_to_point = point - (bounds.origin + half_size);
    let corner_radius = pick_corner_radius(center_to_point, corner_radii);
    let corner_to_point = abs(center_to_point) - half_size;
    let word = pick_corner_shape(center_to_point, shapes);
    if ((word & 0xfffu) == 0u) {
        return quad_sdf_impl(corner_to_point + corner_radius, corner_radius);
    }
    let inset = corner_shape_insets(word);
    return max(max(corner_to_point.x, corner_to_point.y),
        shaped_corner_piece(inset - corner_to_point, corner_radius, word, inset));
}

fn corner_shapes_without_insets(shapes: CornerShapes) -> CornerShapes {
    return CornerShapes(shapes.top_left & 0xfffu, shapes.top_right & 0xfffu,
        shapes.bottom_right & 0xfffu, shapes.bottom_left & 0xfffu);
}

fn corner_shapes_round(shapes: CornerShapes) -> bool {
    return ((shapes.top_left | shapes.top_right | shapes.bottom_right | shapes.bottom_left) & 0xfffu) == 0u;
}

// The length of a shaped corner of radius `r`, for laying out dashes around it:
// the polyline through its ends and its half corner.
fn shaped_corner_length(r: f32, word: u32) -> f32 {
    let h = f32((word & 0xfffu) - 1u) / 4094.0;
    return 2.0 * r * sqrt(h * h + (1.0 - h) * (1.0 - h));
}

// Abstract away the final color transformation based on the
// target alpha compositing mode.
fn blend_color(color: vec4<f32>, alpha_factor: f32) -> vec4<f32> {
    let alpha = color.a * alpha_factor;
    let multiplier = select(1.0, alpha, globals.premultiplied_alpha != 0u);
    return vec4<f32>(color.rgb * multiplier, alpha);
}

// vue-native fork: the coverage of a ROUNDED content mask at `position`, the
// fragment's pixel centre, in the device pixels the mask is in. The clip
// distances already cut the mask's rectangle, so all-zero radii, the common
// case, return 1 before any SDF math. Mirrors gpui_windows' shaders.hlsl.
fn content_mask_coverage(position: vec2<f32>, mask: Bounds, radii: Corners, shapes: CornerShapes) -> f32 {
    if (radii.top_left == 0.0 && radii.top_right == 0.0 &&
        radii.bottom_right == 0.0 && radii.bottom_left == 0.0) {
        return 1.0;
    }
    return saturate(0.5 - shaped_quad_sdf(position, mask, radii, shapes));
}

// vue-native fork: scales a `blend_color` result by a coverage: its alpha, and
// its colour too when the target is premultiplied.
fn mask_blended(color: vec4<f32>, coverage: f32) -> vec4<f32> {
    let multiplier = select(1.0, coverage, globals.premultiplied_alpha != 0u);
    return vec4<f32>(color.rgb * multiplier, color.a * coverage);
}


struct GradientColor {
    solid: vec4<f32>,
    color0: vec4<f32>,
    color1: vec4<f32>,
}

// Only the SOLID colour can still be resolved in the vertex shader: which pair
// of stops a fragment falls between is a per-fragment question once a gradient
// carries up to GRADIENT_STOPS of them. `color0`/`color1` keep carrying the
// first and last stop for callers that still read them.
fn prepare_gradient_color(background: Background) -> GradientColor {
    var result = GradientColor();
    var stops = background.colors;
    result.solid = hsla_to_rgba(background.solid);
    result.color0 = hsla_to_rgba(stops[0].color);
    result.color1 = hsla_to_rgba(stops[GRADIENT_STOPS - 1u].color);
    if (background.color_space == 1u) {
        result.color0 = linear_srgb_to_oklab(srgba_to_linear(result.color0));
        result.color1 = linear_srgb_to_oklab(srgba_to_linear(result.color1));
    }
    return result;
}

// One colour stop, in the interpolation colour space. `hsla_to_rgba` yields
// gamma-encoded sRGB, which is already CSS's default interpolation space and
// what the UNORM target stores.
fn gradient_stop_color(background: Background, i: u32) -> vec4<f32> {
    var stops = background.colors;
    var c = hsla_to_rgba(stops[i].color);
    if (background.color_space == 1u) {
        return linear_srgb_to_oklab(srgba_to_linear(c));
    }
    return c;
}

// IEEE half-precision bits as a float, without the f16 capability unpack2x16float needs.
fn half_to_f32(h: u32) -> f32 {
    let sign = select(1.0, -1.0, (h & 0x8000u) != 0u);
    let e = (h >> 10u) & 0x1fu;
    let m = f32(h & 0x3ffu);
    if (e == 0u) {
        return sign * m * exp2(-24.0);
    }
    return sign * (1.0 + m / 1024.0) * exp2(f32(e) - 15.0);
}

// One colour stop's position, as a fraction of the gradient line. A stop
// flagged BG_STOP_PX carries an absolute length instead — `white 1px,
// transparent 1px` has no percentage form and the line's length is only known
// here.
fn gradient_stop_position(background: Background, i: u32, line_length: f32) -> f32 {
    var stops = background.colors;
    let p = stops[i].percentage;
    if ((background.flags & (1u << (BG_STOP_PX_SHIFT + i))) != 0u) {
        if (line_length > 1e-6) {
            return p / line_length;
        }
        return 0.0;
    }
    if ((background.flags & (1u << (BG_STOP_CALC_SHIFT + i))) != 0u) {
        // Two packed halves: a fraction of the line (high) plus pixels (low).
        let bits = bitcast<u32>(p);
        let fraction = half_to_f32(bits >> 16u);
        if (line_length > 1e-6) {
            return fraction + half_to_f32(bits & 0xffffu) / line_length;
        }
        return fraction;
    }
    return p;
}

// Evaluates the ramp at `t`, a position along the gradient line expressed as a
// fraction of it. See the HLSL twin for the reasoning; coincident stops (a hard
// stop) fall out of the same arithmetic.
fn gradient_ramp(background: Background, t_in: f32, line_length: f32) -> vec4<f32> {
    let n = min(background.stop_count, GRADIENT_STOPS);
    if (n == 0u) {
        return vec4<f32>(0.0);
    }
    var t = t_in;
    let first = gradient_stop_position(background, 0u, line_length);
    let last = gradient_stop_position(background, n - 1u, line_length);
    if ((background.flags & BG_REPEATING) != 0u) {
        let span = last - first;
        if (span > 1e-6) {
            t = first + fract((t - first) / span) * span;
        }
    }

    var color = gradient_stop_color(background, 0u);
    var prev = first;
    for (var i = 1u; i < GRADIENT_STOPS; i = i + 1u) {
        if (i >= n) {
            break;
        }
        let p = gradient_stop_position(background, i, line_length);
        if (t > prev) {
            let seg = p - prev;
            var local = 0.0;
            if (seg > 1e-6) {
                local = saturate((t - prev) / seg);
            } else if (t >= p) {
                local = 1.0;
            }
            color = mix(color, gradient_stop_color(background, i), local);
        }
        prev = p;
    }

    if (background.color_space == 1u) {
        return linear_to_srgba(oklab_to_linear_srgb(color));
    }
    return color;
}

// CSS aims a `to <corner>` gradient's line at the actual corner, so its angle
// depends on the box's aspect ratio. 0 top right, 1 bottom right, 2 bottom
// left, 3 top left.
fn gradient_corner_angle(corner: u32, size: vec2<f32>) -> f32 {
    let a = degrees(atan2(size.x, size.y));
    if (corner == 0u) { return a; }
    if (corner == 1u) { return 180.0 - a; }
    if (corner == 2u) { return 180.0 + a; }
    return 360.0 - a;
}

// A radial or conic gradient's centre.
fn gradient_center(background: Background, box: Bounds) -> vec2<f32> {
    var p = background.params;
    let c = vec2<f32>(p[0], p[1]);
    if ((background.flags & BG_CENTER_PX) != 0u) {
        return box.origin + c;
    }
    return box.origin + c * box.size;
}

// Resolves a radial gradient's two radii, honouring CSS's four extent keywords.
fn radial_radii(background: Background, center: vec2<f32>, bounds: Bounds) -> vec2<f32> {
    var p = background.params;
    if (p[2] >= 0.0) {
        let r = vec2<f32>(p[2], p[3]);
        if ((background.flags & BG_RADIUS_PX) != 0u) {
            return r;
        }
        return r * bounds.size;
    }
    let keyword = u32(-p[2] + 0.5);
    let ellipse = p[3] > 0.5;
    let to_start = abs(center - bounds.origin);
    let to_end = abs(bounds.origin + bounds.size - center);
    let nearest = min(to_start, to_end);
    let farthest = max(to_start, to_end);

    if (keyword == 1u) {
        if (ellipse) { return nearest; }
        return vec2<f32>(min(nearest.x, nearest.y));
    }
    if (keyword == 2u) {
        if (ellipse) { return farthest; }
        return vec2<f32>(max(farthest.x, farthest.y));
    }
    var corner = farthest;
    if (keyword == 3u) { corner = nearest; }
    if (!ellipse) {
        return vec2<f32>(length(corner));
    }
    let sides = max(corner, vec2<f32>(1e-6));
    let scale = sqrt(dot(corner / sides, corner / sides));
    return sides * scale;
}

// Dither to reduce banding in gradients (especially dark/alpha).
fn gradient_dither(color_in: vec4<f32>, position: vec2<f32>) -> vec4<f32> {
    // A stop list can resolve to EXACTLY transparent — that is how a gradient
    // split into layered bands masks the part another band owns — and dithering
    // that would spray faint noise over the whole box.
    if (color_in.a <= 0.0) {
        return color_in;
    }
    var color = color_in;
    let seed = position * 0.6180339887;
    let r1 = fract(sin(dot(seed, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let r2 = fract(sin(dot(seed, vec2<f32>(39.3460, 11.135))) * 24634.6345);
    let tri = r1 + r2 - 1.0;
    color = vec4<f32>(color.rgb + tri * 2.0 / 255.0, color.a + tri * 3.0 / 255.0);
    return color;
}

fn gradient_color(background: Background, position_in: vec2<f32>, bounds_in: Bounds,
    solid_color: vec4<f32>, color0: vec4<f32>, color1: vec4<f32>) -> vec4<f32> {
    var background_color = vec4<f32>(0.0);

    // `background-size` / `background-position` / `background-repeat`: the
    // gradient is measured against ONE tile and the box is paved with copies.
    var position = position_in;
    var bounds = bounds_in;
    var box = bounds_in;
    if ((background.flags & BG_TILED) != 0u) {
        var t = background.tile;
        var raw_size = vec2<f32>(t[0], t[1]);
        if ((background.flags & BG_TILE_W_FRACTION) != 0u) { raw_size.x *= bounds_in.size.x; }
        if ((background.flags & BG_TILE_H_FRACTION) != 0u) { raw_size.y *= bounds_in.size.y; }
        let tile_size = max(raw_size, vec2<f32>(1e-3));
        var tile_offset = vec2<f32>(t[2], t[3]);
        // A PERCENTAGE background-position aligns the tile inside the space it
        // leaves — 50% centres it — rather than translating by a fraction of
        // the box.
        if ((background.flags & BG_TILE_X_FRACTION) != 0u) {
            tile_offset.x *= (bounds_in.size.x - tile_size.x);
        }
        if ((background.flags & BG_TILE_Y_FRACTION) != 0u) {
            tile_offset.y *= (bounds_in.size.y - tile_size.y);
        }
        let relative = position_in - bounds_in.origin - tile_offset;
        // `background-repeat: no-repeat` on an axis: outside the single tile
        // there is nothing, rather than another copy of it.
        if (((background.flags & BG_NO_REPEAT_X) != 0u &&
             (relative.x < 0.0 || relative.x >= tile_size.x)) ||
            ((background.flags & BG_NO_REPEAT_Y) != 0u &&
             (relative.y < 0.0 || relative.y >= tile_size.y))) {
            return vec4<f32>(0.0);
        }
        position = bounds_in.origin + (relative - tile_size * floor(relative / tile_size));
        box.size = tile_size;
    }

    switch (background.tag) {
        default: {
            return solid_color;
        }
        case 1u: {
            var angle = background.gradient_angle_or_pattern_height;
            if ((background.flags & BG_CORNER) != 0u) {
                angle = gradient_corner_angle(u32(angle), box.size);
            }
            // CSS: 0deg points at the top and the angle turns clockwise; the
            // window's y axis points down, so "to top" is (0, -1).
            let radians = (angle % 360.0) * M_PI_F / 180.0;
            let direction = vec2<f32>(sin(radians), -cos(radians));
            let line_length =
                abs(box.size.x * sin(radians)) + abs(box.size.y * cos(radians));
            let center = box.origin + box.size * 0.5;
            let t = dot(position - center, direction) / max(line_length, 1e-6) + 0.5;
            background_color =
                gradient_dither(gradient_ramp(background, t, line_length), position);
        }
        case 4u: {
            let center = gradient_center(background, box);
            let radii = max(radial_radii(background, center, box), vec2<f32>(1e-6));
            let t = length((position - center) / radii);
            background_color = gradient_dither(
                gradient_ramp(background, t, max(radii.x, radii.y)), position);
        }
        case 5u: {
            let center = gradient_center(background, box);
            let spoke = position - center;
            let angle = atan2(spoke.x, -spoke.y);
            let start_angle = background.gradient_angle_or_pattern_height * M_PI_F / 180.0;
            let t = fract((angle - start_angle) / (2.0 * M_PI_F) + 1.0);
            background_color = gradient_dither(gradient_ramp(background, t, 1.0), position);
        }
        case 2u: {
            // pattern slash
            let gradient_angle_or_pattern_height = background.gradient_angle_or_pattern_height;
            let pattern_width = (gradient_angle_or_pattern_height / 65535.0f) / 255.0f;
            let pattern_interval = (gradient_angle_or_pattern_height % 65535.0f) / 255.0f;
            let pattern_height = pattern_width + pattern_interval;
            let stripe_angle = M_PI_F / 4.0;
            let pattern_period = pattern_height * sin(stripe_angle);
            let rotation = mat2x2<f32>(
                cos(stripe_angle), -sin(stripe_angle),
                sin(stripe_angle), cos(stripe_angle)
            );
            let relative_position = position - bounds.origin;
            let rotated_point = rotation * relative_position;
            let pattern = rotated_point.x % pattern_period;
            let distance = min(pattern, pattern_period - pattern) - pattern_period * (pattern_width / pattern_height) /  2.0f;
            background_color = solid_color;
            background_color.a *= saturate(0.5 - distance);
        }
        case 3u: {
            // checkerboard
            let size = background.gradient_angle_or_pattern_height;
            let relative_position = position - bounds.origin;

            let x_index = floor(relative_position.x / size);
            let y_index = floor(relative_position.y / size);
            let should_be_colored = (x_index + y_index) % 2.0;

            background_color = solid_color;
            background_color.a *= saturate(should_be_colored);
        }
    }

    return background_color;
}

// --- quads --- //

struct Quad {
    order: u32,
    border_style: u32,
    bounds: Bounds,
    content_mask: Bounds,
    // vue-native fork: the content mask's rounded corners; see `content_mask_coverage`.
    content_mask_radii: Corners,
    background: Background,
    border_color: Hsla,
    corner_radii: Corners,
    border_widths: Edges,
    // vue-native fork: CSS `transform`. The Rust `#[repr(C)]` layout in
    // gpui/src/scene.rs IS this layout, so the field must stay last and in
    // sync. The vertex stage applies it and the fragment stage works in the
    // untransformed frame, as gpui_windows' shaders.hlsl does.
    transformation: TransformationMatrix,
}

struct QuadVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) border_color: vec4<f32>,
    @location(1) @interpolate(flat) quad_id: u32,
    // TODO: use `clip_distance` once Naga supports it
    @location(2) clip_distances: vec4<f32>,
    @location(3) @interpolate(flat) background_solid: vec4<f32>,
    @location(4) @interpolate(flat) background_color0: vec4<f32>,
    @location(5) @interpolate(flat) background_color1: vec4<f32>,
    // vue-native fork: the pixel in the quad's untransformed frame, where its
    // SDF and gradient live (shaders.hlsl's `local_position`). Affine in
    // `unit_vertex`, so interpolation reproduces it exactly.
    @location(6) local_position: vec2<f32>,
}

@vertex
fn vs_quad(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> QuadVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let quad = load_quad(instance_id);

    var bounds = quad.bounds;
    if (is_plain_rect(quad) && is_off_grid(quad.transformation)) {
        bounds = Bounds(bounds.origin - 1.0, bounds.size + 2.0);
    }
    var out = QuadVarying();
    out.position = to_device_position_transformed(unit_vertex, bounds, quad.transformation);
    out.local_position = unit_vertex * bounds.size + bounds.origin;

    let gradient = prepare_gradient_color(quad.background);
    out.background_solid = gradient.solid;
    out.background_color0 = gradient.color0;
    out.background_color1 = gradient.color1;
    out.border_color = hsla_to_rgba(quad.border_color);
    out.quad_id = instance_id;
    out.clip_distances = distance_from_clip_rect_transformed(unit_vertex, bounds, quad.content_mask, quad.transformation);
    return out;
}

fn is_plain_rect(quad: Quad) -> bool {
    return quad.border_widths.top == 0.0 && quad.border_widths.left == 0.0 &&
        quad.border_widths.right == 0.0 && quad.border_widths.bottom == 0.0 &&
        quad.corner_radii.top_left == 0.0 && quad.corner_radii.top_right == 0.0 &&
        quad.corner_radii.bottom_left == 0.0 && quad.corner_radii.bottom_right == 0.0;
}

// vue-native fork: a plain rectangle is drawn without antialiasing, which is exact on the pixel
// grid. Under a fractional translation, a scale or a rotation its quad grows by a pixel and
// `plain_rect_coverage` antialiases its edges, so it moves with the text of its layer instead of
// stepping by whole pixels.
fn is_off_grid(transform: TransformationMatrix) -> bool {
    return any(transform.rotation_scale[0] != vec2<f32>(1.0, 0.0))
        || any(transform.rotation_scale[1] != vec2<f32>(0.0, 1.0))
        || any(transform.translation != round(transform.translation));
}

fn plain_rect_coverage(local_position: vec2<f32>, local_step: vec2<f32>, bounds: Bounds) -> f32 {
    let inside = min(local_position - bounds.origin, bounds.origin + bounds.size - local_position);
    let coverage = saturate(inside / max(local_step, vec2<f32>(1e-4)) + 0.5);
    return coverage.x * coverage.y;
}

// vue-native fork: `fs_quad` before the content mask's corners; it returns from
// a handful of places, and the wrapper below takes them all.
fn quad_color(input: QuadVarying) -> vec4<f32> {
    // Before any return: derivatives need uniform control flow.
    let local_step = fwidth(input.local_position);
    // Alpha clip first, since we don't have `clip_distance`.
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    let quad = load_quad(input.quad_id);

    let background_color = gradient_color(quad.background, input.local_position, quad.bounds,
        input.background_solid, input.background_color0, input.background_color1);
    // vue-native fork: what fills the inside of the inner border edge. A
    // BG_RING background paints only in the border area, so its inside is
    // transparent.
    let interior_color = select(
        background_color,
        vec4<f32>(0.0),
        (quad.background.flags & BG_RING) != 0u);

    let unrounded = quad.corner_radii.top_left == 0.0 &&
        quad.corner_radii.bottom_left == 0.0 &&
        quad.corner_radii.top_right == 0.0 &&
        quad.corner_radii.bottom_right == 0.0;

    // Fast path when the quad is not rounded and doesn't have any border
    if (is_plain_rect(quad)) {
        if (is_off_grid(quad.transformation)) {
            return blend_color(interior_color, plain_rect_coverage(input.local_position, local_step, quad.bounds));
        }
        return blend_color(interior_color, 1.0);
    }

    let size = quad.bounds.size;
    let half_size = size / 2.0;
    let point = input.local_position - quad.bounds.origin;
    let center_to_point = point - half_size;

    // Signed distance field threshold for inclusion of pixels. 0.5 is the
    // minimum distance between the center of the pixel and the edge.
    let antialias_threshold = 0.5;

    // Radius of the nearest corner
    let corner_radius = pick_corner_radius(center_to_point, quad.corner_radii);

    // Width of the nearest borders
    let border = vec2<f32>(
        select(
            quad.border_widths.right,
            quad.border_widths.left,
            center_to_point.x < 0.0),
        select(
            quad.border_widths.bottom,
            quad.border_widths.top,
            center_to_point.y < 0.0));

    // 0-width borders are reduced so that `inner_sdf >= antialias_threshold`.
    // The purpose of this is to not draw antialiasing pixels in this case.
    let reduced_border =
        vec2<f32>(select(border.x, -antialias_threshold, border.x == 0.0),
                  select(border.y, -antialias_threshold, border.y == 0.0));

    // Vector from the corner of the quad bounds to the point, after mirroring
    // the point into the bottom right quadrant. Both components are <= 0.
    let corner_to_point = abs(center_to_point) - half_size;

    // vue-native fork: the nearest corner's CSS `corner-shape`, 0 when round.
    // Only a point near a rounded corner loads it; see `load_quad`.
    var corner_shape = 0u;
    if (corner_radius > 0.0 && all(-corner_to_point < vec2<f32>(corner_radius + max(border.x, border.y)))) {
        corner_shape = pick_corner_shape(center_to_point, load_quad_corner_shapes(input.quad_id)) & 0xfffu;
    }

    // Vector from the point to the center of the rounded corner's circle, also
    // mirrored into bottom right quadrant.
    let corner_center_to_point = corner_to_point + corner_radius;

    // Whether the nearest point on the border is rounded
    let is_near_rounded_corner =
            corner_center_to_point.x >= 0 &&
            corner_center_to_point.y >= 0;

    // Vector from straight border inner corner to point.
    let straight_border_inner_corner_to_point = corner_to_point + reduced_border;

    // Whether the point is beyond the inner edge of the straight border.
    let is_beyond_inner_straight_border =
            straight_border_inner_corner_to_point.x > 0 ||
            straight_border_inner_corner_to_point.y > 0;

    // Whether the point is far enough inside the quad, such that the pixels are
    // not affected by the straight border.
    let is_within_inner_straight_border =
        straight_border_inner_corner_to_point.x < -antialias_threshold &&
        straight_border_inner_corner_to_point.y < -antialias_threshold;

    // Fast path for points that must be part of the background.
    //
    // This could be optimized further for large rounded corners by including
    // points in an inscribed rectangle, or some other quick linear check.
    // However, that might negatively impact performance in the case of
    // reasonable sizes for rounded corners.
    //
    // vue-native fork: a shaped corner's inner edge can reach past the round
    // corner's square along the edges.
    let is_near_corner_curve = is_near_rounded_corner || corner_shape != 0u;
    if (is_within_inner_straight_border && !is_near_corner_curve) {
        return blend_color(interior_color, 1.0);
    }

    // Signed distance of the point to the outside edge of the quad's border. It
    // is positive outside this edge, and negative inside.
    var outer_sdf = 0.0;
    if (corner_shape == 0u) {
        outer_sdf = quad_sdf_impl(corner_center_to_point, corner_radius);
    } else {
        outer_sdf = max(max(corner_to_point.x, corner_to_point.y),
            shaped_corner_piece(-corner_to_point, corner_radius, corner_shape, vec2<f32>(0.0)));
    }

    // Approximate signed distance of the point to the inside edge of the quad's
    // border. It is negative outside this edge (within the border), and
    // positive inside.
    //
    // This is not always an accurate signed distance:
    // * The rounded portions with varying border width use an approximation of
    //   nearest-point-on-ellipse.
    // * When it is quickly known to be outside the edge, -1.0 is used.
    var inner_sdf = 0.0;
    if (corner_shape != 0u) {
        if (border.x == 0.0 && border.y == 0.0) {
            inner_sdf = -(outer_sdf + reduced_border.x);
        } else {
            inner_sdf = -max(max(straight_border_inner_corner_to_point.x,
                                 straight_border_inner_corner_to_point.y),
                             shaped_corner_piece(-corner_to_point, corner_radius, corner_shape, border));
        }
    } else if (corner_center_to_point.x <= 0 || corner_center_to_point.y <= 0) {
        // Fast paths for straight borders.
        inner_sdf = -max(straight_border_inner_corner_to_point.x,
                         straight_border_inner_corner_to_point.y);
    } else if (is_beyond_inner_straight_border) {
        // Fast path for points that must be outside the inner edge.
        inner_sdf = -1.0;
    } else if (reduced_border.x == reduced_border.y) {
        // Fast path for circular inner edge.
        inner_sdf = -(outer_sdf + reduced_border.x);
    } else {
        let ellipse_radii = max(vec2<f32>(0.0), corner_radius - reduced_border);
        inner_sdf = quarter_ellipse_sdf(corner_center_to_point, ellipse_radii);
    }

    // Negative when inside the border
    let border_sdf = max(inner_sdf, outer_sdf);

    var color = interior_color;
    if (border_sdf < antialias_threshold) {
        var border_color = input.border_color;

        // Dashed border logic when border_style == 1
        if (quad.border_style == 1) {
            // Position along the perimeter in "dash space", where each dash
            // period has length 1
            var t = 0.0;

            // Total number of dash periods, so that the dash spacing can be
            // adjusted to evenly divide it
            var max_t = 0.0;

            // Border width is proportional to dash size. This is the behavior
            // used by browsers, but also avoids dashes from different segments
            // overlapping when dash size is smaller than the border width.
            //
            // Dash pattern: (2 * border width) dash, (1 * border width) gap
            let dash_length_per_width = 2.0;
            let dash_gap_per_width = 1.0;
            let dash_period_per_width = dash_length_per_width + dash_gap_per_width;

            // Since the dash size is determined by border width, the density of
            // dashes varies. Multiplying a pixel distance by this returns a
            // position in dash space - it has units (dash period / pixels). So
            // a dash velocity of (1 / 10) is 1 dash every 10 pixels.
            var dash_velocity = 0.0;

            // Dividing this by the border width gives the dash velocity
            let dv_numerator = 1.0 / dash_period_per_width;

            if (unrounded) {
                // When corners aren't rounded, the dashes are separately laid
                // out on each straight line, rather than around the whole
                // perimeter. This way each line starts and ends with a dash.
                let is_horizontal =
                        corner_center_to_point.x <
                        corner_center_to_point.y;

                // When applying dashed borders to just some, not all, the sides.
                // The way we chose border widths above sometimes comes with a 0 width value.
                // So we choose again to avoid division by zero.
                // TODO: A better solution exists taking a look at the whole file.
                // this does not fix single dashed borders at the corners
                let dashed_border = vec2<f32>(
                        max(
                            quad.border_widths.bottom,
                            quad.border_widths.top,
                        ),
                        max(
                            quad.border_widths.right,
                            quad.border_widths.left,
                        )
                   );

                let border_width = select(dashed_border.y, dashed_border.x, is_horizontal);
                dash_velocity = dv_numerator / border_width;
                t = select(point.y, point.x, is_horizontal) * dash_velocity;
                max_t = select(size.y, size.x, is_horizontal) * dash_velocity;
            } else {
                // When corners are rounded, the dashes are laid out clockwise
                // around the whole perimeter.

                let r_tr = quad.corner_radii.top_right;
                let r_br = quad.corner_radii.bottom_right;
                let r_bl = quad.corner_radii.bottom_left;
                let r_tl = quad.corner_radii.top_left;

                let w_t = quad.border_widths.top;
                let w_r = quad.border_widths.right;
                let w_b = quad.border_widths.bottom;
                let w_l = quad.border_widths.left;

                // Straight side dash velocities
                let dv_t = select(dv_numerator / w_t, 0.0, w_t <= 0.0);
                let dv_r = select(dv_numerator / w_r, 0.0, w_r <= 0.0);
                let dv_b = select(dv_numerator / w_b, 0.0, w_b <= 0.0);
                let dv_l = select(dv_numerator / w_l, 0.0, w_l <= 0.0);

                // Straight side lengths in dash space
                let s_t = (size.x - r_tl - r_tr) * dv_t;
                let s_r = (size.y - r_tr - r_br) * dv_r;
                let s_b = (size.x - r_br - r_bl) * dv_b;
                let s_l = (size.y - r_bl - r_tl) * dv_l;

                let corner_dash_velocity_tr = corner_dash_velocity(dv_t, dv_r);
                let corner_dash_velocity_br = corner_dash_velocity(dv_b, dv_r);
                let corner_dash_velocity_bl = corner_dash_velocity(dv_b, dv_l);
                let corner_dash_velocity_tl = corner_dash_velocity(dv_t, dv_l);

                // Corner lengths in dash space
                var c_tr = r_tr * (M_PI_F / 2.0) * corner_dash_velocity_tr;
                var c_br = r_br * (M_PI_F / 2.0) * corner_dash_velocity_br;
                var c_bl = r_bl * (M_PI_F / 2.0) * corner_dash_velocity_bl;
                var c_tl = r_tl * (M_PI_F / 2.0) * corner_dash_velocity_tl;
                let shapes = load_quad_corner_shapes(input.quad_id);
                if (!corner_shapes_round(shapes)) {
                    if ((shapes.top_right & 0xfffu) != 0u) {
                        c_tr = shaped_corner_length(r_tr, shapes.top_right) * corner_dash_velocity_tr;
                    }
                    if ((shapes.bottom_right & 0xfffu) != 0u) {
                        c_br = shaped_corner_length(r_br, shapes.bottom_right) * corner_dash_velocity_br;
                    }
                    if ((shapes.bottom_left & 0xfffu) != 0u) {
                        c_bl = shaped_corner_length(r_bl, shapes.bottom_left) * corner_dash_velocity_bl;
                    }
                    if ((shapes.top_left & 0xfffu) != 0u) {
                        c_tl = shaped_corner_length(r_tl, shapes.top_left) * corner_dash_velocity_tl;
                    }
                }

                // Cumulative dash space upto each segment
                let upto_tr = s_t;
                let upto_r = upto_tr + c_tr;
                let upto_br = upto_r + s_r;
                let upto_b = upto_br + c_br;
                let upto_bl = upto_b + s_b;
                let upto_l = upto_bl + c_bl;
                let upto_tl = upto_l + s_l;
                max_t = upto_tl + c_tl;

                if (is_near_rounded_corner) {
                    let radians = atan2(corner_center_to_point.y,
                                        corner_center_to_point.x);
                    var corner_t = radians * corner_radius;
                    if (corner_shape != 0u) {
                        corner_t = radians / (M_PI_F / 2.0) * shaped_corner_length(corner_radius, corner_shape);
                    }

                    if (center_to_point.x >= 0.0) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = corner_dash_velocity_tr;
                            // Subtracted because radians is pi/2 to 0 when
                            // going clockwise around the top right corner,
                            // since the y axis has been flipped
                            t = upto_r - corner_t * dash_velocity;
                        } else {
                            dash_velocity = corner_dash_velocity_br;
                            // Added because radians is 0 to pi/2 when going
                            // clockwise around the bottom-right corner
                            t = upto_br + corner_t * dash_velocity;
                        }
                    } else {
                        if (center_to_point.y >= 0.0) {
                            dash_velocity = corner_dash_velocity_bl;
                            // Subtracted because radians is pi/2 to 0 when
                            // going clockwise around the bottom-left corner,
                            // since the x axis has been flipped
                            t = upto_l - corner_t * dash_velocity;
                        } else {
                            dash_velocity = corner_dash_velocity_tl;
                            // Added because radians is 0 to pi/2 when going
                            // clockwise around the top-left corner, since both
                            // axis were flipped
                            t = upto_tl + corner_t * dash_velocity;
                        }
                    }
                } else {
                    // Straight borders
                    let is_horizontal =
                            corner_center_to_point.x <
                            corner_center_to_point.y;
                    if (is_horizontal) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = dv_t;
                            t = (point.x - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_b;
                            t = upto_bl - (point.x - r_bl) * dash_velocity;
                        }
                    } else {
                        if (center_to_point.x < 0.0) {
                            dash_velocity = dv_l;
                            t = upto_tl - (point.y - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_r;
                            t = upto_r + (point.y - r_tr) * dash_velocity;
                        }
                    }
                }
            }

            let dash_length = dash_length_per_width / dash_period_per_width;
            let desired_dash_gap = dash_gap_per_width / dash_period_per_width;

            // Straight borders should start and end with a dash, so max_t is
            // reduced to cause this.
            max_t -= select(0.0, dash_length, unrounded);
            if (max_t >= 1.0) {
                // Adjust dash gap to evenly divide max_t.
                let dash_count = floor(max_t);
                let dash_period = max_t / dash_count;
                border_color.a *= dash_alpha(
                    t,
                    dash_period,
                    dash_length,
                    dash_velocity,
                    antialias_threshold);
            } else if (unrounded) {
                // When there isn't enough space for the full gap between the
                // two start / end dashes of a straight border, reduce gap to
                // make them fit.
                let dash_gap = max_t - dash_length;
                if (dash_gap > 0.0) {
                    let dash_period = dash_length + dash_gap;
                    border_color.a *= dash_alpha(
                        t,
                        dash_period,
                        dash_length,
                        dash_velocity,
                        antialias_threshold);
                }
            }
        }

        let inner_coverage = saturate(antialias_threshold - inner_sdf);
        var below = background_color;
        if ((quad.background.flags & BG_RING) != 0u) {
            below.a *= inner_coverage;
        }
        border_color.a *= inner_coverage;
        color = over(below, border_color);
    }

    return blend_color(color, saturate(antialias_threshold - outer_sdf));
}

@fragment
fn fs_quad(input: QuadVarying) -> @location(0) vec4<f32> {
    let quad = load_quad(input.quad_id);
    let radii = quad.content_mask_radii;
    var coverage = 1.0;
    if (radii.top_left != 0.0 || radii.top_right != 0.0 || radii.bottom_right != 0.0 || radii.bottom_left != 0.0) {
        coverage = saturate(0.5 - shaped_quad_sdf(input.position.xy, quad.content_mask, radii,
                                                  load_quad_mask_shapes(input.quad_id)));
    }
    return mask_blended(quad_color(input), coverage);
}

// Returns the dash velocity of a corner given the dash velocity of the two
// sides, by returning the slower velocity (larger dashes).
//
// Since 0 is used for dash velocity when the border width is 0 (instead of
// +inf), this returns the other dash velocity in that case.
//
// An alternative to this might be to appropriately interpolate the dash
// velocity around the corner, but that seems overcomplicated.
fn corner_dash_velocity(dv1: f32, dv2: f32) -> f32 {
    if (dv1 == 0.0) {
        return dv2;
    } else if (dv2 == 0.0) {
        return dv1;
    } else {
        return min(dv1, dv2);
    }
}

// Returns alpha used to render antialiased dashes.
// `t` is within the dash when `fmod(t, period) < length`.
fn dash_alpha(t: f32, period: f32, length: f32, dash_velocity: f32, antialias_threshold: f32) -> f32 {
    let half_period = period / 2;
    let half_length = length / 2;
    // Value in [-half_period, half_period].
    // The dash is in [-half_length, half_length].
    let centered = fmod(t + half_period - half_length, period) - half_period;
    // Signed distance for the dash, negative values are inside the dash.
    let signed_distance = abs(centered) - half_length;
    // Antialiased alpha based on the signed distance.
    return saturate(antialias_threshold - signed_distance / dash_velocity);
}

// This approximates distance to the nearest point to a quarter ellipse in a way
// that is sufficient for anti-aliasing when the ellipse is not very eccentric.
// The components of `point` are expected to be positive.
//
// Negative on the outside and positive on the inside.
fn quarter_ellipse_sdf(point: vec2<f32>, radii: vec2<f32>) -> f32 {
    // Scale the space to treat the ellipse like a unit circle.
    let circle_vec = point / radii;
    let unit_circle_sdf = length(circle_vec) - 1.0;
    // Approximate up-scaling of the length by using the average of the radii.
    //
    // TODO: A better solution would be to use the gradient of the implicit
    // function for an ellipse to approximate a scaling factor.
    return unit_circle_sdf * (radii.x + radii.y) * -0.5;
}

// Modulus that has the same sign as `a`.
fn fmod(a: f32, b: f32) -> f32 {
    return a - b * trunc(a / b);
}

// --- shadows --- //

struct Shadow {
    order: u32,
    blur_radius: f32,
    // The area the shadow paints: the blurred extent of a drop shadow, or the element
    // that an inset shadow is clipped to.
    bounds: Bounds,
    corner_radii: Corners,
    content_mask: Bounds,
    // vue-native fork: the content mask's rounded corners; see `content_mask_coverage`.
    content_mask_radii: Corners,
    content_mask_shapes: CornerShapes,
    color: Hsla,
    // The shape that is blurred: the silhouette of a drop shadow, or the hole of an
    // inset shadow.
    shape_bounds: Bounds,
    shape_corner_radii: Corners,
    // vue-native fork: 0 = drop shadow outside the border box, 1 = inset shadow,
    // 2 = drop shadow under the box too.
    inset: u32,
    pad: u32, // align to 8 bytes
    // vue-native fork: CSS `transform`. The vertex stage applies it and the
    // fragment stage works in the untransformed frame, as gpui_windows'
    // shaders.hlsl does.
    transformation: TransformationMatrix,
    // vue-native fork: the element's border box, rounded by `corner_radii`.
    element_bounds: Bounds,
    // The element's and the shape's; the insets are the shape's alone.
    corner_shapes: CornerShapes,
}

struct ShadowVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
    @location(1) @interpolate(flat) shadow_id: u32,
    //TODO: use `clip_distance` once Naga supports it
    @location(3) clip_distances: vec4<f32>,
    // vue-native fork: the pixel in the shadow's untransformed frame.
    @location(4) local_position: vec2<f32>,
    @location(5) @interpolate(flat) blur_shape: vec4<f32>,
    @location(6) @interpolate(flat) blur_r1: vec4<f32>,
    @location(7) @interpolate(flat) blur_exponent: vec4<f32>,
    @location(8) @interpolate(flat) blur_scale: vec4<f32>,
}

struct PreparedBlurredRoundedRect {
    shape: vec4<f32>,
    r1: vec4<f32>,
    exponent: vec4<f32>,
    scale: vec4<f32>,
}

fn erf7(input: f32) -> f32 {
    let x = clamp(input, -10.0, 10.0) * (2.0 / sqrt(M_PI_F));
    let xx = x * x;
    let y = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
    return y / sqrt(1.0 + y * y);
}

// Raph Levien's blurred rounded rectangle approximation, whose blur s is sigma * sqrt(2):
// https://raphlinus.github.io/graphics/2020/04/21/blurred-rounded-rects.html
fn prepare_blurred_rounded_rect(size: vec2<f32>, corner_radii: Corners, sigma: f32) -> PreparedBlurredRoundedRect {
    let s = max(sigma * sqrt(2.0), 1e-6);
    let s_inv = 1.0 / s;
    let min_edge = min(size.x, size.y);
    let r_max = 0.5 * min_edge;
    let radii = vec4<f32>(corner_radii.top_left, corner_radii.top_right,
                          corner_radii.bottom_right, corner_radii.bottom_left);
    let r0 = min(sqrt(radii * radii + 1.15 * 1.15 * s * s), vec4<f32>(r_max));
    let r1 = min(sqrt(radii * radii + 4.0 * s * s), vec4<f32>(r_max));

    let half_extent = 0.5 * s_inv * size;
    let delta = 1.25 * s * (exp(-half_extent.x * half_extent.x) - exp(-half_extent.y * half_extent.y));
    let adjusted_size = vec2<f32>(size.x + min(delta, 0.0), size.y - max(delta, 0.0));
    let peak = s_inv * 0.5 * (max(adjusted_size.x, adjusted_size.y) - 0.5 * radii);

    var output: PreparedBlurredRoundedRect;
    output.shape = vec4<f32>(0.5 * adjusted_size, s_inv, min_edge);
    output.r1 = r1;
    output.exponent = 2.0 * r1 / r0;
    output.scale = 0.5 * vec4<f32>(erf7(peak.x), erf7(peak.y), erf7(peak.z), erf7(peak.w));
    return output;
}

fn pick_corner(center_to_point: vec2<f32>, values: vec4<f32>) -> f32 {
    return pick_corner_radius(center_to_point, Corners(values.x, values.y, values.z, values.w));
}

fn blurred_rounded_rect(center_to_point: vec2<f32>, prepared: PreparedBlurredRoundedRect) -> f32 {
    let r1 = pick_corner(center_to_point, prepared.r1);
    let exponent = pick_corner(center_to_point, prepared.exponent);
    let scale = pick_corner(center_to_point, prepared.scale);
    let s_inv = prepared.shape.z;
    let min_edge = prepared.shape.w;

    let p0 = abs(center_to_point) - (prepared.shape.xy - r1);
    let p1 = max(p0, vec2<f32>(0.0));
    var d_pos: f32;
    if (p1.x > 0.0 && p1.y > 0.0) {
        d_pos = pow(pow(p1.x, exponent) + pow(p1.y, exponent), 1.0 / exponent);
    } else {
        d_pos = p1.x + p1.y;
    }

    let d_neg = min(max(p0.x, p0.y), 0.0);
    let d = d_pos + d_neg - r1;
    return scale * (erf7(s_inv * (min_edge + d)) - erf7(s_inv * d));
}

@vertex
fn vs_shadow(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> ShadowVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    var shadow = load_shadow(instance_id);
    let geometry = shadow.bounds;

    var out = ShadowVarying();
    out.position = to_device_position_transformed(unit_vertex, geometry, shadow.transformation);
    out.local_position = unit_vertex * geometry.size + geometry.origin;
    out.color = hsla_to_rgba(shadow.color);
    out.shadow_id = instance_id;
    out.clip_distances = distance_from_clip_rect_transformed(unit_vertex, geometry, shadow.content_mask, shadow.transformation);
    let blur = prepare_blurred_rounded_rect(shadow.shape_bounds.size, shadow.shape_corner_radii,
                                            shadow.blur_radius);
    out.blur_shape = blur.shape;
    out.blur_r1 = blur.r1;
    out.blur_exponent = blur.exponent;
    out.blur_scale = blur.scale;
    return out;
}

@fragment
fn fs_shadow(input: ShadowVarying) -> @location(0) vec4<f32> {
    // Alpha clip first, since we don't have `clip_distance`.
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    let shadow = load_shadow(input.shadow_id);

    var alpha: f32;
    let element_shapes = corner_shapes_without_insets(shadow.corner_shapes);
    if (shadow.blur_radius == 0.0) {
        let distance = shaped_quad_sdf(input.local_position, shadow.shape_bounds,
                                       shadow.shape_corner_radii, shadow.corner_shapes);
        alpha = saturate(0.5 - distance);
    } else {
        let center = shadow.shape_bounds.origin + shadow.shape_bounds.size / 2.0;
        let center_to_point = input.local_position - center;
        if ((pick_corner_shape(center_to_point, shadow.corner_shapes) & 0xfffu) == 0u) {
            let blur = PreparedBlurredRoundedRect(input.blur_shape, input.blur_r1,
                                                  input.blur_exponent, input.blur_scale);
            alpha = blurred_rounded_rect(center_to_point, blur);
        } else {
            // vue-native fork: a shaped corner blurs its distance field; see
            // gpui_windows' shaders.hlsl.
            let d = shaped_quad_sdf(input.local_position, shadow.shape_bounds,
                                    shadow.shape_corner_radii, shadow.corner_shapes);
            let scale = pick_corner(center_to_point, input.blur_scale);
            let s_inv = input.blur_shape.z;
            alpha = scale * (erf7(s_inv * (input.blur_shape.w + d)) - erf7(s_inv * d));
        }
    }

    if (shadow.inset == 1u) {
        // The inset shadow is the complement of the (blurred) hole rect, clipped to the element.
        // `saturate(0.5 - d)` gives a 1-pixel antialiased edge: d <= -0.5 -> 1, d >= 0.5 -> 0.
        alpha = 1.0 - alpha;
        let element_distance = shaped_quad_sdf(input.local_position, shadow.element_bounds,
                                               shadow.corner_radii, element_shapes);
        alpha *= saturate(0.5 - element_distance);
    } else if (shadow.inset == 0u) {
        // vue-native fork: an outer shadow is clipped to the outside of the element's
        // border box (CSS Backgrounds 3 §7.1), so a translucent background shows what is
        // behind the element. inset == 2 is the unclipped variant.
        let element_distance = shaped_quad_sdf(input.local_position, shadow.element_bounds,
                                               shadow.corner_radii, element_shapes);
        alpha *= saturate(0.5 + element_distance);
    }

    alpha *= content_mask_coverage(input.position.xy, shadow.content_mask, shadow.content_mask_radii, shadow.content_mask_shapes);
    return blend_color(input.color, alpha);
}

// --- path tiles --- //

struct PathTile {
    paint: u32,
    curve_start: u32,
    curve_count: u32,
    backdrop: i32,
    top_left: vec2<f32>,
    bottom_right: vec2<f32>,
    reference: vec2<f32>,
    curves_top_left: vec2<f32>,
    curves_bottom_right: vec2<f32>,
}

struct PathCurve {
    p0: vec2<f32>,
    p1: vec2<f32>,
    a: vec2<f32>,
    b: vec2<f32>,
    sign: f32,
    pad: u32,
}

struct PathPaint {
    bounds: Bounds,
    content_mask: Bounds,
    // vue-native fork: the content mask's rounded corners; see `content_mask_coverage`.
    content_mask_radii: Corners,
    content_mask_shapes: CornerShapes,
    color: Background,
    even_odd: u32,
    pad: u32,
}

struct PathTileVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) tile_id: u32,
    @location(1) @interpolate(flat) background_solid: vec4<f32>,
    @location(2) @interpolate(flat) background_color0: vec4<f32>,
    @location(3) @interpolate(flat) background_color1: vec4<f32>,
    @location(4) @interpolate(flat) curve_box: vec4<f32>,
}

@vertex
fn vs_path_tile(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> PathTileVarying {
    let tile = load_path_tile(instance_id);
    let paint = load_path_paint(tile.paint);

    // Neighboring tiles store their shared edge as the same number, so clipping each corner on its
    // own gives them bit-identical edges, which the rasterizer neither overlaps nor leaves gaps
    // between. Interpolating from an origin and a size would not.
    let mask_top_left = paint.content_mask.origin;
    let mask_bottom_right = paint.content_mask.origin + paint.content_mask.size;
    let top_left = clamp(tile.top_left, mask_top_left, mask_bottom_right);
    let bottom_right = clamp(tile.bottom_right, top_left, mask_bottom_right);
    let position = vec2<f32>(
        select(top_left.x, bottom_right.x, (vertex_id & 1u) != 0u),
        select(top_left.y, bottom_right.y, (vertex_id & 2u) != 0u),
    );

    var out = PathTileVarying();
    out.position = to_device_position_impl(position);
    out.tile_id = instance_id;
    out.curve_box = vec4<f32>(tile.curves_top_left, tile.curves_bottom_right);
    let gradient = prepare_gradient_color(paint.color);
    out.background_solid = gradient.solid;
    out.background_color0 = gradient.color0;
    out.background_color1 = gradient.color1;
    return out;
}

// Solves a*t^2 + b*t + c = 0 for the root in [0, 1] on a monotone piece.
fn monotone_quadratic_root(a: f32, b: f32, c: f32, direction: f32) -> f32 {
    let discriminant = max(b * b - 4.0 * a * c, 0.0);
    let denominator = b + direction * sqrt(discriminant);
    if (denominator == 0.0) {
        return 0.0;
    }
    return saturate(-2.0 * c / denominator);
}

// Coverage estimate adapted from https://github.com/EricLengyel/Slug/blob/be3c13eb7d63f9e8aa5c583e42d92c374cb91d98/SlugPixelShader.hlsl
// Copyright (c) 2017 Eric Lengyel.
// Licensed under the MIT license.

// Accumulates the curve's winding along the pixel's leftward and upward rays. Like Slug, a crossing
// within half a pixel of the center counts fractionally.
fn add_curve_winding(curve: PathCurve, center: vec2<f32>, winding: ptr<function, vec2<f32>>,
    weight: ptr<function, vec2<f32>>) {
    let min_x = min(curve.p0.x, curve.p1.x);
    let max_x = max(curve.p0.x, curve.p1.x);

    if (curve.p0.y <= center.y && center.y < curve.p1.y) {
        if (max_x <= center.x - 0.5) {
            (*winding).x += curve.sign;
        } else {
            let t = monotone_quadratic_root(curve.a.y, curve.b.y, curve.p0.y - center.y, 1.0);
            let x = (curve.a.x * t + curve.b.x) * t + curve.p0.x;
            let distance = center.x - x;
            (*winding).x += curve.sign * saturate(distance + 0.5);
            (*weight).x = max((*weight).x, saturate(1.0 - 2.0 * abs(distance)));
        }
    }

    if (min_x <= center.x && center.x < max_x) {
        let direction = select(-1.0, 1.0, curve.p1.x > curve.p0.x);
        if (curve.p1.y <= center.y - 0.5) {
            (*winding).y -= curve.sign * direction;
        } else if (curve.p0.y < center.y + 0.5) {
            let t = monotone_quadratic_root(curve.a.x, curve.b.x, curve.p0.x - center.x, direction);
            let y = (curve.a.y * t + curve.b.y) * t + curve.p0.y;
            let distance = center.y - y;
            (*winding).y -= curve.sign * direction * saturate(distance + 0.5);
            (*weight).y = max((*weight).y, saturate(1.0 - 2.0 * abs(distance)));
        }
    }
}

// The backdrop gives the unlisted curves' winding along a leftward ray from the tile's reference
// corner. We need it at the current pixel, along both leftward and upward rays. Because paths are
// closed, chains of unlisted curves can only begin or end where a listed curve does. So, we can
// compute the winding at the current pixel by correcting the backdrop for each listed endpoint
// between its ray and the pixel.
fn correct_for_endpoint(endpoint: vec2<f32>, step: f32, reference: vec2<f32>, center: vec2<f32>,
    winding: ptr<function, vec2<f32>>) {
    if (endpoint.x <= reference.x) {
        (*winding).x -= step * (f32(endpoint.y <= center.y) - f32(endpoint.y <= reference.y));
    }
    if (endpoint.y <= reference.y && endpoint.x <= center.x) {
        (*winding).y += step;
    }
}

@fragment
fn fs_path_tile(input: PathTileVarying) -> @location(0) vec4<f32> {
    let tile = load_path_tile(input.tile_id);
    let paint = load_path_paint(tile.paint);
    let center = floor(input.position.xy) + 0.5;

    var coverage = 1.0;
    if (all(center >= input.curve_box.xy) && all(center <= input.curve_box.zw)) {
        var winding = vec2<f32>(f32(tile.backdrop));
        var weight = vec2<f32>(0.0);
        for (var i = 0u; i < tile.curve_count; i++) {
            let curve = load_path_curve(tile.curve_start + i);
            if (min(curve.p0.x, curve.p1.x) >= center.x + 0.5) {
                break;
            }
            if (curve.p0.y < center.y + 0.5) {
                add_curve_winding(curve, center, &winding, &weight);
                correct_for_endpoint(curve.p0, curve.sign, tile.reference, center, &winding);
                correct_for_endpoint(curve.p1, -curve.sign, tile.reference, center, &winding);
            }
        }

        // Weight the winding computed by each ray by its nearest crossing's distance from the pixel center,
        // using Slug's technique.
        coverage = max(
            abs(dot(winding, weight)) / max(weight.x + weight.y, 1.0 / 65536.0),
            min(abs(winding.x), abs(winding.y)));
        if (paint.even_odd != 0u) {
            coverage = 1.0 - abs(1.0 - fract(coverage * 0.5) * 2.0);
        } else {
            coverage = saturate(coverage);
        }
    }

    coverage *= content_mask_coverage(input.position.xy, paint.content_mask, paint.content_mask_radii, paint.content_mask_shapes);
    if (coverage == 0.0) {
        return vec4<f32>(0.0);
    }

    let color = gradient_color(paint.color, input.position.xy, paint.bounds,
        input.background_solid, input.background_color0, input.background_color1);
    return blend_color(color, coverage);
}

// --- underlines --- //

struct Underline {
    order: u32,
    pad: u32,
    bounds: Bounds,
    content_mask: Bounds,
    // vue-native fork: the content mask's rounded corners; see `content_mask_coverage`.
    content_mask_radii: Corners,
    content_mask_shapes: CornerShapes,
    color: Hsla,
    thickness: f32,
    wavy: u32,
    // vue-native fork: CSS `transform`. The Rust `#[repr(C)]` layout in
    // gpui/src/scene.rs IS this layout, so the field must stay last and in
    // sync. The vertex stage applies it and the fragment stage works in the
    // untransformed frame, as gpui_windows' shaders.hlsl does.
    transformation: TransformationMatrix,
}


struct UnderlineVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
    @location(1) @interpolate(flat) underline_id: u32,
    //TODO: use `clip_distance` once Naga supports it
    @location(3) clip_distances: vec4<f32>,
    // vue-native fork: the pixel in the underline's untransformed frame.
    @location(4) local_position: vec2<f32>,
}

@vertex
fn vs_underline(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> UnderlineVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let underline = load_underline(instance_id);

    var out = UnderlineVarying();
    out.position = to_device_position_transformed(unit_vertex, underline.bounds, underline.transformation);
    out.local_position = unit_vertex * underline.bounds.size + underline.bounds.origin;
    out.color = hsla_to_rgba(underline.color);
    out.underline_id = instance_id;
    out.clip_distances = distance_from_clip_rect_transformed(unit_vertex, underline.bounds, underline.content_mask, underline.transformation);
    return out;
}

@fragment
fn fs_underline(input: UnderlineVarying) -> @location(0) vec4<f32> {
    const WAVE_FREQUENCY: f32 = 2.0;
    const WAVE_HEIGHT_RATIO: f32 = 0.8;

    // Alpha clip first, since we don't have `clip_distance`.
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    let underline = load_underline(input.underline_id);
    let mask = content_mask_coverage(input.position.xy, underline.content_mask,
                                     underline.content_mask_radii, underline.content_mask_shapes);
    if (underline.wavy == 0u)
    {
        return blend_color(input.color, input.color.a * mask);
    }

    let half_thickness = underline.thickness * 0.5;

    let st = (input.local_position - underline.bounds.origin) / underline.bounds.size.y - vec2<f32>(0.0, 0.5);
    let frequency = M_PI_F * WAVE_FREQUENCY * underline.thickness / underline.bounds.size.y;
    let amplitude = (underline.thickness * WAVE_HEIGHT_RATIO) / underline.bounds.size.y;

    let sine = sin(st.x * frequency) * amplitude;
    let dSine = cos(st.x * frequency) * amplitude * frequency;
    let distance = (st.y - sine) / sqrt(1.0 + dSine * dSine);
    let distance_in_pixels = distance * underline.bounds.size.y;
    let distance_from_top_border = distance_in_pixels - half_thickness;
    let distance_from_bottom_border = distance_in_pixels + half_thickness;
    let alpha = saturate(0.5 - max(-distance_from_bottom_border, distance_from_top_border));
    return blend_color(input.color, alpha * input.color.a * mask);
}

// --- monochrome sprites --- //

struct MonochromeSprite {
    order: u32,
    raw_coverage: u32,
    tile: AtlasTile,
    bounds: Bounds,
    content_mask: Bounds,
    // vue-native fork: the content mask's rounded corners; see `content_mask_coverage`.
    content_mask_radii: Corners,
    content_mask_shapes: CornerShapes,
    color: Hsla,
    transformation: TransformationMatrix,
    // vue-native fork: 1 under `font-dilation: luminance`.
    contrast: u32,
}


// vue-native fork: the glyph pipeline carries no sprite id to the fragment
// shader, so the content mask's rect and radii ride along as flat varyings.
struct MonoSpriteVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) tile_position: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) tile_clamp: vec4<f32>,
    @location(3) clip_distances: vec4<f32>,
    @location(4) @interpolate(flat) mask_bounds: vec4<f32>,
    @location(5) @interpolate(flat) mask_radii: vec4<f32>,
    @location(6) @interpolate(flat) raw_coverage: u32,
    @location(7) @interpolate(flat) mask_shapes: vec4<u32>,
}

// vue-native fork: `content_mask_coverage` for the flat varyings above.
fn sprite_mask_coverage(position: vec2<f32>, mask_bounds: vec4<f32>, mask_radii: vec4<f32>, mask_shapes: vec4<u32>) -> f32 {
    return content_mask_coverage(
        position,
        Bounds(mask_bounds.xy, mask_bounds.zw),
        Corners(mask_radii.x, mask_radii.y, mask_radii.z, mask_radii.w),
        CornerShapes(mask_shapes.x, mask_shapes.y, mask_shapes.z, mask_shapes.w),
    );
}

@vertex
fn vs_mono_sprite(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> MonoSpriteVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let sprite = load_mono_sprite(instance_id);

    let gutter = sprite_gutter(sprite.transformation);
    let bounds = grow_sprite_bounds(sprite.bounds, sprite.tile, gutter);
    var out = MonoSpriteVarying();
    out.position = to_device_position_transformed(unit_vertex, bounds, sprite.transformation);

    out.tile_position = to_grown_tile_position(unit_vertex, sprite.tile, gutter);
    out.color = hsla_to_rgba(sprite.color);
    out.clip_distances = distance_from_clip_rect_transformed(unit_vertex, bounds, sprite.content_mask, sprite.transformation);
    out.mask_bounds = vec4<f32>(sprite.content_mask.origin, sprite.content_mask.size);
    out.mask_radii = vec4<f32>(sprite.content_mask_radii.top_left, sprite.content_mask_radii.top_right,
                               sprite.content_mask_radii.bottom_right, sprite.content_mask_radii.bottom_left);
    out.mask_shapes = vec4<u32>(sprite.content_mask_shapes.top_left, sprite.content_mask_shapes.top_right,
                                sprite.content_mask_shapes.bottom_right, sprite.content_mask_shapes.bottom_left);
    // vue-native fork: 1 raw coverage, 2 a glyph under `font-dilation: luminance`.
    out.raw_coverage = select(select(0u, 2u, sprite.contrast == 1u), 1u, sprite.raw_coverage != 0u);
    out.tile_clamp = to_tile_clamp(sprite.tile);
    return out;
}

@fragment
fn fs_mono_sprite(input: MonoSpriteVarying) -> @location(0) vec4<f32> {
    let uv = clamp(input.tile_position, input.tile_clamp.xy, input.tile_clamp.zw);
    let sample = textureSample(t_sprite, s_sprite, uv).r * tile_gutter_fade(input.tile_position, input.tile_clamp);
    var alpha_corrected = sample;
    if (input.raw_coverage != 1u) {
        alpha_corrected = apply_contrast_and_gamma_correction(sample, input.color.rgb, gamma_params.grayscale_enhanced_contrast, gamma_params.gamma_ratios, select(0u, 1u, input.raw_coverage == 2u));
    }

    // Alpha clip after using the derivatives.
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    let mask = sprite_mask_coverage(input.position.xy, input.mask_bounds, input.mask_radii, input.mask_shapes);
    return blend_color(input.color, alpha_corrected * mask);
}

// --- polychrome sprites --- //

struct PolychromeSprite {
    order: u32,
    pad: u32,
    tile: AtlasTile,
    grayscale: u32,
    opacity: f32,
    bounds: Bounds,
    content_mask: Bounds,
    // vue-native fork: the content mask's rounded corners; see `content_mask_coverage`.
    content_mask_radii: Corners,
    content_mask_shapes: CornerShapes,
    corner_radii: Corners,
    // vue-native fork: CSS `transform`. The Rust `#[repr(C)]` layout in
    // gpui/src/scene.rs IS this layout, so the field must stay last and in
    // sync (zed#65814 moved `tile` up beside `order`). The vertex stage
    // applies it, as gpui_windows' shaders.hlsl does.
    transformation: TransformationMatrix,
    // vue-native fork: `Window::with_image_tint`, after the transformation.
    // Transparent leaves the sprite as it is.
    tint: Hsla,
    corner_shapes: CornerShapes,
}


struct PolySpriteVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) tile_position: vec2<f32>,
    @location(1) @interpolate(flat) sprite_id: u32,
    @location(2) @interpolate(flat) tile_clamp: vec4<f32>,
    @location(3) clip_distances: vec4<f32>,
    // vue-native fork: the pixel in the sprite's untransformed frame, where its
    // rounded corners are.
    @location(4) local_position: vec2<f32>,
}

@vertex
fn vs_poly_sprite(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> PolySpriteVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let sprite = load_poly_sprite(instance_id);

    var out = PolySpriteVarying();
    out.position = to_device_position_transformed(unit_vertex, sprite.bounds, sprite.transformation);
    out.local_position = unit_vertex * sprite.bounds.size + sprite.bounds.origin;
    out.tile_position = to_tile_position(unit_vertex, sprite.tile);
    out.tile_clamp = to_tile_clamp(sprite.tile);
    out.sprite_id = instance_id;
    out.clip_distances = distance_from_clip_rect_transformed(unit_vertex, sprite.bounds, sprite.content_mask, sprite.transformation);
    return out;
}

// The native HLSL and Metal backends use the same straight-alpha, locally bounded kernel.
fn surface_weights(t: f32, cubic: bool) -> vec4<f32> {
    if (!cubic) { return vec4<f32>(0.0, 1.0 - t, t, 0.0); }
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * vec4<f32>(-t + 2.0*t2 - t3, 2.0 - 5.0*t2 + 3.0*t3,
                          t + 4.0*t2 - 3.0*t3, -t2 + t3);
}

fn sample_surface(uv: vec2<f32>, sprite: PolychromeSprite, mode: u32) -> vec4<f32> {
    let pos = uv * vec2<f32>(textureDimensions(t_sprite, 0));
    let lo = vec2<i32>(sprite.tile.bounds.origin);
    let hi = lo + vec2<i32>(sprite.tile.bounds.size) - 1;
    if (mode == 4u) {
        return textureLoad(t_sprite, clamp(vec2<i32>(floor(pos)), lo, hi), 0);
    }
    let base = vec2<i32>(floor(pos - 0.5));
    let t = pos - 0.5 - vec2<f32>(base);
    let wx = surface_weights(t.x, (mode & 1u) != 0u);
    let wy = surface_weights(t.y, (mode & 2u) != 0u);
    var sum = vec4<f32>(0.0);
    var bilinear = vec4<f32>(0.0);
    var low = vec4<f32>(65504.0);
    var high = vec4<f32>(-65504.0);
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let coord = clamp(base + vec2<i32>(x - 1, y - 1), lo, hi);
            let c = textureLoad(t_sprite, coord, 0);
            let associated = vec4<f32>(c.rgb * c.a, c.a);
            sum += associated * (wx[x] * wy[y]);
            if (x >= 1 && x <= 2 && y >= 1 && y <= 2) {
                bilinear += associated * (select(t.x, 1.0-t.x, x == 1) * select(t.y, 1.0-t.y, y == 1));
                low.a = min(low.a, c.a);
                high.a = max(high.a, c.a);
                if (c.a > 0.0) {
                    low = vec4<f32>(min(low.rgb, c.rgb), low.a);
                    high = vec4<f32>(max(high.rgb, c.rgb), high.a);
                }
            }
        }
    }
    let alpha = clamp(sum.a, low.a, high.a);
    if (alpha <= 0.0) { return vec4<f32>(0.0); }
    if (sum.a <= 0.0) { sum = bilinear; }
    return vec4<f32>(clamp(sum.rgb / sum.a, low.rgb, high.rgb), alpha);
}

// vue-native fork: a texel sampled under `PolychromeSprite::sampling_word`'s HDR headroom, as sRGB.
fn encode_sampled_texel(sample: vec4<f32>, word: u32) -> vec4<f32> {
    let packed_word = (word & 0x80000000u) != 0u;
    let code = word & 0x07ffffffu;
    let headroom_bits = select(word, select(0u, code + 0x3f7fffffu, code != 0u), packed_word);
    if (headroom_bits == 0u) {
        return sample;
    }
    let light = min(sample.rgb, vec3<f32>(bitcast<f32>(headroom_bits)));
    if ((word & 0xc0000000u) == 0xc0000000u) {
        return vec4<f32>(sign(light) * linear_to_srgb(abs(light)), saturate(sample.a));
    }
    return vec4<f32>(linear_to_srgb(max(light, vec3<f32>(0.0))), saturate(sample.a));
}

@fragment
fn fs_poly_sprite(input: PolySpriteVarying) -> @location(0) vec4<f32> {
    let uv = clamp(input.tile_position, input.tile_clamp.xy, input.tile_clamp.zw);
    let sample = textureSample(t_sprite, s_sprite, uv);
    // Alpha clip after using the derivatives.
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    let sprite = load_poly_sprite(input.sprite_id);
    let distance = shaped_quad_sdf(input.local_position, sprite.bounds, sprite.corner_radii, sprite.corner_shapes);

    var color = sample;
    // See PolychromeSprite::sampling_word for the surface tag and legacy HDR word.
    let packed_word = (sprite.pad & 0x80000000u) != 0u;
    let mode = select(0u, (sprite.pad >> 27u) & 7u, packed_word);
    if (mode != 0u) {
        color = sample_surface(input.tile_position, sprite, mode);
    }
    color = encode_sampled_texel(color, sprite.pad);
    // vue-native fork: the tint takes the pixels by its alpha, keeping theirs
    // (canvas `source-atop`, in straight alpha).
    if (sprite.tint.a > 0.0) {
        let tint = hsla_to_rgba(sprite.tint);
        color = vec4<f32>(mix(color.rgb, tint.rgb, tint.a), color.a);
    }
    if (sprite.grayscale != 0u) {
        let grayscale = dot(color.rgb, GRAYSCALE_FACTORS);
        color = vec4<f32>(vec3<f32>(grayscale), color.a);
    }
    let mask = content_mask_coverage(input.position.xy, sprite.content_mask, sprite.content_mask_radii, sprite.content_mask_shapes);
    return blend_color(color, sprite.opacity * saturate(0.5 - distance) * mask);
}

// --- surfaces --- //

struct SurfaceParams {
    bounds: Bounds,
    content_mask: Bounds,
}

@group(1) @binding(0) var<uniform> surface_locals: SurfaceParams;
@group(1) @binding(1) var t_y: texture_2d<f32>;
@group(1) @binding(2) var t_cb_cr: texture_2d<f32>;
@group(1) @binding(3) var s_surface: sampler;

const ycbcr_to_RGB = mat4x4<f32>(
    vec4<f32>( 1.0000f,  1.0000f,  1.0000f, 0.0),
    vec4<f32>( 0.0000f, -0.3441f,  1.7720f, 0.0),
    vec4<f32>( 1.4020f, -0.7141f,  0.0000f, 0.0),
    vec4<f32>(-0.7010f,  0.5291f, -0.8860f, 1.0),
);

struct SurfaceVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) texture_position: vec2<f32>,
    @location(3) clip_distances: vec4<f32>,
}

@vertex
fn vs_surface(@builtin(vertex_index) vertex_id: u32) -> SurfaceVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));

    var out = SurfaceVarying();
    out.position = to_device_position(unit_vertex, surface_locals.bounds);
    out.texture_position = unit_vertex;
    out.clip_distances = distance_from_clip_rect(unit_vertex, surface_locals.bounds, surface_locals.content_mask);
    return out;
}

@fragment
fn fs_surface(input: SurfaceVarying) -> @location(0) vec4<f32> {
    // Alpha clip after using the derivatives.
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    let y_cb_cr = vec4<f32>(
        textureSampleLevel(t_y, s_surface, input.texture_position, 0.0).r,
        textureSampleLevel(t_cb_cr, s_surface, input.texture_position, 0.0).rg,
        1.0);

    return ycbcr_to_RGB * y_cb_cr;
}
