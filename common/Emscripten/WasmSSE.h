// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// SSE instructions that Emscripten's headers (6.0.12) emulate one lane at a time, with calls to lrint(), or in more
// steps than SIMD128 needs. The results are the headers' for every input (tools/wasm/sse-test/), NaN included.

#pragma once

#include <emmintrin.h>
#include <wasm_simd128.h>

namespace WasmSSE
{
	// The conversions to integers give 0x80000000 for a NaN and for anything out of range. trunc_sat gives that only
	// below the range, so the lanes that are NaN or above it, where `in_range` is 0, are replaced.
	__attribute__((always_inline)) inline v128_t FixConversion(v128_t sat, v128_t in_range)
	{
		return wasm_v128_bitselect(sat, wasm_i32x4_const_splat(INT32_MIN), in_range);
	}

	// _mm_cvttps_epi32()
	__attribute__((always_inline)) inline __m128i cvttps_epi32(__m128 a)
	{
		const v128_t v = (v128_t)a;
		return (__m128i)FixConversion(wasm_i32x4_trunc_sat_f32x4(v), wasm_f32x4_lt(v, wasm_f32x4_const_splat(2147483648.0f)));
	}

	// _mm_cvtps_epi32(), rounding to the nearest: WebAssembly has no other mode
	__attribute__((always_inline)) inline __m128i cvtps_epi32(__m128 a)
	{
		return cvttps_epi32((__m128)wasm_f32x4_nearest((v128_t)a));
	}

	// The same for the two doubles, in the low lanes; the high ones are 0.
	__attribute__((always_inline)) inline __m128i FixConversion64(v128_t sat, v128_t in_range)
	{
		return (__m128i)wasm_v128_bitselect(sat, wasm_i32x4_const(INT32_MIN, INT32_MIN, 0, 0),
			wasm_i32x4_shuffle(in_range, in_range, 0, 2, 0, 2));
	}

	// _mm_cvttpd_epi32()
	__attribute__((always_inline)) inline __m128i cvttpd_epi32(__m128d a)
	{
		const v128_t v = (v128_t)a;
		return FixConversion64(wasm_i32x4_trunc_sat_f64x2_zero(v), wasm_f64x2_lt(v, wasm_f64x2_const_splat(2147483648.0)));
	}

	// _mm_cvtpd_epi32()
	__attribute__((always_inline)) inline __m128i cvtpd_epi32(__m128d a)
	{
		const v128_t v = (v128_t)a;
		return FixConversion64(wasm_i32x4_trunc_sat_f64x2_zero(wasm_f64x2_nearest(v)),
			wasm_f64x2_le(v, wasm_f64x2_const_splat(2147483647.0)));
	}

	// _mm_mulhrs_epi16(): the saturating product differs only in -32768 * -32768, which gives 0x7fff instead of 0x8000.
	// No other product of two equal values gives 0x7fff.
	__attribute__((always_inline)) inline __m128i mulhrs_epi16(__m128i a, __m128i b)
	{
		const v128_t r = wasm_i16x8_q15mulr_sat((v128_t)a, (v128_t)b);
		const v128_t saturated = wasm_v128_and(wasm_i16x8_eq((v128_t)a, (v128_t)b), wasm_i16x8_eq(r, wasm_i16x8_const_splat(0x7fff)));
		return (__m128i)wasm_v128_xor(r, saturated);
	}
} // namespace WasmSSE
