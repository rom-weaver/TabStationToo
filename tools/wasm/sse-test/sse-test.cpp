// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Compares common/Emscripten/WasmSSE.h with Emscripten's own SSE headers: the conversions from floats for all 2^32 of
// them, the 16-bit product for all pairs, the conversions from doubles for edge cases and random values. Under a minute:
//
//   em++ -O2 -msimd128 -msse4.1 -I. tools/wasm/sse-test/sse-test.cpp -o build-wasm/sse-test.js && node build-wasm/sse-test.js

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <smmintrin.h>

#include "common/Emscripten/WasmSSE.h"

static uint64_t s_state = 0x9e3779b97f4a7c15ull;
static uint64_t Random()
{
	s_state ^= s_state << 13;
	s_state ^= s_state >> 7;
	s_state ^= s_state << 17;
	return s_state;
}

static int s_failed = 0;
template <typename T>
static void Check(const char* name, T a, T b)
{
	if (std::memcmp(&a, &b, sizeof(a)) != 0 && s_failed++ < 10)
		std::printf("%s differs\n", name);
}

int main()
{
	uint32_t x = 0;
	do
	{
		const __m128i i = _mm_add_epi32(_mm_set1_epi32(static_cast<int>(x)), _mm_setr_epi32(0, 1, 2, 3));
		const __m128 v = _mm_castsi128_ps(i);
		Check("cvttps", _mm_cvttps_epi32(v), WasmSSE::cvttps_epi32(v));
		Check("cvtps", _mm_cvtps_epi32(v), WasmSSE::cvtps_epi32(v));
		Check("mulhrs", _mm_mulhrs_epi16(i, _mm_shuffle_epi32(_mm_srli_epi32(i, 16), 0x1b)),
			WasmSSE::mulhrs_epi16(i, _mm_shuffle_epi32(_mm_srli_epi32(i, 16), 0x1b)));
		x += 4;
	} while (x);

	static const double edges[] = {0.0, -0.0, 0.5, -0.5, 1.5, 2.5, -2.5, 2147483646.5, 2147483647.0, 2147483647.25,
		2147483647.5, 2147483648.0, -2147483647.5, -2147483648.0, -2147483648.5, -2147483649.0, 4294967295.0, 1e300,
		-1e300, INFINITY, -INFINITY, NAN, 5e-324};
	for (int n = 0; n < 50000000; n++)
	{
		double d[2];
		for (double& e : d)
		{
			const uint64_t r = Random();
			if ((r & 7) == 0)
				e = edges[(r >> 8) % (sizeof(edges) / sizeof(edges[0]))];
			else if (r & 1)
				e = (static_cast<double>(r >> 11) / 9007199254740992.0 - 0.5) * 8589934592.0;
			else
				std::memcpy(&e, &r, 8);
		}
		const __m128d v = _mm_loadu_pd(d);
		Check("cvttpd", _mm_cvttpd_epi32(v), WasmSSE::cvttpd_epi32(v));
		Check("cvtpd", _mm_cvtpd_epi32(v), WasmSSE::cvtpd_epi32(v));
	}
	// Every pair of 16-bit values
	for (int a = -32768; a < 32768; a++)
	{
		for (int b = -32768; b < 32768; b += 8)
		{
			const __m128i va = _mm_set1_epi16(static_cast<short>(a));
			const __m128i vb = _mm_add_epi16(_mm_set1_epi16(static_cast<short>(b)), _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7));
			Check("mulhrs pairs", _mm_mulhrs_epi16(va, vb), WasmSSE::mulhrs_epi16(va, vb));
		}
	}
	std::printf(s_failed ? "FAILED: %d differences\n" : "all the same\n", s_failed);
	return s_failed != 0;
}
